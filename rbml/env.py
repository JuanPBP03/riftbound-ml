"""The game, seen from the learner's side.

    observation = env.reset()
    observation, reward, done = env.step(action_index)

After the learner's action, the game moves on until the learner has a real
choice to make: the opponent plays its moves, and (if cfg.skip_forced_moves)
the learner's forced moves – only one legal action – are played automatically,
as are (if cfg.auto_pay) its rune payments, with the engine's own choice.
So every step() is one real learner decision. When done is True,
observation is None and env.last_game describes the finished game; call
reset() next.

An observation is a dict of numpy arrays, built by observation.py. Every
representation includes:
    "actions": float32[64, 25]    one row per legal action, padded with zero rows
    "mask":    bool[64]           True for the real rows, False for padding
plus the parts for its representation (see observation.py).
"""
import glob
import os
import random
import threading

import numpy as np
import torch

from rbml import riftbound_py

from rbml.choices import choice_steps
from rbml.model import make_model
from rbml.observation import build_observation
from rbml.ppo import policy
from rbml.rewards import RewardSpec, RewardTracker


def compute_reward(done, outcome):
    """outcome is +1 win, -1 loss, 0 draw. TODO(custom): reward shaping goes here."""
    return outcome if done else 0.0


def deck_pool(spec, alpharune_dir):
    """A deck-pool spec like "all,-fiora" → list of deck file paths (see config.py).
    Each entry is either a deck name from alpharune/decks, or a path to a deck
    file of your own (anything containing "/" or ending in ".txt")."""
    deck_folder = os.path.join(alpharune_dir, "decks")
    every_deck = sorted(glob.glob(os.path.join(deck_folder, "*.txt")))
    chosen = []
    for entry in (part.strip() for part in spec.split(",") if part.strip()):
        remove = entry.startswith("-")
        name_or_path = entry[1:] if remove else entry
        paths = every_deck if name_or_path == "all" else [deck_file(name_or_path, deck_folder)]
        if remove:
            chosen = [path for path in chosen if path not in paths]
        else:
            chosen += [path for path in paths if path not in chosen]
    if not chosen:
        raise ValueError(f"deck pool {spec!r} is empty")
    return chosen


def deck_file(name_or_path, deck_folder):
    """"fiora" → alpharune/decks/fiora.txt;  "decks/my_deck.txt" → that file
    (relative paths start from the folder you run python in)."""
    if "/" in name_or_path or name_or_path.endswith(".txt"):
        path = os.path.abspath(os.path.expanduser(name_or_path))
    else:
        path = os.path.abspath(os.path.join(deck_folder, f"{name_or_path}.txt"))
    if not os.path.isfile(path):
        raise ValueError(f"no deck file {path}")
    return path


def step_games(envs, actions, pool=None):
    """One step in every game: envs[i] gets actions[i]. A game that ends is
    reset straight away. With a thread pool, the games run at the same time
    (the engine lets go of Python's lock while it works, so e.g. ISMCTS
    opponents search on several CPU cores). Results are the same either way.

    Returns next observations, rewards, dones, continues_choice (lists, one
    per game: continues_choice = the step only picked part of an action, see
    RiftboundEnv.step) and the summaries of the games that finished."""
    def step_one(env, action):
        observation, reward, done = env.step(action)
        continues_choice = env.last_step_continues_choice
        finished_game = env.last_game if done else None
        if done:
            observation = env.reset()
        return observation, reward, done, continues_choice, finished_game

    if pool is None:
        results = [step_one(env, action) for env, action in zip(envs, actions)]
    else:
        results = list(pool.map(step_one, envs, actions))
    observations, rewards, dones, continues, finished = (list(part) for part in zip(*results))
    return observations, rewards, dones, continues, [game for game in finished if game is not None]


# The questions of paying a cost rune by rune (resource_payment.h in alpharune):
# their options are one rune of each kind, in the order the engine itself would
# take them, so option 0 is the engine's own payment.
_PROMPT_COLUMNS = [riftbound_py.Env.action_row_columns().index(f"prompt_{kind}")
                   for kind in ("rune_for_energy", "rune_for_power")]


def is_rune_payment(game):
    """Whether the current decision is which rune pays the next point of a cost."""
    if game.num_legal() < 2:
        return False
    rows, _ = game.legal_action_rows()
    return bool(np.asarray(rows)[0, _PROMPT_COLUMNS].any())


OPPONENT_KINDS = ("random", "random-player", "scripted", "mcts", "ismcts", "snapshot", "self", "model")
SNAPSHOT_OPPONENTS = ("snapshot", "snapshot:latest")     # frozen copies of the learner (curriculum.py)


def opponent_pool(spec):
    """An opponent spec like "3*scripted+mcts:sims=100" → (agents, weights)."""
    agents, weights = [], []
    for part in (part.strip() for part in spec.split("+") if part.strip()):
        weight, star, agent = part.partition("*")
        if not star:
            weight, agent = "1", part
        if not weight.strip().isdigit() or int(weight) <= 0:
            raise ValueError(f"opponent {part!r}: the weight before '*' must be a whole number > 0")
        agent = agent.strip()
        if agent.split(":")[0] not in OPPONENT_KINDS:
            raise ValueError(f"unknown opponent {agent!r}; use one of {', '.join(OPPONENT_KINDS)}")
        if agent.startswith("snapshot") and agent not in SNAPSHOT_OPPONENTS:
            raise ValueError(f"unknown opponent {agent!r}; use 'snapshot' or 'snapshot:latest'")
        if agent.startswith("self") and agent != "self":
            raise ValueError(f"unknown opponent {agent!r}; 'self' takes no options")
        if agent.startswith("model:"):
            path = agent[len("model:"):]
            if not os.path.isfile(path):
                raise ValueError(f"opponent {agent!r}: no checkpoint file at {path}")
            if not os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")):
                raise ValueError(f"opponent {agent!r}: its run's config.json must be next to it")
        agents.append(agent)
        weights.append(int(weight))
    if not agents:
        raise ValueError(f"opponent spec {spec!r} is empty")
    return agents, weights


def deck_name(deck_path):
    return os.path.splitext(os.path.basename(deck_path))[0]


def game_seed(env_seed, game_number):
    """The engine's seed for one game: (environment, game number) mixed into
    31 bits, the most the engine keeps. Mixed (splitmix64) rather than added,
    so neighbouring environments' game seeds don't run into each other."""
    x = (env_seed * 0x1_0000_0000 + game_number + 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFF_FFFF_FFFF_FFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFF_FFFF_FFFF_FFFF
    x ^= x >> 31
    return (x & 0x7FFF_FFFF) or 1


class SnapshotModels:
    """The learner's frozen copies, loaded from their files on first use and
    shared by every game in this process (read-only, so threads can share them)."""

    def __init__(self):
        self.models = {}
        self.lock = threading.Lock()

    def get(self, cfg, path):
        with self.lock:
            if path not in self.models:
                model = make_model(cfg)
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                self.models[path] = model.eval()
            return self.models[path]

    def keep_only(self, paths):
        """Forget copies that left the pool (a game still playing one keeps its own reference)."""
        with self.lock:
            self.models = {path: model for path, model in self.models.items() if path in paths}


SNAPSHOT_MODELS = SnapshotModels()


class FixedModels:
    """Opponents "model:<path>": any saved checkpoint, with its own settings (its
    run's config.json), loaded once per process and shared by every game."""

    def __init__(self):
        self.models = {}
        self.lock = threading.Lock()

    def get(self, path):
        """-> (its Config, its model)."""
        with self.lock:
            if path not in self.models:
                from rbml.checkpoint import load_model       # here: checkpoint.py imports model.py, which env users import
                self.models[path] = load_model(path)
            return self.models[path]


FIXED_MODELS = FixedModels()


class RiftboundEnv:
    def __init__(self, cfg, seed):
        self.game = riftbound_py.Env()
        self.learner_decks = deck_pool(cfg.learner_decks, cfg.alpharune_dir)
        self.opponent_decks = deck_pool(cfg.opponent_decks, cfg.alpharune_dir)
        self.snapshot_decks = deck_pool(cfg.snapshot_decks or cfg.learner_decks, cfg.alpharune_dir)
        self.deck_random = random.Random(seed)       # own generator: same seed → same deck sequence
        self.cfg = cfg
        self.opponents, self.opponent_weights = opponent_pool(cfg.opponent)
        # Its own generator, so adding opponents doesn't change the deck sequence.
        self.opponent_random = random.Random(seed * 7919 + 1)
        # And one for a snapshot opponent's sampled moves.
        self.snapshot_random = torch.Generator().manual_seed(seed * 7919 + 2)
        self.opponent = self.opponents[0]
        self.snapshot_paths = []         # the learner's frozen copies to draw from (set_opponents)
        self.opponent_model = None       # this game's network opponent (snapshot or model:<path>), if any
        self.opponent_representation = cfg.representation      # ... and the representation it reads
        self.opponent_cfg = cfg                                 # ... and the settings it was trained with
        # Extra rewards from a reward file (rewards.py); none by default.
        self.reward_spec = RewardSpec.load(cfg.reward_file)
        self.rewards = RewardTracker(self.reward_spec, cfg.gamma)
        self.opponent_snapshot = ""
        self.max_decisions = cfg.max_decisions
        self.representation = cfg.representation
        self.skip_forced_moves = cfg.skip_forced_moves
        self.auto_pay = cfg.auto_pay
        self.seed = seed
        self.games_played = 0
        self.engine_errors = 0       # should stay 0
        self.learner_seat = 0        # 0 or 1 this game
        # "self" games: the learner plays both seats (both_seats), and each
        # decision is seen from the seat making it (acting_seat). Otherwise
        # acting_seat is always learner_seat.
        self.both_seats = False
        self.acting_seat = 0
        self.last_game = None        # summary of the most recent finished game
        self.steps = None            # the current decision, split into steps (choices.py)
        self.last_step_continues_choice = False

    def set_opponents(self, opponent_spec, snapshot_paths=()):
        """Change the opponent mix (a curriculum stage) and the snapshots to draw
        from. Takes effect from the next game: the current one keeps its opponent."""
        self.opponents, self.opponent_weights = opponent_pool(opponent_spec)
        if "self" in self.opponents and not self.reward_spec.is_empty():
            raise ValueError("a reward file can't be used with 'self' opponents yet (rewards.py)")
        self.snapshot_paths = list(snapshot_paths)
        SNAPSHOT_MODELS.keep_only(self.snapshot_paths)

    def reset(self):
        self.games_played += 1
        self.learner_seat = self.games_played % 2          # switch seats every game
        self.learner_deck = self.deck_random.choice(self.learner_decks)
        if len(self.opponents) > 1:
            self.opponent = self.opponent_random.choices(self.opponents, self.opponent_weights)[0]
        else:
            self.opponent = self.opponents[0]
        # A snapshot (or the learner itself, in "self" games) plays the learner's
        # decks (config.snapshot_decks); one draw either way, so the deck
        # sequence stays in step.
        self.both_seats = self.opponent == "self"
        # Networks trained on the learner's decks play those (mirror matches).
        mirror = self.opponent in SNAPSHOT_OPPONENTS or self.both_seats or self.opponent.startswith("model:")
        decks = self.snapshot_decks if mirror else self.opponent_decks
        self.opponent_deck = self.deck_random.choice(decks)
        self.opponent_model, self.opponent_snapshot = None, ""
        self.opponent_representation = self.representation
        self.opponent_cfg = self.cfg
        if self.opponent.startswith("model:"):
            opponent_cfg, self.opponent_model = FIXED_MODELS.get(self.opponent[len("model:"):])
            self.opponent_representation = opponent_cfg.representation
            self.opponent_cfg = opponent_cfg
        if self.opponent in SNAPSHOT_OPPONENTS:
            if not self.snapshot_paths:
                raise RuntimeError("a snapshot opponent was drawn, but there are no snapshots yet "
                                   "(train.py saves the first one before training starts)")
            if self.opponent == "snapshot:latest":
                path = self.snapshot_paths[-1]
            else:
                path = self.snapshot_paths[self.opponent_random.randrange(len(self.snapshot_paths))]
            self.opponent_model = SNAPSHOT_MODELS.get(self.cfg, path)
            self.opponent_snapshot = os.path.splitext(os.path.basename(path))[0]
        if self.learner_seat == 0:
            player1_deck, player2_deck = self.learner_deck, self.opponent_deck
        else:
            player1_deck, player2_deck = self.opponent_deck, self.learner_deck
        self.game.reset(player1_deck, player2_deck, game_seed(self.seed, self.games_played))
        self.steps = None
        self.rewards.reset(self.game, self.learner_seat)
        self._advance()                                    # the opponent may act first
        self.rewards.at_decision = self.rewards._signals(self.game)
        observation = self._observe()
        self.learner_went_first = bool(self.game.observation(self.learner_seat)[3])   # global field 3: "I started"
        self.decisions_this_game = 0
        return observation

    def step(self, option):
        """The agent picks `option` from the options it was shown. That may be
        only part of an action (which card, then its targets – choices.py):
        then the engine is not touched, the next step's options come back with
        reward 0, and last_step_continues_choice is True. Once the picks add up
        to one of the engine's actions, it is played."""
        engine_index = self.steps.pick(int(option))
        self.last_step_continues_choice = engine_index is None
        if engine_index is None:
            return self._observe(), 0.0, False
        self.steps = None
        self.decisions_this_game += 1
        try:
            self.game.step(int(engine_index))
            self.rewards.after_engine_step(self.game)
            self._advance()
            done = self.game.done() or self.game.num_decisions() >= self.max_decisions
            # The reward goes to whoever made this last decision; in a "self"
            # game the other seat's share is handled by compute_advantages.
            mover_outcome = self._outcome(self.acting_seat) if done else 0.0
            end_reason = self.game.termination_reason() if done else ""
        except RuntimeError as error:                      # engine bug: end the game, keep training
            self.engine_errors += 1
            print(f"engine error, game ended as a draw: {error}")
            done, mover_outcome, end_reason = True, 0.0, "engine_error"

        reward = compute_reward(done, mover_outcome)
        if end_reason != "engine_error":
            reward += self.rewards.decision_reward(self.game, done)      # reward file terms, if any
        if done:
            outcome = self._outcome(self.learner_seat) if end_reason != "engine_error" else 0.0
            self.last_game = {"outcome": outcome, "length": self.decisions_this_game,
                              "seat": self.learner_seat, "went_first": self.learner_went_first,
                              "learner_deck": deck_name(self.learner_deck),
                              "opponent_deck": deck_name(self.opponent_deck),
                              "opponent": self.opponent,
                              "opponent_snapshot": self.opponent_snapshot,
                              "reward_terms": dict(self.rewards.totals),
                              "end_reason": end_reason or "max_decisions"}
            return None, reward, True
        return self._observe(), reward, False

    def _observe(self):
        if self.steps is None:                             # a new decision: split it into steps
            self.steps = choice_steps(self.game, self.cfg.moves_in_steps)
            self.acting_seat = self.game.current_player() if self.both_seats else self.learner_seat
        return build_observation(self.game, self.acting_seat, self.representation, self.steps)

    def _advance(self):
        """Play on until the learner has a real choice (or the game ends):
        the opponent's moves, and the learner's forced moves if skipping them.
        If a forced move ends the game, the result still lands on the learner's
        last real decision, because step() reports it."""
        game = self.game
        while not game.done() and game.num_decisions() < self.max_decisions:
            if game.current_player() != self.learner_seat and not self.both_seats:
                if self.opponent_model is not None:
                    game.step(self._snapshot_move())
                else:
                    game.step(game.agent_choose(self.opponent))
            elif self.skip_forced_moves and game.num_legal() == 1:
                game.step(0)                               # the only legal action
            elif self.auto_pay and is_rune_payment(game):
                game.step(0)                               # the engine's own payment
            else:
                return                                     # a real choice: back to the learner
            self.rewards.after_engine_step(game)

    def _snapshot_move(self):
        """The snapshot opponent's move: it sees only its own side and picks in
        steps like the learner (choices.py), sampling as in training."""
        game = self.game
        # Its own settings: the learner's for snapshot and self games, the
        # checkpoint's own for model:<path> (it may predate auto_pay or moves_in_steps).
        if game.num_legal() == 1 or (self.opponent_cfg.auto_pay and is_rune_payment(game)):
            return 0
        seat = 1 - self.learner_seat
        steps = choice_steps(game, self.opponent_cfg.moves_in_steps)
        while True:
            observation = build_observation(game, seat, self.opponent_representation, steps)
            batch = {part: torch.as_tensor(np.asarray(array)[None]) for part, array in observation.items()}
            with torch.no_grad():
                distribution, _ = policy(self.opponent_model, batch)
            option = torch.multinomial(distribution.probs, 1, generator=self.snapshot_random)
            engine_index = steps.pick(int(option[0, 0]))
            if engine_index is not None:
                return engine_index

    def _outcome(self, seat):
        """+1 if `seat` won, -1 if it lost, 0 for a draw."""
        winner = self.game.winner()
        if winner == seat:
            return 1.0
        return -1.0 if winner in (0, 1) else 0.0