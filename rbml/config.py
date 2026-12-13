"""All settings in one place. Edit freely.

A copy of these values is saved into each run's folder (config.json), so you
always know which settings produced which results.
"""
import argparse
import dataclasses
import os
from dataclasses import dataclass


@dataclass
class Config:
    # Game
    # Default: the pinned submodule in external/alpharune (ALPHARUNE_DIR overrides)
    alpharune_dir: str = os.environ.get(
        "ALPHARUNE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "alpharune"))
    # Deck pools: each game, the learner and the opponent each get a random deck
    # from their pool. Comma-separated deck names (files in alpharune/decks) or
    # paths to your own deck files, "all" for every alpharune deck, and "-name"
    # to leave one out. Examples:
    #   "fiora"                  always Fiora
    #   "fiora,ahri,zed"         one of these three
    #   "all,-fiora,-zed"        every deck except Fiora and Zed (e.g. held out)
    #   "fiora,decks/fiora_swapped.txt"   Fiora or your own deck file
    learner_decks: str = "yi_rebuild"
    opponent_decks: str = "all"
    # The decks a snapshot opponent (self-play) plays: "" = learner_decks, so
    # self-play is the learner's own decks against each other. A snapshot has
    # only ever played the learner's decks, so on others it is a weak opponent.
    snapshot_decks: str = ""
    # The opponent: any alpharune agent ("random", "scripted", "mcts:sims=100",
    # "ismcts:sims=50", ...), or a mix, each game drawing one: agents joined
    # with "+", each optionally weighted with "N*". Examples:
    #   "scripted"                        always scripted
    #   "scripted+mcts:sims=100"          half the games each
    #   "3*scripted+mcts:sims=100"        3 in 4 scripted, 1 in 4 MCTS
    #   "4*snapshot:latest+snapshot"      self-play against frozen copies (see snapshot_every below)
    #   "2*self+snapshot+scripted"        "self": the learner plays both seats, and learns from both
    # (Quote it on the command line: --opponent "3*scripted+mcts:sims=100".)
    opponent: str = "random"
    # A curriculum: opponents that change as training goes on (replaces
    # `opponent` when set). Stages "START: OPPONENT" separated by ";", START a
    # share of total_steps or a number of decisions (150k, 1.5M). Example:
    #   "0: random; 15%: 3*scripted+snapshot; 50%: scripted+ismcts:sims=30+2*snapshot:latest+2*snapshot"
    # See rbml/curriculum.py.
    curriculum: str = ""
    # Snapshot self-play: "snapshot" in an opponent mix is a frozen copy of the
    # learner, saved every snapshot_every updates into <run>/snapshots/. A game
    # against one draws from the newest snapshot_pool copies ("snapshot") or
    # takes the newest ("snapshot:latest").
    snapshot_every: int = 10
    snapshot_pool: int = 10
    max_decisions: int = 3000       # games longer than this end as a draw
    # Extra rewards on top of the game result: a TOML file with [bonus] terms
    # (change what the agent optimizes, e.g. a combat teacher) and/or
    # [potential] terms (shaping that keeps the goal). "" = game result only.
    # The run keeps a copy in its folder. See rbml/rewards.py and teachers/.
    reward_file: str = ""
    # Play the learner's moves that have only one legal action (≈38% of them,
    # mostly passing priority) automatically, without asking the network.
    skip_forced_moves: bool = True
    # Pay costs automatically: which rune to exhaust for energy or recycle for
    # power is answered with the engine's own choice (the first option, as the
    # scripted agent always picks), for every seat a network plays. In scripted
    # play these questions are ~48% of all decisions with a choice; skipping
    # them leaves the agent's decisions (and its credit assignment) to moves
    # that matter, at the cost of never learning a cleverer payment.
    auto_pay: bool = False
    # Moves as two steps, like targets: "move to battlefield X", then which
    # unit (choices.py). Without it each unit-and-destination pair is its own
    # option, so moving as a whole loses to a single End Turn under greedy play
    # even when the agent prefers to move. Off by default: models trained
    # without it never saw moves split this way.
    moves_in_steps: bool = False

    # What the agent sees, and the network that reads it (always switched together):
    #   "flat"   – alpharune's 10,944-number vector + an MLP (the baseline)
    #   "tokens" – one token per card/unit/battlefield + attention, with action pointers
    representation: str = "flat"
    # Tokens only: each action also looks over the encoded board with its own
    # attention (cross-attention), on top of the global summary. False = ablation.
    cross_attention: bool = True
    # How the token model represents a card (rbml/model_tokens.CardEmbedding):
    # "id" = a learned vector per card id; "attributes" = computed from the
    # card's definition (type, domains, costs, might, keywords, effect terms
    # like [Stun]; rbml/cards.py), so similar cards start out similar; "text" =
    # computed from a language-model embedding of the card's text
    # (rbml/cards.card_text_table; needs sentence-transformers).
    card_embedding: str = "id"
    # Which GPU kernel computes attention (a speed setting; results match to
    # rounding). "auto" = PyTorch's choice, which on older GPUs (e.g. a GTX
    # 10-series) is a memory-efficient kernel that is slow there, backward
    # especially. "math" = plain matrix multiplications and softmax, often
    # faster for short sequences like ours. Compare with profile_training.py.
    attention_kernel: str = "auto"
    # The value head also sees the options being chosen between (their average),
    # so within one decision split into steps (a spell, then its target) it can
    # tell "about to play Rampage" from "nothing chosen yet". The target pick is
    # then judged against the value of having chosen Rampage, not of the bare
    # board: a lower-noise learning signal for target picks. Both models.
    value_sees_choice: bool = False
    # Token mode: also read the delayed abilities waiting to fire (which card,
    # whose, ends this turn, ...) as tokens. Without them the agent only sees a
    # count, so after casting Imperial Decree it can't tell the effect is
    # active. Off by default: models trained without it have no input for them.
    delayed_tokens: bool = False

    # Training length
    total_steps: int = 200_000      # learner decisions in total
    num_envs: int = 8               # games played side by side
    num_steps: int = 256            # decisions per game-slot between updates
    # Worker processes that play the games (0 = all in this process). Each runs
    # a share of the games – engine, opponent and observations – in its own
    # Python, so all CPU cores are used whatever the opponent. Rule of thumb:
    # the number of logical cores (nproc). See rbml/games.py.
    num_workers: int = 0
    # Only without workers: games stepped in parallel threads (1 = one after
    # another). Helps only when the opponent is slow (ISMCTS/MCTS).
    num_threads: int = 1

    # PPO
    learning_rate: float = 2.5e-4
    # The rate falls linearly from learning_rate to learning_rate × lr_floor over
    # the run. 0 = down to ~0 (CleanRL's annealing); 1 = constant. A floor keeps
    # the late updates able to change the policy, e.g. against snapshots that
    # keep improving.
    lr_floor: float = 0.0
    gamma: float = 0.995            # how much future reward counts
    gae_lambda: float = 0.95
    update_epochs: int = 4          # passes over each rollout
    num_minibatches: int = 8
    clip_coef: float = 0.2          # limit on how far one update moves the policy
    ent_coef: float = 0.01          # bonus for keeping some randomness
    vf_coef: float = 0.5            # weight of the value loss
    max_grad_norm: float = 0.5
    # UPGO (upgoing policy update; AlphaStar, ByteRL): an extra policy-gradient
    # term on top of PPO's, whose return follows the actual play only while it
    # went better than the value expected and otherwise trusts the value
    # (rbml/ppo.py). Weight of that term; 0 = off (plain PPO, unchanged).
    # 0.1 = the best weight in Zhao & Sugawara, ICMLA 2024 (PPO + UPGO term;
    # 0.2 was already less stable there, UPGO alone failed to learn).
    upgo_coef: float = 0.0

    # Bookkeeping
    seed: int = 1
    device: str = "auto"            # "auto" (GPU if available), "cpu", or "cuda"
    init_model: str = ""            # path to a saved model to continue from ("" = start fresh)
    run_dir: str = "runs"
    # Name of this run's folder: runs/<run_name>_<date-time>, e.g.
    # runs/tokens_text_seed2_2026-11-30_1442 ("" = runs/run_<date-time>).
    # The date-time keeps two runs with the same name from overwriting each other.
    run_name: str = ""
    save_every: int = 20            # updates between checkpoints
    # Continue an interrupted run exactly where its last checkpoint left it:
    # the path to its resume.pt. Weights, optimizer, learning-rate schedule,
    # counters and every setting come from the checkpoint (only device,
    # num_workers and num_threads, which change speed but not results, can
    # differ). Logs continue in the same run folder.
    resume: str = ""
    # Internal: shifts the games' seeds so a resumed run doesn't replay the
    # games it played at its start. Set by resume; leave at 0.
    game_seed_offset: int = 0


def config_from_command_line(argv=None):
    """Config defaults, with any setting overridden on the command line:

        python scripts/train.py --representation tokens --opponent scripted --seed 2

    Every field of Config is an option with the same name (true/false for
    switches). Settings you don't give keep the defaults above."""
    parser = argparse.ArgumentParser(description="Settings not given keep their defaults in rbml/config.py.")
    for field in dataclasses.fields(Config):
        if field.type in (bool, "bool"):
            parse = lambda text: {"true": True, "false": False}[text.lower()]
        else:
            parse = {"int": int, "float": float, "str": str}.get(field.type, field.type)
        parser.add_argument(f"--{field.name}", type=parse, metavar=field.name.upper())
    given = {name: value for name, value in vars(parser.parse_args(argv)).items() if value is not None}
    return dataclasses.replace(Config(), **given)