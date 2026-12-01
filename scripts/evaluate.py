"""Play any two players against each other: trained models and/or alpharune's
built-in agents. Prints player A's win rate with a 95% confidence interval and
writes one CSV row per game.

    python scripts/evaluate.py runs/tokens_s1/model_2000000.pt scripted --games 500 --workers 12
    python scripts/evaluate.py runs/text_s1/model_2000000.pt runs/id_s1/model_2000000.pt --games 500
    python scripts/evaluate.py runs/tokens_s1/resume.pt mcts:sims=100 --deck1 fiora --deck2 decks/yi_swapped.txt

A player is either
  * a checkpoint (.pt): model_<n>.pt or resume.pt from a run folder. The run's
    config.json says which model it is. It sees only its own side of the game
    and picks its actions in the same steps as in training (choices.py).
  * a built-in agent: random, scripted, mcts:sims=N, ismcts:sims=N, ...

Fairness, as in match_agents.py: games come in pairs with the same seed and
decks, with A in seat P1 in one and seat P2 in the other, so deck and seat
advantages cancel out. --deck1 is P1's deck (or pool), --deck2 P2's.

Models sample their actions like in training; --greedy makes them always take
the most likely option instead.
"""
import argparse
import csv
import dataclasses
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from rbml import riftbound_py
from rbml.choices import ChoiceSteps
from rbml.config import Config
from rbml.env import deck_pool
from rbml.model import make_model
from rbml.observation import build_observation
from rbml.ppo import policy


# ─── Players ──────────────────────────────────────────────────────────────────

def is_model(spec):
    return spec.endswith(".pt")


class ModelPlayer:
    """A trained model, on the CPU, picking for one seat."""

    def __init__(self, checkpoint_path, greedy):
        with open(os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "config.json")) as file:
            saved = json.load(file)
        known = {field.name for field in dataclasses.fields(Config)}
        self.cfg = Config(**{name: value for name, value in saved.items() if name in known})
        self.model = make_model(self.cfg)
        weights = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(weights["model"] if "model" in weights else weights)  # resume.pt or model_<n>.pt
        self.model.eval()
        self.greedy = greedy

    def choose(self, game, seat):
        if game.num_legal() == 1:
            return 0
        steps = ChoiceSteps(*game.legal_action_rows())
        while True:
            observation = build_observation(game, seat, self.cfg.representation, steps)
            batch = {part: torch.as_tensor(np.asarray(array)[None]) for part, array in observation.items()}
            with torch.no_grad():
                distribution, _ = policy(self.model, batch)
            option = distribution.probs.argmax(-1) if self.greedy else distribution.sample()
            engine_index = steps.pick(int(option[0]))
            if engine_index is not None:
                return engine_index


# Each worker process loads the players once (spawned fresh, so set up here).
PLAYERS = {}


def init_worker(specs, greedy):
    torch.set_num_threads(1)                        # one core per worker process
    for spec in specs:
        if is_model(spec):
            PLAYERS[spec] = ModelPlayer(spec, greedy)


def play_game(task):
    """One game. task: (number, seed, deck1, deck2, spec of P1, spec of P2, A's seat, max decisions)."""
    number, seed, deck1, deck2, p1, p2, a_seat, max_decisions = task
    torch.manual_seed(seed * 2 + a_seat)            # model sampling reproducible per game
    game = riftbound_py.Env()
    game.reset(deck1, deck2, seed)
    first_player = 0 if game.observation(0)[3] else 1     # global field 3: "I started"
    specs = {0: p1, 1: p2}
    while not game.done() and game.num_decisions() < max_decisions:
        seat = game.current_player()
        spec = specs[seat]
        if is_model(spec):
            game.step(PLAYERS[spec].choose(game, seat))
        else:
            game.step(game.agent_choose(spec, seed))
    winner = game.winner() if game.done() else -1
    return {"game": number, "seed": seed, "deck1": deck_label(deck1), "deck2": deck_label(deck2),
            "a_seat": a_seat, "first_player": first_player, "winner": winner,
            "a_result": 0.5 if winner == -1 else float(winner == a_seat),
            "decisions": game.num_decisions(),
            "end_reason": game.termination_reason() if game.done() else "max_decisions"}


def deck_label(path):
    return os.path.splitext(os.path.basename(path))[0]


# ─── Statistics ───────────────────────────────────────────────────────────────

def wilson_interval(wins, games, z=1.96):
    """95% confidence interval for a win rate (Wilson score interval)."""
    if games == 0:
        return 0.0, 1.0
    rate = wins / games
    centre = (rate + z * z / (2 * games)) / (1 + z * z / games)
    spread = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / (1 + z * z / games)
    return centre - spread, centre + spread


def short_name(spec):
    if not is_model(spec):
        return spec.replace(":", "").replace("=", "")
    run = os.path.basename(os.path.dirname(os.path.abspath(spec)))
    return f"{run}-{os.path.splitext(os.path.basename(spec))[0]}"


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("player_a", help="checkpoint (.pt) or built-in agent")
    parser.add_argument("player_b", help="checkpoint (.pt) or built-in agent")
    parser.add_argument("--games", type=int, default=500, help="rounded up to an even number")
    parser.add_argument("--deck1", default="fiora", help="P1's deck (name, file or pool, as in config.py)")
    parser.add_argument("--deck2", default="yi_rebuild", help="P2's deck")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="worker processes")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--greedy", action="store_true", help="models always take their most likely option")
    parser.add_argument("--csv", default="", help="where to write one row per game "
                                                  "(default: evaluations/<A>_vs_<B>_<time>.csv)")
    args = parser.parse_args()

    cfg = Config()
    pool1, pool2 = deck_pool(args.deck1, cfg.alpharune_dir), deck_pool(args.deck2, cfg.alpharune_dir)
    deck_chooser = random.Random(args.seed)
    tasks = []
    for pair in range((args.games + 1) // 2):
        seed = args.seed * 100_000 + pair + 1
        deck1, deck2 = deck_chooser.choice(pool1), deck_chooser.choice(pool2)
        tasks.append((len(tasks), seed, deck1, deck2, args.player_a, args.player_b, 0, cfg.max_decisions))
        tasks.append((len(tasks), seed, deck1, deck2, args.player_b, args.player_a, 1, cfg.max_decisions))

    start = time.time()
    model_specs = sorted({spec for spec in (args.player_a, args.player_b) if is_model(spec)})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init_worker, initargs=(model_specs, args.greedy)) as executor:
        results = list(executor.map(play_game, tasks, chunksize=4))
    elapsed = time.time() - start

    csv_path = args.csv or os.path.join(
        "evaluations", f"{short_name(args.player_a)}_vs_{short_name(args.player_b)}_{time.strftime('%Y-%m-%d_%H%M%S')}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    games = len(results)
    a_wins = sum(r["a_result"] == 1.0 for r in results)
    draws = sum(r["a_result"] == 0.5 for r in results)
    low, high = wilson_interval(a_wins, games)
    as_p1 = sum(r["a_result"] == 1.0 for r in results if r["a_seat"] == 0)
    as_p2 = sum(r["a_result"] == 1.0 for r in results if r["a_seat"] == 1)
    a_first = [r["a_result"] == 1.0 for r in results if r["first_player"] == r["a_seat"]]
    a_second = [r["a_result"] == 1.0 for r in results if r["first_player"] != r["a_seat"]]
    print(f"A = {args.player_a}\nB = {args.player_b}"
          f"{'   (models greedy)' if args.greedy and model_specs else ''}")
    print(f"{games} games in {elapsed:.0f} s")
    print(f"  A wins {a_wins}, B wins {games - a_wins - draws}, draws {draws}")
    print(f"  win rate of A: {a_wins / games:.2f}  (95% CI {low:.2f}–{high:.2f})")
    print(f"  A as P1: {as_p1}/{games // 2},  as P2: {as_p2}/{games // 2}")
    if a_first and a_second:
        print(f"  A going first: {np.mean(a_first):.2f} ({len(a_first)} games),  "
              f"going second: {np.mean(a_second):.2f} ({len(a_second)} games)")
    print(f"  average game length: {np.mean([r['decisions'] for r in results]):.0f} decisions")
    print(f"  per-game results: {csv_path}")


if __name__ == "__main__":
    main()
