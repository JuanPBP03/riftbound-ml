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

Fairness: each seed draws a deck from --deck1 and one from --deck2 and is played
4 times, swapping both which seat A sits in and which seat each deck sits in.
Who goes first is a coin flip fixed by the seed (it lands on the same seat
whatever the decks), so the 4 games cover A playing deck1 and deck2, each going
first once and second once:

    deck1 in   A in    A plays   A goes          (seed whose coin picks P2)
    P1         P1      deck1     second
    P1         P2      deck2     first
    P2         P2      deck1     first
    P2         P1      deck2     second

Deck and turn-order advantages cancel out, and every cell of the printed
table (A's deck × going first/second) gets exactly a quarter of the games.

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
    """One game. task: (number, seed, deck1, deck2, seat of deck1, spec of A, spec of B,
    A's seat, max decisions)."""
    number, seed, deck1, deck2, deck1_seat, a, b, a_seat, max_decisions = task
    torch.manual_seed(seed * 4 + deck1_seat * 2 + a_seat)    # model sampling reproducible per game
    game = riftbound_py.Env()
    game.reset(*((deck1, deck2) if deck1_seat == 0 else (deck2, deck1)), seed)
    first_player = 0 if game.observation(0)[3] else 1     # global field 3: "I started"
    specs = {a_seat: a, 1 - a_seat: b}
    while not game.done() and game.num_decisions() < max_decisions:
        seat = game.current_player()
        spec = specs[seat]
        if is_model(spec):
            game.step(PLAYERS[spec].choose(game, seat))
        else:
            game.step(game.agent_choose(spec, seed))
    winner = game.winner() if game.done() else -1
    a_deck = "deck1" if a_seat == deck1_seat else "deck2"
    return {"game": number, "seed": seed, "deck1": deck_label(deck1), "deck2": deck_label(deck2),
            "deck1_seat": deck1_seat, "a_seat": a_seat, "a_deck": a_deck,
            "a_deck_name": deck_label(deck1 if a_deck == "deck1" else deck2),
            "first_player": first_player, "a_first": int(first_player == a_seat), "winner": winner,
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
    parser.add_argument("--games", type=int, default=500, help="rounded up to a multiple of 4")
    parser.add_argument("--deck1", default="yi_rebuild", help="one deck of each game (name, file or pool, as in config.py)")
    parser.add_argument("--deck2", default="all", help="the other deck of each game")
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
    for group in range((args.games + 3) // 4):
        seed = args.seed * 100_000 + group + 1
        deck1, deck2 = deck_chooser.choice(pool1), deck_chooser.choice(pool2)
        for deck1_seat in (0, 1):
            for a_seat in (deck1_seat, 1 - deck1_seat):       # A plays deck1, then deck2
                tasks.append((len(tasks), seed, deck1, deck2, deck1_seat,
                              args.player_a, args.player_b, a_seat, cfg.max_decisions))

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

    # The 4 games of a seed rely on the coin flip landing on the same seat whatever the decks.
    coin_seats = {}
    for r in results:
        coin_seats.setdefault(r["seed"], set()).add(r["first_player"])
    if any(len(seats) > 1 for seats in coin_seats.values()):
        print("warning: for some seeds the coin flip changed with the decks; the table cells are not balanced")

    games = len(results)
    a_wins = sum(r["a_result"] == 1.0 for r in results)
    draws = sum(r["a_result"] == 0.5 for r in results)
    low, high = wilson_interval(a_wins, games)
    print(f"A = {args.player_a}\nB = {args.player_b}"
          f"{'   (models greedy)' if args.greedy and model_specs else ''}")
    print(f"{games} games in {elapsed:.0f} s")
    print(f"  A wins {a_wins}, B wins {games - a_wins - draws}, draws {draws}")
    print(f"  win rate of A: {a_wins / games:.2f}  (95% CI {low:.2f}–{high:.2f})")

    def rate(rows):
        return f"{np.mean([r['a_result'] == 1.0 for r in rows]):.2f} ({len(rows):>4})" if rows else "   –"
    labels = {"deck1": f"A plays deck1 ({args.deck1})", "deck2": f"A plays deck2 ({args.deck2})"}
    width = max(len(label) for label in labels.values())
    print(f"\n  {'win rate of A (games)':<{width}}   going first   going second   both")
    for deck, label in labels.items():
        rows = [r for r in results if r["a_deck"] == deck]
        print(f"  {label:<{width}}   {rate([r for r in rows if r['a_first']]):<13} "
              f"{rate([r for r in rows if not r['a_first']]):<14} {rate(rows)}")
    first = [r for r in results if r["a_first"]]
    second = [r for r in results if not r["a_first"]]
    print(f"  {'both decks':<{width}}   {rate(first):<13} {rate(second):<14} {rate(results)}")
    print(f"  first-move advantage: {(np.mean([r['a_result'] == 1.0 for r in first]) - np.mean([r['a_result'] == 1.0 for r in second])) / 2:+.2f}"
          f"  (half the gap between going first and second)\n")
    print(f"  average game length: {np.mean([r['decisions'] for r in results]):.0f} decisions")
    print(f"  per-game results: {csv_path}")


if __name__ == "__main__":
    main()
