"""Whose units does the model aim its effects at?

Plays a checkpoint against a built-in agent and looks at every choice where the
model picked a unit on the board while it could have picked either one of its
own units or one of the opponent's (First Mate's "ready another unit", a buff,
a damage spell, ...). For each effect it prints how often the model chose its
own unit and how often the opponent's, and whether the picked unit was
exhausted (readying a unit that is already ready does nothing).

    python scripts/audit_targets.py runs/<run>/model_655360.pt --opponent scripted --games 200
    python scripts/audit_targets.py runs/<run>/model_655360.pt --greedy --csv targets.csv

Whether "own" or "opponent's" is right depends on the card: a buff or a ready
belongs on your own unit, damage on theirs. The table shows each card's text
so you can judge.
"""
import argparse
import csv
import glob
import os
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from rbml import riftbound_py
from rbml.checkpoint import load_model
from rbml.choices import ChoiceSteps
from rbml.config import Config
from rbml.env import deck_pool
from rbml.observation import build_observation
from rbml.ppo import policy

FEATURES = {name: i for i, name in enumerate(riftbound_py.Env.action_row_columns())}
OBJECTS = {name: i for i, name in enumerate(riftbound_py.Env.action_object_columns())}
UNIT = {name: i for i, name in enumerate(riftbound_py.Env.unit_columns())}


def card_table(alpharune_dir):
    """Card id (as in the features) → (name, its text without reminder text), from alpharune's card files."""
    table = {}
    for path in glob.glob(os.path.join(alpharune_dir, "src", "cards", "**", "*.cpp"), recursive=True):
        with open(path) as file:
            source = file.read()
        number = re.search(r"\bd\.id = (\d+);", source)
        name = re.search(r'd\.name = R"RB\((.*?)\)RB"', source, re.S)
        text = re.search(r'd\.ability_text = R"RB\((.*?)\)RB"', source, re.S)
        if number and name:
            words = " ".join(text.group(1).split()) if text else ""
            words = re.sub(r"\([^)]*\)", "", words).replace("  ", " ").strip()   # drop reminder text
            table[int(number.group(1))] = (name.group(1), words)
    return table


# ─── One game ─────────────────────────────────────────────────────────────────

MODEL = None


def init_worker(checkpoint, greedy):
    global MODEL
    torch.set_num_threads(1)
    cfg, model = load_model(checkpoint)
    MODEL = (cfg, model, greedy)


def model_choice(game, seat):
    cfg, model, greedy = MODEL
    steps = ChoiceSteps(*game.legal_action_rows())
    while True:
        observation = build_observation(game, seat, cfg.representation, steps)
        batch = {part: torch.as_tensor(np.asarray(array)[None]) for part, array in observation.items()}
        with torch.no_grad():
            distribution, _ = policy(model, batch)
        option = distribution.probs.argmax(-1) if greedy else distribution.sample()
        engine_index = steps.pick(int(option[0]))
        if engine_index is not None:
            return engine_index


def effect_of(row):
    """The card whose effect this option is: the asking card (a trigger's
    question), else the card played, else the card whose ability it is."""
    for column in ("asking_card_id", "card_id", "ability_source_id"):
        if row[FEATURES[column]] > 0:
            return int(row[FEATURES[column]])
    return 0


def target_of(objects):
    """The unit the option points at: its first target, else the object it chooses."""
    for column in ("target1", "chosen"):
        if objects[OBJECTS[column]] >= 0:
            return int(objects[OBJECTS[column]])
    return -1


def audit_decision(game, seat, index):
    """If the model just picked a board unit where it could have picked its own
    or the opponent's: one record, else None."""
    features, objects = (np.asarray(part) for part in game.legal_action_rows())
    rows, ids = (np.asarray(part) for part in game.board_units(seat))
    units = {int(object_id): row for object_id, row in zip(ids, rows)}
    picked = target_of(objects[index])
    if picked not in units:
        return None
    effect = effect_of(features[index])
    # The other options of the same effect, and whose units they point at.
    candidates = {target_of(objects[i]) for i in range(len(features)) if effect_of(features[i]) == effect}
    candidates = [units[c] for c in candidates if c in units]
    mine = [row for row in candidates if row[UNIT["mine"]] > 0]
    theirs = [row for row in candidates if row[UNIT["mine"]] == 0]
    if not mine or not theirs:
        return None
    unit = units[picked]
    return {"effect": effect, "picked_own": int(unit[UNIT["mine"]] > 0),
            "picked_exhausted": int(unit[UNIT["exhausted"]] > 0),
            "own_options": len(mine), "opponent_options": len(theirs),
            "opponent_exhausted_options": sum(int(row[UNIT["exhausted"]] > 0) for row in theirs)}


def play_game(task):
    number, seed, deck1, deck2, model_seat, opponent, max_decisions = task
    torch.manual_seed(seed * 2 + model_seat)
    game = riftbound_py.Env()
    game.reset(deck1, deck2, seed)
    records = []
    while not game.done() and game.num_decisions() < max_decisions:
        seat = game.current_player()
        if seat != model_seat:
            game.step(game.agent_choose(opponent, seed))
            continue
        if game.num_legal() == 1:
            game.step(0)
            continue
        index = model_choice(game, seat)
        record = audit_decision(game, seat, index)
        if record:
            records.append({"game": number, **record})
        game.step(index)
    won = int(game.done() and game.winner() == model_seat)
    return records, won


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="runs/<run>/model_<n>.pt or resume.pt")
    parser.add_argument("--opponent", default="scripted", help="built-in agent")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--deck1", default="", help="the model's deck (default: its training decks)")
    parser.add_argument("--deck2", default="", help="the opponent's deck (default: the training opponents' decks)")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--greedy", action="store_true", help="the model always takes its most likely option")
    parser.add_argument("--csv", default="", help="also write one row per choice")
    args = parser.parse_args()

    cfg, _ = load_model(args.checkpoint)
    pool1 = deck_pool(args.deck1 or cfg.learner_decks, cfg.alpharune_dir)
    pool2 = deck_pool(args.deck2 or cfg.opponent_decks, cfg.alpharune_dir)
    chooser = random.Random(args.seed)
    tasks = []
    for number in range(args.games):
        seed = args.seed * 100_000 + number + 1
        model_seat = number % 2
        mine, theirs = chooser.choice(pool1), chooser.choice(pool2)
        decks = (mine, theirs) if model_seat == 0 else (theirs, mine)
        tasks.append((number, seed, *decks, model_seat, args.opponent, Config().max_decisions))

    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init_worker, initargs=(args.checkpoint, args.greedy)) as executor:
        results = list(executor.map(play_game, tasks, chunksize=2))
    records = [record for game_records, _ in results for record in game_records]
    wins = sum(won for _, won in results)

    cards = card_table(cfg.alpharune_dir)
    by_effect = defaultdict(list)
    for record in records:
        by_effect[record["effect"]].append(record)

    print(f"{args.games} games in {time.time() - start:.0f} s vs {args.opponent}, model won {wins}"
          f"{'  (greedy)' if args.greedy else ''}")
    print(f"{len(records)} choices between its own units and the opponent's\n")
    print(f"  {'effect':<28} {'times':>5}  {'own':>5}  {'opp.':>5}  {'opp. & exhausted':>16}   card text")
    for effect, rows in sorted(by_effect.items(), key=lambda item: -len(item[1])):
        name, text = cards.get(effect, (f"card {effect}", ""))
        own = sum(r["picked_own"] for r in rows)
        opponent_exhausted = sum((not r["picked_own"]) and r["picked_exhausted"] for r in rows)
        print(f"  {name[:28]:<28} {len(rows):>5}  {own / len(rows):>5.0%}  {1 - own / len(rows):>5.0%}"
              f"  {opponent_exhausted / len(rows):>16.0%}   {text[:90]}")
    print("\n  own / opp.: share of these choices that picked its own unit / the opponent's."
          "\n  opp. & exhausted: picked an opponent's unit that was exhausted"
          " (for a \"ready\" effect, a real gift to the opponent).")

    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["game", "effect", "card", "picked_own", "picked_exhausted",
                                                      "own_options", "opponent_options",
                                                      "opponent_exhausted_options"])
            writer.writeheader()
            for record in records:
                writer.writerow({**record, "card": cards.get(record["effect"], ("?",))[0]})
        print(f"\n  per-choice rows: {args.csv}")


if __name__ == "__main__":
    main()
