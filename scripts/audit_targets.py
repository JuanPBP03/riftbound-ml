"""Whose units does the model aim its effects at?

Plays a checkpoint against a built-in agent and looks at every card effect the
model aimed at a unit on the board (First Mate's "ready another unit", a buff,
a stun, ...). For each effect it prints how often the target was its own unit
or the opponent's. Casting the card is part of the decision (the model picks
the card knowing what it can target), so every cast counts, including ones
where only its own units could be targeted: "own, no enemy option" shows how
many of those there were (e.g. a stun cast with no enemy unit to stun).
"own when both" is the share of own targets among casts where it could have
picked either: the target choice on its own (this was the whole table before).

    python scripts/audit_targets.py runs/<run>/model_655360.pt --opponent scripted --games 200
    python scripts/audit_targets.py runs/<run>/model_655360.pt --greedy --csv targets.csv

Whether "own" or "opponent's" is right depends on the card: a buff or a ready
belongs on your own unit, damage on theirs. The table shows each card's text
so you can judge.

A second table looks at timing: when the model aims an effect at its own unit,
does that unit fight later the same turn? Most buffs here last "this turn", so
one on a unit that doesn't fight is wasted. It also counts the combats per game
and who won them. A combat = a battlefield that is contested while both players
have units there (contested with only one side there is just a capture); its
winner is whoever controls the battlefield once it's no longer contested.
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
from rbml.choices import choice_steps
from rbml.config import Config
from rbml.env import deck_pool, is_rune_payment
from rbml.observation import build_observation
from rbml.ppo import policy

FEATURES = {name: i for i, name in enumerate(riftbound_py.Env.action_row_columns())}
BATTLEFIELD = 158                   # alpharune features: battlefield b's header starts at 158 + 49*b
BATTLEFIELD_SIZE = 49
CONTROLLER, CONTESTED = 1, 2        # header fields: controller 0 none / 1 observer / 2 opponent; contested 0/1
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
    if cfg.auto_pay and is_rune_payment(game):
        return 0                                      # trained to leave payments to the engine
    steps = choice_steps(game, cfg.moves_in_steps)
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
    """If the model just picked a unit on the board: one record, else None.
    had_choice: it could have picked its own unit or the opponent's (the
    first table only counts these)."""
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
    unit = units[picked]
    return {"effect": effect, "unit_id": picked, "had_choice": int(bool(mine and theirs)),
            "fought_this_turn": 0, "picked_own": int(unit[UNIT["mine"]] > 0),
            "picked_exhausted": int(unit[UNIT["exhausted"]] > 0),
            "own_options": len(mine), "opponent_options": len(theirs),
            "opponent_exhausted_options": sum(int(row[UNIT["exhausted"]] > 0) for row in theirs)}


def combats_now(game, seat):
    """Battlefields in a combat right now (contested, with units of both players
    there) → the ids of the units in each, and every battlefield's controller
    (0 none, 1 = `seat`, 2 = the other player)."""
    features = np.asarray(game.observation(seat))
    rows, ids = (np.asarray(part) for part in game.board_units(seat))
    combats, controllers = {}, {}
    for slot in range(4):
        header = BATTLEFIELD + BATTLEFIELD_SIZE * slot
        controllers[slot] = int(features[header + CONTROLLER])
        if not features[header + CONTESTED]:
            continue
        here = [i for i, row in enumerate(rows) if int(row[UNIT["location"]]) == slot + 1]
        sides = {int(rows[i][UNIT["mine"]] > 0) for i in here}
        if sides == {0, 1}:
            combats[slot] = {int(ids[i]) for i in here}
    return combats, controllers


def play_game(task):
    number, seed, deck1, deck2, model_seat, opponent, max_decisions = task
    torch.manual_seed(seed * 2 + model_seat)
    game = riftbound_py.Env()
    game.reset(deck1, deck2, seed)
    records = []
    combat_results = []                      # per combat: 1 model won, -1 lost, 0 neither controls it after
    active, fought, turn = {}, set(), game.turn_number()
    waiting = {}                             # own unit id → its records this turn, until it fights
    while not game.done() and game.num_decisions() < max_decisions:
        # Combats: which units fight this turn, and who comes out controlling the battlefield.
        if game.turn_number() != turn:
            turn, fought, waiting = game.turn_number(), set(), {}
        combats, controllers = combats_now(game, model_seat)
        for slot in set(active) - set(combats):
            combat_results.append({1: 1, 2: -1}.get(controllers[slot], 0))
        active = combats
        for units in combats.values():
            fought |= units
        for unit_id in [u for u in waiting if u in fought]:
            for record_index in waiting.pop(unit_id):
                records[record_index]["fought_this_turn"] = 1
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
            if record["picked_own"]:
                record["fought_this_turn"] = int(record["unit_id"] in fought)
                if not record["fought_this_turn"]:
                    waiting.setdefault(record["unit_id"], []).append(len(records))
            records.append({"game": number, **record})
        game.step(index)
    won = int(game.done() and game.winner() == model_seat)
    return records, won, combat_results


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
    all_records = [record for game_records, _, _ in results for record in game_records]
    records = [record for record in all_records if record["effect"] > 0]     # 0 = no card (e.g. moving a unit)
    wins = sum(won for _, won, _ in results)
    combats = [result for _, _, game_combats in results for result in game_combats]

    cards = card_table(cfg.alpharune_dir)
    by_effect = defaultdict(list)
    for record in records:
        by_effect[record["effect"]].append(record)

    print(f"{args.games} games in {time.time() - start:.0f} s vs {args.opponent}, model won {wins}"
          f"{'  (greedy)' if args.greedy else ''}")
    print(f"{len(records)} card effects aimed at a unit on the board"
          f" ({sum(r['had_choice'] for r in records)} with both its own and enemy units to pick from)\n")
    print(f"  {'effect':<24} {'casts':>5}  {'own':>5}  {'opp.':>5}  {'own, no enemy option':>20}"
          f"  {'own when both':>13}  {'opp. & exhausted':>16}   card text")
    for effect, rows in sorted(by_effect.items(), key=lambda item: -len(item[1])):
        name, text = cards.get(effect, (f"card {effect}", ""))
        own = sum(r["picked_own"] for r in rows)
        forced_own = sum(r["picked_own"] and r["opponent_options"] == 0 for r in rows)
        both = [r for r in rows if r["had_choice"]]
        own_when_both = f"{sum(r['picked_own'] for r in both) / len(both):.0%} ({len(both)})" if both else "-"
        opponent_exhausted = sum((not r["picked_own"]) and r["picked_exhausted"] for r in rows)
        print(f"  {name[:24]:<24} {len(rows):>5}  {own / len(rows):>5.0%}  {1 - own / len(rows):>5.0%}"
              f"  {forced_own / len(rows):>20.0%}  {own_when_both:>13}  {opponent_exhausted / len(rows):>16.0%}"
              f"   {text[:80]}")
    print("\n  own / opp.: share of all casts aimed at its own unit / the opponent's."
          "\n  own, no enemy option: share of all casts aimed at its own unit because no enemy unit"
          "\n    could be targeted (casting the card then was the choice)."
          "\n  own when both: of the casts where it could pick either, the share aimed at its own unit"
          " (and how many such casts)."
          "\n  opp. & exhausted: share of all casts aimed at an exhausted enemy unit"
          " (for a \"ready\" effect, a real gift to the opponent).")

    # Timing: of the effects aimed at its own units, how many went on a unit that fought that turn.
    own = defaultdict(list)
    for record in all_records:
        if record["picked_own"] and record["effect"] > 0:      # 0 = no card (e.g. moving a unit)
            own[record["effect"]].append(record)
    won_combats, lost_combats = combats.count(1), combats.count(-1)
    print(f"\nCombats: {len(combats) / args.games:.2f} per game ({len(combats)} in {args.games} games);"
          f" the model won {won_combats}, lost {lost_combats}, {len(combats) - won_combats - lost_combats} neither")
    print(f"\n  {'aimed at its own unit':<28} {'times':>5}  {'fought that turn':>16}   card text")
    for effect, rows in sorted(own.items(), key=lambda item: -len(item[1]))[:12]:
        name, text = cards.get(effect, (f"card {effect}", ""))
        fought = sum(r["fought_this_turn"] for r in rows)
        print(f"  {name[:28]:<28} {len(rows):>5}  {fought / len(rows):>16.0%}   {text[:90]}")
    print("\n  fought that turn: the unit was in a combat (at a contested battlefield with enemy units)"
          "\n  at some point that turn, when or after the effect was aimed at it. For a \"this turn\""
          "\n  buff, the rest is wasted; for other effects (ready, shield, ...) it's just context.")

    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["game", "effect", "card", "unit_id", "had_choice",
                                                      "picked_own", "picked_exhausted", "fought_this_turn",
                                                      "own_options", "opponent_options",
                                                      "opponent_exhausted_options"])
            writer.writeheader()
            for record in all_records:
                writer.writerow({**record, "card": cards.get(record["effect"], ("?",))[0]})
        print(f"\n  per-choice rows: {args.csv}")


if __name__ == "__main__":
    main()
