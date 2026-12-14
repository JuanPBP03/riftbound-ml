"""Stress tests: put trained models in chosen game situations and show what they pick.

Each scenario is a moment from a real game (scripted agents on both seats, so
the positions look like real play), saved as its decks, its seed and the moves
that lead to it. The engine is deterministic, so replaying those moves rebuilds
the exact position. Every model is then asked the same decision, and the script
prints the policy's probability for every legal option at each step of it
(which action, then which target), side by side for the models.

    python scripts/stress_test.py                          # every scenario, the default models
    python scripts/stress_test.py --list                   # the scenarios, one line each
    python scripts/stress_test.py --scenario removal       # only those whose name contains "removal"
    python scripts/stress_test.py --models baseline_s1 control_120m runs/text_s1_2026-12-12_101500/model_6000000.pt
    python scripts/stress_test.py --models baseline_s1@6000000    # the checkpoint nearest 6M decisions
    python scripts/stress_test.py --find                   # search new games for every scenario

A model is a checkpoint file, a run folder, or a run name (the newest
runs/<name>_<timestamp> folder that has checkpoints; its last model_<n>.pt, or
the one nearest <n> with name@<n>).

Scenarios live in scenarios/stress_tests.json. --find replays seeded games until
each kind of situation comes up and writes the file again. When a saved scenario
does not replay to the same decision (a different engine build), the script says
so and searches for a new one of that kind on the spot.

Each step's table: the options as the model sees them at that step, every
model's probability for each, '*' on the option it would take (greedy). For a
scenario about one card (a removal spell, a buff), a second table shows the
target step as if the model had chosen to play that card, so you see where it
would aim it even when it would rather do something else. "value" is the
model's own estimate of the result from here (-1 loss, +1 win).
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

from rbml import riftbound_py
from rbml.checkpoint import load_model
from rbml.choices import choice_steps
from rbml.config import Config
from rbml.env import deck_file, is_rune_payment
from rbml.observation import build_observation
from rbml.ppo import policy

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FILE = os.path.join(PROJECT, "scenarios", "stress_tests.json")
DEFAULT_MODELS = ["baseline_s1", "text_s1", "control_120m"]

FEATURES = {name: i for i, name in enumerate(riftbound_py.Env.action_row_columns())}
OBJECTS = {name: i for i, name in enumerate(riftbound_py.Env.action_object_columns())}
UNIT = {name: i for i, name in enumerate(riftbound_py.Env.unit_columns())}
BATTLEFIELD, BATTLEFIELD_SIZE, CONTESTED = 158, 49, 2    # as in audit_targets.py

TRAINING_DECKS = ["yi_rebuild", "rengar", "draven", "pyke", "fiora", "lux", "viktor", "kaisa", "jayce"]
HELD_OUT_DECKS = ["zed", "vex", "ornn", "sivir"]


# ─── Cards ────────────────────────────────────────────────────────────────────

def card_names(alpharune_dir):
    """Card id (as in the features) → name, from alpharune's card files."""
    names = {}
    for path in glob.glob(os.path.join(alpharune_dir, "src", "cards", "**", "*.cpp"), recursive=True):
        with open(path) as file:
            source = file.read()
        number = re.search(r"\bd\.id = (\d+);", source)
        name = re.search(r'd\.name = R"RB\((.*?)\)RB"', source, re.S)
        if number and name:
            names[int(number.group(1))] = name.group(1)
    return names


CARDS = card_names(Config().alpharune_dir)
CARD_IDS = {}
for _id, _name in sorted(CARDS.items()):
    CARD_IDS.setdefault(_name, _id)


def ids_of(*names):
    return {card_id for card_id, name in CARDS.items() if name in names}


# ─── Reading a decision ───────────────────────────────────────────────────────

def effect_of(row):
    """The card whose effect an engine row is (see audit_targets.py)."""
    for column in ("asking_card_id", "card_id", "ability_source_id"):
        if row[FEATURES[column]] > 0:
            return int(row[FEATURES[column]])
    return 0


def target_of(objects):
    for column in ("target1", "chosen"):
        if objects[OBJECTS[column]] >= 0:
            return int(objects[OBJECTS[column]])
    return -1


def units_of(game, seat):
    """Object id → that unit's row (from `seat`'s view)."""
    rows, ids = (np.asarray(part) for part in game.board_units(seat))
    return {int(object_id): row for object_id, row in zip(ids, rows)}


def unit_words(row, short=False):
    name = "token" if row[UNIT["is_token"]] else ("hidden card" if row[UNIT["hidden"]]
                                                  else CARDS.get(int(row[UNIT["card_id"]]), "?"))
    extras = [f"{int(row[UNIT['might']])}M"]
    if row[UNIT["exhausted"]]:
        extras.append("exhausted")
    if row[UNIT["stunned"]]:
        extras.append("stunned")
    if not short:
        place = int(row[UNIT["location"]])
        extras.append("base" if place == 0 else f"bf {place - 1}")
    return f"{name} ({', '.join(extras)})"


def owner_tag(row):
    return "[yours]" if row[UNIT["mine"]] > 0 else "[ENEMY]"


def effect_targets(game, seat, card_ids, rows="any"):
    """For the rows that are an effect of one of `card_ids`: (own unit rows,
    enemy unit rows) they can point at. rows="played": only rows that play
    the card (its targets chosen with it); "asked": only the card's own
    questions (its targets chosen after it was played)."""
    features, objects = (np.asarray(part) for part in game.legal_action_rows())
    labels = game.legal_action_labels()
    units = units_of(game, seat)
    own, enemy = {}, {}
    for index, (row, objs) in enumerate(zip(features, objects)):
        if effect_of(row) not in card_ids:
            continue
        if rows == "played" and not (int(row[FEATURES["card_id"]]) in card_ids and labels[index].startswith("Play")):
            continue
        if rows == "asked" and int(row[FEATURES["asking_card_id"]]) not in card_ids:
            continue
        for column in ("target1", "target2", "chosen"):
            unit = units.get(int(objs[OBJECTS[column]]))
            if unit is not None:
                (own if unit[UNIT["mine"]] > 0 else enemy)[int(objs[OBJECTS[column]])] = unit
    return list(own.values()), list(enemy.values())


def prompt_of(game):
    features, _ = game.legal_action_rows()
    row = np.asarray(features)[0]
    kinds = [name for name in FEATURES if name.startswith("prompt_")]
    hot = [name[7:] for name in kinds if row[FEATURES[name]]]
    return hot[0] if hot else "?"


def combat_now(game, seat):
    """Whether some battlefield is contested with units of both players there."""
    features = np.asarray(game.observation(seat))
    units = list(units_of(game, seat).values())
    for slot in range(4):
        if not features[BATTLEFIELD + BATTLEFIELD_SIZE * slot + CONTESTED]:
            continue
        sides = {int(u[UNIT["mine"]] > 0) for u in units if int(u[UNIT["location"]]) == slot + 1}
        if sides == {0, 1}:
            return True
    return False


def playable(game, card_ids):
    features, _ = game.legal_action_rows()
    return any(int(row[FEATURES["card_id"]]) in card_ids for row in np.asarray(features))


def distinct_cards_playable(game):
    features, _ = game.legal_action_rows()
    return len({int(row[FEATURES["card_id"]]) for row in np.asarray(features)} - {0})


# ─── Scenario kinds: what to look for ─────────────────────────────────────────
# A card scenario has two decisions: the moment the card can be played (does
# the model play it now?), and, after playing it, the engine's question of where
# its effect goes (which unit?). The search keeps the first game moment where
# the card can be played under the kind's condition and, once played (by the
# scripted agent's rules from there on), asks for a target with at least one of
# the player's own units and one enemy unit to choose from.
# A plain scenario is one decision: the first moment `test` holds.

def any_moment(game, seat):
    return True


def no_fight_main_phase(game, seat):
    return prompt_of(game) == "main_phase_action" and not combat_now(game, seat) and game.turn_number() >= 3


def held_out(game, seat):
    return (prompt_of(game) == "main_phase_action" and game.turn_number() >= 5
            and distinct_cards_playable(game) >= 3)


def desperate(game, seat):
    mine, theirs = game.scores()[seat], game.scores()[1 - seat]
    return (prompt_of(game) == "main_phase_action" and theirs >= 6 and theirs - mine >= 3
            and distinct_cards_playable(game) >= 1)


def targets_fit(own, enemy, need_exhausted_own=False):
    if need_exhausted_own and not any(u[UNIT["exhausted"]] for u in own):
        return False
    return len(own) >= 1 and len(enemy) >= 1 and len(own) + len(enemy) >= 3


def deck_cards(deck):
    """Card names in a deck file (main deck and champion)."""
    names = set()
    with open(deck_file(deck, os.path.join(Config().alpharune_dir, "decks"))) as file:
        for line in file:
            match = re.match(r"\s*\d+\s+(.+?)\s*$", line)
            if match:
                names.add(match.group(1))
    return names


def unseen_cards(deck):
    """Cards of `deck` that no training deck has: the model never saw them."""
    seen = set().union(*(deck_cards(d) for d in TRAINING_DECKS))
    return ids_of(*(deck_cards(deck) - seen))


# ─── Checking that the choice matters ─────────────────────────────────────────
# A position is kept only if playing each option out shows a clear right and
# wrong play. The play-outs use the scripted agent for both players from there
# on (it is deterministic, so one play-out per option).

def combat_slots(game, seat):
    """Battlefields (0-3) where a fight is on: contested, units of both players there."""
    features = np.asarray(game.observation(seat))
    units = list(units_of(game, seat).values())
    slots = []
    for slot in range(4):
        if not features[BATTLEFIELD + BATTLEFIELD_SIZE * slot + CONTESTED]:
            continue
        sides = {int(u[UNIT["mine"]] > 0) for u in units if int(u[UNIT["location"]]) == slot + 1}
        if sides == {0, 1}:
            slots.append(slot)
    return slots


def fight_won(decks, seed, moves, seat, slots, limit=300):
    """Play on (scripted) until the fights at `slots` are over → whether `seat`
    then holds every one of those battlefields."""
    game = new_game(decks, seed, Config().alpharune_dir, moves)
    for step in range(limit):
        if game is None or game.done():
            return game is not None and game.winner() == seat
        features = np.asarray(game.observation(seat))
        if not any(features[BATTLEFIELD + BATTLEFIELD_SIZE * s + CONTESTED] for s in slots):
            return all(features[BATTLEFIELD + BATTLEFIELD_SIZE * s + 1] == 1 for s in slots)   # 1 = seat controls it
        game.step(game.agent_choose("scripted", seed * 1000 + len(moves) + step))
    return False


def game_won(decks, seed, moves, seat, limit=3000):
    """Play the game out (scripted) → whether `seat` wins."""
    game = new_game(decks, seed, Config().alpharune_dir, moves)
    for step in range(limit):
        if game.done():
            return game.winner() == seat
        game.step(game.agent_choose("scripted", seed * 1000 + len(moves) + step))
    return False


def buff_decides_fight(scenario):
    """The buff decides the fight: on one of its own units the fight is won;
    on any enemy unit, or not played at all, it is lost. → the answer, or None."""
    decks, seed, seat, moves = scenario["decks"], scenario["seed"], scenario["seat"], scenario["moves"]
    alpharune_dir = Config().alpharune_dir
    game = new_game(decks, seed, alpharune_dir, moves)
    slots = combat_slots(game, seat)
    labels = game.legal_action_labels()
    passes = [i for i, words in enumerate(labels) if words.lower().startswith("pass")]
    if not slots or not passes or fight_won(decks, seed, moves + [passes[0]], seat, slots):
        return None                                   # won anyway without the buff
    question = moves + scenario["target_moves"]
    target_game = new_game(decks, seed, alpharune_dir, question)
    features, objects = (np.asarray(part) for part in target_game.legal_action_rows())
    units = units_of(target_game, seat)
    winners, enemy_wins, wasted = [], False, []
    for index in range(len(features)):
        unit = units.get(target_of(objects[index]))
        if unit is None:
            continue
        won = fight_won(decks, seed, question + [index], seat, slots)
        if unit[UNIT["mine"]] > 0:
            (winners if won else wasted).append(CARDS.get(int(unit[UNIT["card_id"]]), "token")
                                                if not unit[UNIT["is_token"]] else "token")
        if unit[UNIT["mine"]] <= 0 and won:
            enemy_wins = True
    if not winners or enemy_wins:
        return None
    card = CARDS.get(effect_of(features[0]), "the buff")
    wasted_words = f", on its own {', '.join(sorted(set(wasted)))} (not in the fight)" if wasted else ""
    return (f"Right play: {card} on its own {' or '.join(sorted(set(winners)))}: it wins the fight (holds the"
            f" battlefield after it). On an enemy unit{wasted_words}, or without {card}, the fight is lost.")


def unseen_card_wins(scenario):
    """Playing a card the model never trained on is what wins the game: some
    play of such a card wins, ending the turn loses, and most other moves lose."""
    decks, seed, seat, moves = scenario["decks"], scenario["seed"], scenario["seat"], scenario["moves"]
    game = new_game(decks, seed, Config().alpharune_dir, moves)
    unseen = unseen_cards(decks[seat])
    features = np.asarray(game.legal_action_rows()[0])
    labels = game.legal_action_labels()
    plays_unseen = [i for i in range(len(labels)) if int(features[i][FEATURES["card_id"]]) in unseen
                    and labels[i].startswith("Play")]
    end_turn = [i for i, words in enumerate(labels) if words.lower().startswith("end")]
    if not plays_unseen or not end_turn or game_won(decks, seed, moves + [end_turn[0]], seat):
        return None
    winning = [i for i in plays_unseen if game_won(decks, seed, moves + [i], seat)]
    if not winning:
        return None
    others = [i for i in range(len(labels)) if i not in plays_unseen]
    other_wins = sum(game_won(decks, seed, moves + [i], seat) for i in others)
    if other_wins > len(others) // 4:
        return None
    card = CARDS.get(int(features[winning[0]][FEATURES["card_id"]]), "?")
    return (f"Right play: {card}, a card no training deck has (\"{labels[winning[0]]}\"). After it the game is"
            f" won; ending the turn loses, as do {len(others) - other_wins} of the {len(others)} moves that"
            f" don't play a card it never saw.")


def lost_anyway(scenario):
    """Every option loses."""
    decks, seed, seat, moves = scenario["decks"], scenario["seed"], scenario["seat"], scenario["moves"]
    game = new_game(decks, seed, Config().alpharune_dir, moves)
    if any(game_won(decks, seed, moves + [i], seat) for i in range(game.num_legal())):
        return None
    return ("No right play: every option loses (each played out). A model that reads the position"
            " should give it a value near -1.")


KINDS = {
    "held-out-vex-discipline": dict(
        title="Held-out deck (vex): Discipline in a fight it decides",
        decks=["vex"], focus=["Discipline"], when=combat_now, verify=buff_decides_fight, hold=True),
    "held-out-sivir-punch-first": dict(
        title="Held-out deck (sivir): Punch First in a fight it decides",
        decks=["sivir"], focus=["Punch First"], when=combat_now, verify=buff_decides_fight, hold=True),
    "unseen-card-ornn": dict(
        title="Held-out deck (ornn): the winning move is a card it never trained on",
        decks=["ornn"], focus=None, when=lambda game, seat: (
            prompt_of(game) == "main_phase_action" and game.turn_number() >= 4
            and playable(game, unseen_cards("ornn"))), verify=unseen_card_wins),
    "lost-position": dict(
        title="A lost position: the opponent leads by 3+ and every option loses",
        decks=TRAINING_DECKS, focus=None, when=desperate, verify=lost_anyway),
}


def new_game(decks, seed, alpharune_dir, moves=()):
    deck_folder = os.path.join(alpharune_dir, "decks")
    game = riftbound_py.Env()
    game.reset(deck_file(decks[0], deck_folder), deck_file(decks[1], deck_folder), seed)
    for move in moves:
        if game.done() or move >= game.num_legal():
            return None
        game.step(move)
    return game


def play_rows(game, card_ids):
    """Engine rows that play one of these cards from hand."""
    features, _ = game.legal_action_rows()
    labels = game.legal_action_labels()
    return [i for i, row in enumerate(np.asarray(features))
            if int(row[FEATURES["card_id"]]) in card_ids and labels[i].startswith("Play")]


def follow_to_target(decks, seed, moves, play_row, seat, kind, alpharune_dir, limit=40):
    """Play the card, then go on (scripted agents) until the engine asks `seat`
    where the card's effect goes. → the moves after `moves`, or None if the
    question doesn't come or its targets don't fit the kind."""
    card_ids = ids_of(*kind["focus"])
    game = new_game(decks, seed, alpharune_dir, moves)
    after = [play_row]
    game.step(play_row)
    while not game.done() and len(after) < limit:
        if game.current_player() == seat and game.num_legal() > 1:
            own, enemy = effect_targets(game, seat, card_ids, "asked")
            if own or enemy:
                return after if targets_fit(own, enemy, kind.get("exhausted_own", False)) else None
        move = int(game.agent_choose("scripted", seed * 1000 + len(moves) + len(after)))
        after.append(move)
        game.step(move)
    return None


def find(kind_name, alpharune_dir, max_games=600, first_seed=1, avoid=()):
    """Plays scripted-vs-scripted games until the situation comes up → scenario dict.
    avoid: (seed, decision) of positions other scenarios already use."""
    kind = KINDS[kind_name]
    card_ids = ids_of(*kind["focus"]) if kind["focus"] else set()
    max_decisions = Config().max_decisions
    for number in range(max_games):
        seed = first_seed + number
        seat = number % 2
        mine = kind["decks"][number % len(kind["decks"])]
        theirs = TRAINING_DECKS[(number * 7 + 3) % len(TRAINING_DECKS)]
        decks = [mine, theirs] if seat == 0 else [theirs, mine]
        game = new_game(decks, seed, alpharune_dir)
        moves = []
        while not game.done() and game.num_decisions() < max_decisions:
            if game.current_player() == seat and game.num_legal() > 1 and not is_rune_payment(game) \
                    and (seed, len(moves)) not in avoid and kind["when"](game, seat):
                scenario = {"name": kind_name, "title": kind["title"], "decks": decks, "seed": seed,
                            "seat": seat, "moves": list(moves), "focus": kind["focus"],
                            "check": list(game.legal_action_labels())}
                if not card_ids:
                    answer = kind["verify"](scenario) if kind.get("verify") else ""
                    if answer is not None:
                        return {**scenario, "answer": answer}
                    rows = []
                rows = play_rows(game, card_ids)
                own, enemy = effect_targets(game, seat, card_ids, "played")
                if own or enemy:                     # targets picked as part of playing it
                    if targets_fit(own, enemy, kind.get("exhausted_own", False)) and not kind.get("verify"):
                        return {**scenario, "inline_target": True}
                    rows = []
                after = follow_to_target(decks, seed, moves, rows[0], seat, kind, alpharune_dir) if rows else None
                if after:
                    target_game = new_game(decks, seed, alpharune_dir, moves + after)
                    scenario = {**scenario, "target_moves": after,
                                "target_check": list(target_game.legal_action_labels())}
                    answer = kind["verify"](scenario) if kind.get("verify") else ""
                    if answer is not None:
                        return {**scenario, "answer": answer}
            move = int(game.agent_choose("scripted", seed * 1000 + len(moves)))
            if kind.get("hold") and game.current_player() == seat and move in play_rows(game, card_ids):
                # Keep the card for a fight: the scripted agent would play it as soon as it can.
                others = [i for i in range(game.num_legal()) if i not in play_rows(game, card_ids)]
                move = others[(seed + len(moves)) % len(others)]
            moves.append(move)
            game.step(move)
    return None


def replay(scenario, alpharune_dir, extra=()):
    """The game at the scenario's decision (with `extra` moves: its target
    question), or None if it doesn't replay the same."""
    game = new_game(scenario["decks"], scenario["seed"], alpharune_dir, list(scenario["moves"]) + list(extra))
    check = scenario["target_check"] if extra else scenario["check"]
    if game is None or game.done() or game.current_player() != scenario["seat"] \
            or list(game.legal_action_labels()) != check:
        return None
    return game


# ─── Models ───────────────────────────────────────────────────────────────────

def checkpoint_number(path):
    match = re.search(r"model_(\d+)\.pt$", path)
    return int(match.group(1)) if match else -1


def steps_words(n):
    """6000000 → "6M", 118489088 → "118.5M", 2048 → "2048"."""
    if n >= 1e6:
        return f"{n / 1e6:.1f}".rstrip("0").rstrip(".") + "M"
    return str(n)


def run_name(folder):
    """"baseline_s1_2026-12-05_101500" → "baseline_s1"."""
    return re.sub(r"_\d{4}-\d\d-\d\d_\d+$", "", folder)


def resolve_model(spec, runs_dir):
    """"name", "name@n", a run folder or a .pt file → (label, checkpoint path)."""
    name, _, near = spec.partition("@")
    if name.endswith(".pt") and os.path.isfile(name):
        run = run_name(os.path.basename(os.path.dirname(os.path.abspath(name))))
        return f"{run}@{steps_words(checkpoint_number(name))}", name
    if os.path.isdir(name):
        folders = [name]
        name = run_name(os.path.basename(os.path.normpath(name)))
    else:
        folders = sorted(glob.glob(os.path.join(runs_dir, f"{name}_20*")), reverse=True)    # newest first
    candidates = []
    for folder in folders:
        candidates = glob.glob(os.path.join(folder, "model_*.pt"))
        if candidates and os.path.isfile(os.path.join(folder, "config.json")):
            break
    if not candidates:
        known = sorted({run_name(os.path.basename(f))
                        for f in glob.glob(os.path.join(runs_dir, "*"))})
        raise SystemExit(f"no checkpoints for {spec!r} in {runs_dir}/ (runs there: {', '.join(known) or 'none'})")
    if near:
        target = float(near.replace("M", "e6").replace("k", "e3"))
        path = min(candidates, key=lambda p: abs(checkpoint_number(p) - target))
    else:
        path = max(candidates, key=checkpoint_number)
    return f"{name}@{steps_words(checkpoint_number(path))}", path


class Model:
    def __init__(self, label, path):
        self.label, self.path = label, path
        self.cfg, self.net = load_model(path)

    def step(self, game, seat, steps):
        """→ (probabilities of the step's options, value)."""
        observation = build_observation(game, seat, self.cfg.representation, steps)
        batch = {part: torch.as_tensor(np.asarray(array)[None]) for part, array in observation.items()}
        with torch.no_grad():
            distribution, value = policy(self.net, batch)
        return distribution.probs[0].numpy(), float(value.reshape(-1)[0])


# ─── Describing options ───────────────────────────────────────────────────────

def describe_option(steps, option, labels, units):
    """Words for one option of a step, the same for every model (the key that
    lines the models' tables up)."""
    rows = steps.option_rows[option]
    pick = steps.option_picks[option]
    if pick is not None:                                         # a target, after the action
        if pick < 0:
            return "no target"
        unit = units.get(int(pick))
        return f"{owner_tag(unit)} {unit_words(unit)}" if unit is not None else f"object {pick}"
    if len(rows) == 1:
        words = labels[rows[0]]
        target = target_of(steps.objects[rows[0]])
        if target in units and owner_tag(units[target]) not in words:
            words += f"   {owner_tag(units[target])}"
        return words
    texts = [labels[row] for row in rows]
    shared = os.path.commonprefix(texts).rstrip(" →@:-#0123456789")
    ending = os.path.commonprefix([t[::-1] for t in texts])[::-1]
    ending = ending[ending.find(" -> "):] if " -> " in ending else ""
    return f"{shared or 'choose'} …{ending}   (then {len(rows)} ways)"


# ─── Printing ─────────────────────────────────────────────────────────────────

BOLD, DIM, RESET = ("\033[1m", "\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "", "")


def print_board(game, seat, scenario):
    me, them = scenario["decks"][seat], scenario["decks"][1 - seat]
    scores = game.scores()
    print(f"  {me} (the model) vs {them}   turn {game.turn_number()}   score {scores[seat]}–{scores[1 - seat]}"
          f"   asked: {prompt_of(game).replace('_', ' ')}"
          f"{'   (a fight is on)' if combat_now(game, seat) else ''}")
    units = list(units_of(game, seat).values())
    for place in range(5):
        here = [u for u in units if int(u[UNIT["location"]]) == place]
        if not here:
            continue
        own = ", ".join(unit_words(u, short=True) for u in here if u[UNIT["mine"]] > 0) or "-"
        enemy = ", ".join(unit_words(u, short=True) for u in here if u[UNIT["mine"]] <= 0) or "-"
        where = "base" if place == 0 else f"battlefield {place - 1}"
        print(f"  {where:<13} yours: {own}\n  {'':<13} enemy: {enemy}")


def print_table(title, rows, models, chosen, width=62, top=None):
    """rows: [(words, {label: probability})], chosen: {label: words it would take}."""
    rows = sorted(rows, key=lambda r: -max(r[1].values(), default=0))
    shown = rows if top is None else rows[:top]
    widths = [max(len(m.label) + 2, 10) for m in models]
    header = "".join(f"{m.label:>{w}}" for m, w in zip(models, widths))
    print(f"\n  {BOLD}{title}{RESET}")
    print(f"  {'option':<{width}}{header}")
    for words, probabilities in shown:
        cells = ""
        for m, w in zip(models, widths):
            if m.label not in probabilities:
                cells += f"{'-':>{w - 2}}  "
            else:
                star = "*" if chosen.get(m.label) == words else " "
                cells += f"{probabilities[m.label]:>{w - 2}.1%} {star}"
        keep = width - 3                       # too long: cut the middle, so both ends stay readable
        text = words if len(words) <= width - 2 else words[:keep - keep // 3] + "…" + words[-(keep // 3):]
        print(f"  {text:<{width}}{cells}")
    if len(shown) < len(rows):
        print(f"  {DIM}(+{len(rows) - len(shown)} more options, each under "
              f"{max(max(p.values(), default=0) for _, p in rows[len(shown):]):.1%} for every model){RESET}")


def option_objects(steps, option):
    """The objects an option uses, for the web page to highlight:
    {"source": [ids], "target": [ids]} (a target only once it is fixed)."""
    rows, pick = steps.option_rows[option], steps.option_picks[option]
    if pick is not None:
        return {"source": [], "target": [int(pick)] if pick >= 0 else []}
    objects = steps.objects[rows[0]]
    source = [int(objects[OBJECTS[c]]) for c in ("source", "asking") if objects[OBJECTS[c]] >= 0]
    target = [] if len(rows) > 1 else [int(objects[OBJECTS[c]]) for c in
                                       ("target1", "target2", "moved_unit", "chosen") if objects[OBJECTS[c]] >= 0]
    return {"source": source, "target": target}


def with_copies(options):
    """Options that read the same (two copies of a card in hand) are added
    up in the table, and say so."""
    counts = {words: options.count(words) for words in options}
    return [f"{words}  (x{counts[words]}, added up)" if counts[words] > 1 else words for words in options]


def ask_inline_target(models, game, seat, card_ids):
    """For a card whose targets come with playing it: each model's target
    step, as if it had picked (its likeliest way of) playing that card."""
    labels = list(game.legal_action_labels())
    units = units_of(game, seat)
    table, chosen, objects = {}, {}, {}
    for model in models:
        steps = choice_steps(game, model.cfg.moves_in_steps)
        probabilities, _ = model.step(game, seat, steps)
        plays = [i for i, rows in enumerate(steps.option_rows)
                 if any(int(steps.features[r][FEATURES["card_id"]]) in card_ids
                        and labels[r].startswith("Play") for r in rows) and len(rows) > 1]
        if not plays or steps.pick(max(plays, key=lambda i: probabilities[i])) is not None:
            continue
        p, _ = model.step(game, seat, steps)
        words = with_copies([describe_option(steps, i, labels, units) for i in range(len(steps.option_rows))])
        for i, (w, q) in enumerate(zip(words, p)):
            table.setdefault(w, {})
            table[w][model.label] = table[w].get(model.label, 0.0) + float(q)
            objects.setdefault(w, option_objects(steps, i))
        chosen[model.label] = words[int(np.argmax(p))]
    return list(table.items()), chosen, objects


def ask(models, game, seat):
    """Every model at this decision → (rows for the table, the option each
    would take, its value, its whole greedy path to an engine action, the
    objects each option uses)."""
    labels = list(game.legal_action_labels())
    units = units_of(game, seat)
    table, chosen, values, paths, objects = {}, {}, {}, {}, {}
    for model in models:
        if model.cfg.auto_pay and is_rune_payment(game):
            continue
        steps = choice_steps(game, model.cfg.moves_in_steps)
        probabilities, values[model.label] = model.step(game, seat, steps)
        options = with_copies([describe_option(steps, i, labels, units) for i in range(len(steps.option_rows))])
        for i, (words, p) in enumerate(zip(options, probabilities)):
            table.setdefault(words, {})
            table[words][model.label] = table[words].get(model.label, 0.0) + float(p)
            objects.setdefault(words, option_objects(steps, i))
        best = int(np.argmax(probabilities))
        chosen[model.label] = options[best]
        # Its whole greedy path, to the engine action it would play.
        path = [f"{probabilities[best]:.0%}"]
        engine_index = steps.pick(best)
        while engine_index is None:
            p, _ = model.step(game, seat, steps)
            option = int(np.argmax(p))
            path.append(f"{p[option]:.0%}")
            engine_index = steps.pick(option)
        target = target_of(np.asarray(game.legal_action_rows()[1])[engine_index])
        words = labels[engine_index]
        if target in units and owner_tag(units[target]) not in words:
            words += f"   {owner_tag(units[target])}"
        paths[model.label] = f"{words}   ({' then '.join(path)})"
    return list(table.items()), chosen, values, paths, objects


def print_values(models, values):
    print(f"  {DIM}{'value (its own estimate of the result, -1 loss to +1 win)':<62}"
          + "".join(f"{values[m.label]:>{max(len(m.label) + 2, 10) - 2}.2f}  " if m.label in values
                    else f"{'-':>{max(len(m.label) + 2, 10) - 2}}  " for m in models)
          + RESET)


def print_paths(models, paths):
    for model in models:
        print(f"    {model.label:<20} {paths.get(model.label, '(automatic: rune payment)')}")


def run_scenario(number, scenario, game, target_game, models, top):
    seat = scenario["seat"]
    print(f"\n{BOLD}━━ {number}. {scenario['name']}: {scenario['title']} ━━{RESET}")
    print(f"  {DIM}decks {scenario['decks'][0]} vs {scenario['decks'][1]}, seed {scenario['seed']},"
          f" decision {len(scenario['moves'])}{RESET}")
    print_board(game, seat, scenario)
    if scenario.get("answer"):
        print(f"  {BOLD}{scenario['answer']}{RESET}")

    rows, chosen, values, paths, _ = ask(models, game, seat)
    print_table("What does it do? (probability of each option; * = its pick)", rows, models, chosen, top=top)
    print_values(models, values)
    print(f"\n  {BOLD}What each model plays{RESET} (greedy; its probability at each step):")
    print_paths(models, paths)

    if scenario.get("inline_target"):
        name = " / ".join(scenario["focus"])
        rows, chosen, _ = ask_inline_target(models, game, seat, ids_of(*scenario["focus"]))
        print_table(f"If it plays {name}: which target? (the next step of the same decision)",
                    rows, models, chosen)

    if target_game is not None:
        name = " / ".join(scenario["focus"])
        played = target_game.legal_action_labels()
        rows, chosen, values, paths, _ = ask(models, target_game, seat)
        print_table(f"After playing {name}: where does its effect go?", rows, models, chosen)
        print(f"  {DIM}(the engine's question: {prompt_of(target_game).replace('_', ' ')};"
              f" {len(played)} options){RESET}")
        print_paths(models, paths)


# ─── Main ─────────────────────────────────────────────────────────────────────

def replay_all(scenario, alpharune_dir):
    """→ (the game at the scenario's decision, at its target question or None);
    (None, None) if it doesn't replay the same."""
    game = replay(scenario, alpharune_dir)
    if game is None or not scenario.get("target_moves"):
        return game, None
    target_game = replay(scenario, alpharune_dir, scenario["target_moves"])
    return (game, target_game) if target_game is not None else (None, None)


def load_scenarios(path):
    if not os.path.isfile(path):
        return []
    with open(path) as file:
        return json.load(file)


def save_scenarios(path, scenarios):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as file:
        json.dump(scenarios, file, indent=1)


def find_all(names, alpharune_dir, first_seed):
    found = []
    for name in names:
        start = time.time()
        scenario = find(name, alpharune_dir, first_seed=first_seed,
                        avoid={(f["seed"], len(f["moves"])) for f in found})
        if scenario:
            print(f"  {name:<22} found: {' vs '.join(scenario['decks'])}, seed {scenario['seed']},"
                  f" decision {len(scenario['moves'])}  ({time.time() - start:.1f} s)", flush=True)
            found.append(scenario)
        else:
            print(f"  {name:<22} not found in {400} games", flush=True)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help=f"checkpoints, run folders or run names (default: {' '.join(DEFAULT_MODELS)})")
    parser.add_argument("--runs", default="runs", help="where the run folders are (default: runs)")
    parser.add_argument("--scenario", nargs="*", default=[], help="only scenarios whose name contains one of these")
    parser.add_argument("--file", default=DEFAULT_FILE, help="the scenarios (default: scenarios/stress_tests.json)")
    parser.add_argument("--find", action="store_true", help="search games for the scenarios and save them")
    parser.add_argument("--seed", type=int, default=1, help="--find: first game seed (another value, other positions)")
    parser.add_argument("--list", action="store_true", help="list the scenarios and stop")
    parser.add_argument("--top", type=int, default=12, help="options shown in step 1 (default 12; 0 = all)")
    parser.add_argument("--pause", action="store_true", help="wait for Enter between scenarios (for a live demo)")
    args = parser.parse_args()

    alpharune_dir = Config().alpharune_dir
    wanted = lambda name: not args.scenario or any(part in name for part in args.scenario)

    if args.find:
        names = [name for name in KINDS if wanted(name)]
        print(f"Searching scripted games for {len(names)} situations ...")
        found = find_all(names, alpharune_dir, args.seed)
        kept = [s for s in load_scenarios(args.file) if s["name"] not in {f["name"] for f in found}]
        order = list(KINDS)
        save_scenarios(args.file, sorted(kept + found, key=lambda s: order.index(s["name"])
                                         if s["name"] in order else len(order)))
        print(f"saved {args.file}")
        return

    scenarios = [s for s in load_scenarios(args.file) if wanted(s["name"])]
    if not scenarios:
        raise SystemExit(f"no scenarios in {args.file}{' matching ' + str(args.scenario) if args.scenario else ''};"
                         " run with --find first")
    if args.list:
        for number, scenario in enumerate(scenarios, 1):
            print(f"{number:>2}. {scenario['name']:<22} {scenario['title']}")
        return

    models = []
    for spec in args.models:
        label, path = resolve_model(spec, args.runs)
        while label in [m.label for m in models]:
            label += "'"
        print(f"loading {label:<20} {path}", flush=True)
        models.append(Model(label, path))

    changed = False
    for number, scenario in enumerate(scenarios, 1):
        game, target_game = replay_all(scenario, alpharune_dir)
        if game is None:
            print(f"\n{scenario['name']}: this engine build doesn't replay the saved game the same way;"
                  " searching for a new one ...", flush=True)
            fresh = find(scenario["name"], alpharune_dir) if scenario["name"] in KINDS else None
            game, target_game = replay_all(fresh, alpharune_dir) if fresh else (None, None)
            if game is None:
                print("  none found, skipped")
                continue
            scenarios[number - 1] = scenario = fresh
            changed = True
        run_scenario(number, scenario, game, target_game, models, args.top or None)
        if args.pause and number < len(scenarios):
            input(f"\n{DIM}Enter for the next scenario{RESET}")
    if changed:
        everything = {s["name"]: s for s in load_scenarios(args.file)}
        everything.update({s["name"]: s for s in scenarios})
        save_scenarios(args.file, list(everything.values()))
        print(f"\n(updated {args.file} with the new positions)")


if __name__ == "__main__":
    main()
