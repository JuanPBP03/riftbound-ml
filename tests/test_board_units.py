"""Checks board_units() and legal_action_objects() against the flat observation.

    PYTHONPATH=<build dir> python test_board_units.py <alpharune dir> [num_games]

Plays scripted-vs-scripted games and, at every decision, compares the new unit
listing with the parts of alpharune's observation that describe the same
units: unit counts, total Might and damage per battlefield side and base, the
top-3 Might values, and the top-3 card ids. Then reports how often actions
point at board units.
"""
import os
import sys
from collections import Counter

import numpy as np
from rbml import riftbound_py

ALPHARUNE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/alpharune")
NUM_GAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 100
DECK1 = os.path.join(ALPHARUNE, "decks", "fiora.txt")
DECK2 = os.path.join(ALPHARUNE, "decks", "yi_rebuild.txt")

COLUMNS = riftbound_py.Env.unit_columns()
col = {name: i for i, name in enumerate(COLUMNS)}


def side_start(battlefield, side):          # side 0 = observer's, 1 = opponent's
    return 158 + battlefield * 49 + 9 + side * 20


BASE_START = {0: 18 + 53, 1: 88 + 53}       # observer's / opponent's base block

game = riftbound_py.Env()
decisions = 0
action_rows = Counter()                     # what kinds of objects actions point at
hidden_units = 0

for game_number in range(NUM_GAMES):
    game.reset(DECK1, DECK2, 2000 + game_number)
    while not game.done() and game.num_decisions() < 3000:
        player = game.current_player()
        observation = game.observation(player)
        units, object_ids = game.board_units(player)
        assert units.shape == (len(object_ids), len(COLUMNS))
        assert len(set(object_ids.tolist())) == len(object_ids), "duplicate object ids"
        hidden_units += int(units[:, col["hidden"]].sum())

        for side in (0, 1):
            is_side = units[:, col["mine"]] == (1 if side == 0 else 0)
            # Battlefields
            for battlefield in range(4):
                here = units[is_side & (units[:, col["location"]] == battlefield + 1)]
                start = side_start(battlefield, side)
                assert len(here) == observation[start], f"bf{battlefield} side{side}: count"
                assert here[:, col["might"]].sum() == observation[start + 1], "total Might"
                assert here[:, col["damage"]].sum() == observation[start + 2], "total damage"
                top3_might = sorted(here[:, col["might"]], reverse=True)[:3]
                assert list(observation[start + 14:start + 14 + len(top3_might)]) == top3_might, "top-3 Might"
                vector_ids = {i for i in observation[start + 11:start + 14] if i > 0}
                assert vector_ids <= set(here[:, col["card_id"]]), "top-3 card ids"
            # Base
            in_base = units[is_side & (units[:, col["location"]] == 0)]
            base = BASE_START[side]
            assert len(in_base) == observation[base], "base count"
            assert in_base[:, col["might"]].sum() == observation[base + 1], "base total Might"
            assert in_base[:, col["damage"]].sum() == observation[base + 2], "base total damage"
            assert in_base[:, col["exhausted"]].sum() == observation[base + 3], "base exhausted"

        # Actions: which slots point at a listed board unit?
        objects = game.legal_action_objects()
        assert objects.shape == (game.num_legal(), 6)
        listed = set(object_ids.tolist())
        for row in objects:
            for slot, name in enumerate(["source", "target1", "target2", "moved1", "moved2", "chosen"]):
                if row[slot] >= 0:
                    action_rows[(name, row[slot] in listed)] += 1

        decisions += 1
        game.step(game.agent_choose("scripted"))

print(f"{NUM_GAMES} games, {decisions} decisions: all unit checks passed")
print(f"hidden units seen: {hidden_units}")
print("action object references (slot, points at a listed board unit): count")
for key in sorted(action_rows):
    print(f"  {key}: {action_rows[key]}")