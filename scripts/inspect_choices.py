"""See decisions the way the agent sees them.

Plays games (scripted agents on both sides) and prints decisions with each of
the engine's options in words next to what the agent gets for it. Options the
agent sees as identical are marked with the same letter: if their words differ,
the agent cannot tell apart choices that are really different.

    python scripts/inspect_choices.py                       # only problem decisions
    python scripts/inspect_choices.py --all --max 20        # every decision with a question
    python scripts/inspect_choices.py --deck1 all --deck2 all --games 20

This looks at the engine's full list (before choices.py splits it into steps):
two options must differ somewhere in their rows, or in their pointers, for the
agent to be able to tell them apart at some step.
"""
import argparse
import collections
import random

import numpy as np

from rbml import observation_layout as layout
from rbml import riftbound_py
from rbml.config import Config
from rbml.env import deck_pool

COLUMNS = layout.FEATURE_COLUMNS
PROMPT_KINDS = [c for c in COLUMNS if c.startswith("prompt_")]
ROLES = [c for c in COLUMNS if c.startswith("role_")]
PLACES = [c for c in COLUMNS if c.startswith("place_")]
IDS = [c for c in COLUMNS if c.endswith("_id")]


def describe(row):
    """The parts of one row worth reading, as short text."""
    get = lambda name: row[COLUMNS.index(name)]
    role = next((r[5:] for r in ROLES if get(r)), "-")
    place = next((p[6:] for p in PLACES if get(p)), "-")
    cards = {name[:-3]: int(get(name)) for name in IDS if get(name)}
    return f"role={role:<10} value={int(get('value')):>3} place={place:<13} cards={cards}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deck1", default="fiora")
    parser.add_argument("--deck2", default="yi_rebuild")
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--all", action="store_true", help="every decision with a question, not only problems")
    parser.add_argument("--max", type=int, default=15, help="stop after printing this many decisions")
    args = parser.parse_args()

    cfg = Config()
    pool1, pool2 = deck_pool(args.deck1, cfg.alpharune_dir), deck_pool(args.deck2, cfg.alpharune_dir)
    deck_chooser = random.Random(1)
    printed = decisions = 0
    problem_kinds = collections.Counter()
    for game_number in range(args.games):
        game = riftbound_py.Env()
        game.reset(deck_chooser.choice(pool1), deck_chooser.choice(pool2), game_number + 1)
        while not game.done() and game.num_decisions() < cfg.max_decisions:
            num_options = game.num_legal()
            if num_options > 1:
                decisions += 1
                features, objects = game.legal_action_rows()
                labels = game.legal_action_labels()
                seen = np.concatenate([features, objects[:, layout.POINTER_OBJECT_POSITIONS]], axis=1)
                # A name per distinct row (A..Z, then AA, AB, ...): same name = looks the same.
                letters, look = {}, []
                for row in seen:
                    if row.tobytes() not in letters:
                        number = len(letters)
                        letters[row.tobytes()] = ("" if number < 26 else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[number // 26 - 1]) \
                            + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[number % 26]
                    look.append(letters[row.tobytes()])
                words_per_look = collections.defaultdict(set)
                for option in range(num_options):
                    words_per_look[look[option]].add(labels[option])
                problem = any(len(words) > 1 for words in words_per_look.values())
                kind = PROMPT_KINDS[int(np.argmax(features[0, [COLUMNS.index(k) for k in PROMPT_KINDS]]))][7:]
                if problem:
                    problem_kinds[kind] += 1
                is_question = kind not in ("main_phase", "chain_priority", "showdown_focus")
                if (problem or (args.all and is_question)) and printed < args.max:
                    printed += 1
                    print(f"\ngame {game_number}, decision {game.num_decisions()}, player {game.current_player()}"
                          f" – {kind}{'   <-- different choices look the same' if problem else ''}")
                    for option in range(min(num_options, 30)):
                        print(f"  [{look[option]:>2}] {labels[option][:55]:<55} {describe(features[option])}")
            game.step(game.agent_choose("scripted", game_number))
    total = sum(problem_kinds.values())
    print(f"\n{total} of {decisions} decisions have different choices that look the same; by kind: "
          f"{dict(problem_kinds)}")


if __name__ == "__main__":
    main()
