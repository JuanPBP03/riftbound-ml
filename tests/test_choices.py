"""Checks choices.py on real games: splitting a decision into steps must keep
every engine action reachable, and every path of picks must end at an engine
action that matches the picks (targets, or a mulligan's cards).

    python tests/test_choices.py --games 100                 (moves as one step)
    python tests/test_choices.py --games 100 --moves_in_steps   (moves in two: where, which unit)

For each decision it walks every possible path of picks (all options at every
step) and checks:
    complete   every engine row is reached by some path
    sound      each path's end row has the targets that were picked
    smaller    how many options a step offers, compared with the engine's list
"""
import argparse
import copy
import glob
import os
import random
from collections import Counter

from rbml import riftbound_py
from rbml.choices import NO_PICK, PICK_OBJECTS, ChoiceSteps
from rbml.config import Config


def all_paths(steps):
    """Every way through the steps: yields (picked targets, engine row)."""
    features, _ = steps.options()
    for option in range(len(features)):
        branch = copy.deepcopy(steps)
        target = branch.option_picks[option]
        row = branch.pick(option)
        picked = [target] if steps.stage >= 1 else []
        if row is not None:
            yield picked, row
        else:
            for later, end_row in all_paths(branch):
                yield picked + later, end_row


SLOTS = sum(PICK_OBJECTS.values(), [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--moves_in_steps", action="store_true", help="as config.moves_in_steps")
    args = parser.parse_args()
    decks = sorted(glob.glob(os.path.join(Config().alpharune_dir, "decks", "*.txt")))

    engine_sizes, step_sizes = Counter(), Counter()
    decisions = problems = 0
    for game_number in range(args.games):
        chooser = random.Random(game_number)
        game = riftbound_py.Env()
        game.reset(chooser.choice(decks), chooser.choice(decks), game_number + 1)
        while not game.done() and game.num_decisions() < 3000:
            num_legal = game.num_legal()
            if num_legal > 1:
                decisions += 1
                features, objects = game.legal_action_rows()
                in_progress = game.move_in_progress(game.current_player()) if args.moves_in_steps else (-1, [])
                steps = ChoiceSteps(features, objects, args.moves_in_steps, in_progress)
                reached = set()
                for picked, row in all_paths(steps):
                    reached.add(row)
                    row_targets = {int(t) for t in objects[row][SLOTS] if t != NO_PICK}
                    picked_targets = {int(t) for t in picked if t != NO_PICK}
                    if picked_targets - row_targets:
                        problems += 1
                        print(f"game {game_number}: picked {picked_targets} but row {row} targets {row_targets}")
                missing = set(range(num_legal)) - reached
                # Rows identical in everything shown are interchangeable; only
                # report a missing row if no reached row looks the same.
                for row in missing:
                    if not any((features[row] == features[other]).all() and
                               (objects[row][SLOTS] == objects[other][SLOTS]).all() for other in reached):
                        problems += 1
                        print(f"game {game_number}: engine row {row} cannot be reached")
                engine_sizes[min(num_legal, 100)] += 1
                step_sizes[min(len(steps.options()[0]), 100)] += 1
            game.step(game.agent_choose("scripted", game_number))

    print(f"{decisions} decisions checked, {problems} problems")
    big = lambda sizes: sum(n for size, n in sizes.items() if size > 20)
    print(f"largest list: engine {max(engine_sizes)}, first step {max(step_sizes)}")
    print(f"decisions with more than 20 options: engine {big(engine_sizes)}, first step {big(step_sizes)}")
    print("ALL OK" if problems == 0 else "PROBLEMS FOUND")


if __name__ == "__main__":
    main()
