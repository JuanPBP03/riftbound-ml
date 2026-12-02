"""Worker processes must play exactly the same games as playing in-process.

    python tests/test_games.py --steps 400
    python tests/test_games.py --snapshot          # against a snapshot of an untrained network
    python tests/test_games.py --self_play         # half the games: the learner plays both seats

Runs the same games both ways with the same seeds and the same (random but
seeded) choices, and compares every observation, reward, end of game and deciding seat.
"""
import argparse
import dataclasses
import random
import tempfile
import time

import numpy as np

from rbml.config import Config
from rbml.games import InProcessGames, WorkerGames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--representation", default="tokens")
    parser.add_argument("--snapshot", action="store_true", help="opponent: a snapshot of an untrained network")
    parser.add_argument("--self_play", action="store_true", help="opponent mix: scripted + self (both seats)")
    args = parser.parse_args()
    cfg = dataclasses.replace(Config(), representation=args.representation, num_envs=6,
                              opponent="scripted", learner_decks="all", opponent_decks="all")

    local = InProcessGames(cfg)
    workers = WorkerGames(dataclasses.replace(cfg, num_workers=3))
    if args.snapshot:
        import torch
        from rbml.curriculum import SnapshotPool
        from rbml.model import make_model
        torch.manual_seed(0)
        pool = SnapshotPool(tempfile.mkdtemp(), size=1)
        pool.save(make_model(cfg), 0)
        local.set_opponents("snapshot", pool.paths())
        workers.set_opponents("snapshot", pool.paths())
    if args.self_play:
        local.set_opponents("self+scripted")
        workers.set_opponents("self+scripted")
    try:
        chooser = random.Random(0)
        observation_a, observation_b = local.reset(), workers.reset()
        mismatches, games_finished = 0, 0
        times = {"in-process": 0.0, "workers": 0.0}
        for step in range(args.steps):
            for part in observation_a:
                if not np.array_equal(observation_a[part], observation_b[part]):
                    mismatches += 1
                    print(f"step {step}: observations differ in '{part}'")
            actions = [chooser.randrange(int(mask.sum())) for mask in observation_a["mask"]]
            start = time.perf_counter()
            observation_a, rewards_a, dones_a, continues_a, finished_a = local.step(actions)
            times["in-process"] += time.perf_counter() - start
            start = time.perf_counter()
            observation_b, rewards_b, dones_b, continues_b, finished_b = workers.step(actions)
            times["workers"] += time.perf_counter() - start
            seats_a, seats_b = local.seats(), workers.seats()
            if not (np.array_equal(rewards_a, rewards_b) and np.array_equal(dones_a, dones_b)
                    and np.array_equal(continues_a, continues_b) and len(finished_a) == len(finished_b)
                    and all(np.array_equal(a, b) for a, b in zip(seats_a, seats_b))):
                mismatches += 1
                print(f"step {step}: rewards / ends of games / seats differ")
            games_finished += len(finished_a)
        print(f"{args.steps} steps × 6 games, {games_finished} games finished, {mismatches} mismatches")
        print(f"time: in-process {times['in-process']:.1f} s, 3 workers {times['workers']:.1f} s")
        print("ALL OK" if mismatches == 0 else "MISMATCHES FOUND")
    finally:
        local.close()
        workers.close()


if __name__ == "__main__":
    main()
