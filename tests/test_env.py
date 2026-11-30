"""Sanity checks for the riftbound_py module.
 
Usage (from anywhere):
    PYTHONPATH=<build dir> python test_env.py <alpharune dir> [n_games]
 
Plays random-vs-random games and checks that games finish, that the
observation and action-feature shapes are right, and prints the win rate
and speed so they can be compared with the notebook's play_match().
"""
import os
import random
import sys
import time
 
import numpy as np
from rbml import riftbound_py
 
ALPHARUNE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/alpharune")
N_GAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 50
DECK1 = os.path.join(ALPHARUNE, "decks", "fiora.txt")
DECK2 = os.path.join(ALPHARUNE, "decks", "yi_rebuild.txt")
MAX_DECISIONS = 5000  # safety stop for a runaway game
 
OBS = riftbound_py.Env.observation_size()
ACT = riftbound_py.Env.action_feature_size()
print(f"observation size {OBS}, action feature size {ACT}")
 
env = riftbound_py.Env()
rng = random.Random(0)
 
# ── 1. One game, checking every decision ─────────────────────────────────
env.reset(DECK1, DECK2, seed=1)
max_legal = 0
while not env.done() and env.num_decisions() < MAX_DECISIONS:
    p = env.current_player()
    n = env.num_legal()
    assert p in (0, 1), p
    assert n >= 1, n
    obs = env.observation(p)
    feats = env.legal_action_features()
    assert obs.shape == (OBS,) and obs.dtype == np.float32
    assert feats.shape == (n, ACT) and feats.dtype == np.float32
    assert len(env.legal_action_strings()) == n
    max_legal = max(max_legal, n)
    env.step(rng.randrange(n))
print(f"game 1: winner {env.winner()}, scores {env.scores()}, "
      f"{env.num_decisions()} decisions, {env.turn_number()} turns, "
      f"most legal options at once {max_legal}, reason: {env.termination_reason()}")
 
# The two players must see the same position differently (hidden info and
# "self" vs "opp" framing).
env.reset(DECK1, DECK2, seed=2)
assert not np.array_equal(env.observation(0), env.observation(1))
 
# Same seed + same choices must replay the same game.
def play(seed, choice_seed):
    r = random.Random(choice_seed)
    env.reset(DECK1, DECK2, seed=seed)
    while not env.done() and env.num_decisions() < MAX_DECISIONS:
        env.step(r.randrange(env.num_legal()))
    return env.winner(), tuple(env.scores()), env.num_decisions()
 
assert play(7, 7) == play(7, 7), "same seed should replay identically"
print("determinism check passed")
 
# ── 2. Many games: win rate, length, speed ───────────────────────────────
wins, draws, decisions, truncated = [0, 0], 0, [], 0
start = time.time()
for g in range(N_GAMES):
    env.reset(DECK1, DECK2, seed=1000 + g)
    while not env.done() and env.num_decisions() < MAX_DECISIONS:
        env.step(rng.randrange(env.num_legal()))
    if not env.done():
        truncated += 1
    w = env.winner()
    if w in (0, 1):
        wins[w] += 1
    else:
        draws += 1
    decisions.append(env.num_decisions())
elapsed = time.time() - start
 
print(f"{N_GAMES} random games: P1 (fiora) won {wins[0]}, P2 (yi_rebuild) won {wins[1]}, "
      f"draws/no winner {draws}, truncated {truncated}")
print(f"decisions per game: mean {np.mean(decisions):.0f}, "
      f"min {min(decisions)}, max {max(decisions)}")
print(f"speed: {elapsed / N_GAMES * 1000:.1f} ms per game, "
      f"{sum(decisions) / elapsed:.0f} decisions per second")
 
# ── 3. Built-in agents, each against random ─────────────────────────────
# The agent switches seats every game, so seat/deck can't bias the result.
# Search agents are slow, so they get fewer games.
def match(spec, n_games):
    wins, start = 0, time.time()
    for g in range(n_games):
        env.reset(DECK1, DECK2, seed=5000 + g)
        agent_seat = g % 2
        while not env.done() and env.num_decisions() < MAX_DECISIONS:
            if env.current_player() == agent_seat:
                i = env.agent_choose(spec)
            else:
                i = rng.randrange(env.num_legal())
            env.step(i)
        wins += env.winner() == agent_seat
    per_game = (time.time() - start) / n_games
    print(f"  {spec:<30} won {wins}/{n_games} vs random  ({per_game:.2f} s/game)")
 
print("built-in agents vs random:")
for spec, n in [("random", 40), ("random-player", 40), ("scripted", 40),
                ("ismcts:sims=20", 10), ("ismcts:sims=20,world=perfect", 10),
                ("mcts:sims=20", 10)]:
    match(spec, n)
 
# Bad specs must raise a clear error, not crash.
env.reset(DECK1, DECK2, seed=1)
for bad in ["ismcts", "mcts:sims=x", "nope", "random:sims=3"]:
    try:
        env.agent_choose(bad)
        raise AssertionError(f"{bad!r} should have been rejected")
    except ValueError:
        pass
print("bad agent specs rejected correctly")
 