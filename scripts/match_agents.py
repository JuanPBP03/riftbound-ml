"""How strong is one of alpharune's built-in agents compared with another?

    python match_agents.py ismcts:sims=30 scripted --games 100 --threads 12
    python match_agents.py ismcts:sims=30 random   --games 100 --threads 12

Plays agent A against agent B and prints A's win rate with a 95% confidence
interval. Games come in pairs with the same seed (same shuffles): in the first
A sits in seat P1, in the second A sits in seat P2. Each seat keeps its deck,
so A plays both decks equally often and going first is balanced too – a deck
or seat advantage can't make either agent look better than it is.

Decks: --deck1 is P1's deck, --deck2 is P2's (names, paths, or pools like
"all", as in config.py). With a pool, each pair draws its own decks.
"""
import argparse
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor

from rbml import riftbound_py

from rbml.config import Config
from rbml.env import deck_pool


def play_game(agent_p1, agent_p2, deck1, deck2, seed, max_decisions):
    """One game between two built-in agents. Returns the winner (0 = P1,
    1 = P2, -1 = draw) and the number of decisions."""
    game = riftbound_py.Env()
    game.reset(deck1, deck2, seed)
    agents = {0: agent_p1, 1: agent_p2}
    while not game.done() and game.num_decisions() < max_decisions:
        game.step(game.agent_choose(agents[game.current_player()], seed))
    winner = game.winner() if game.done() else -1
    return winner, game.num_decisions()


def wilson_interval(wins, games, z=1.96):
    """95% confidence interval for a win rate (Wilson score interval)."""
    if games == 0:
        return 0.0, 1.0
    rate = wins / games
    centre = (rate + z * z / (2 * games)) / (1 + z * z / games)
    spread = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / (1 + z * z / games)
    return centre - spread, centre + spread


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agent_a", help='e.g. "ismcts:sims=30"')
    parser.add_argument("agent_b", help='e.g. "scripted"')
    parser.add_argument("--games", type=int, default=100, help="rounded up to an even number")
    parser.add_argument("--deck1", default="fiora", help="P1's deck (or pool)")
    parser.add_argument("--deck2", default="yi_rebuild", help="P2's deck (or pool)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    cfg = Config()
    pool1 = deck_pool(args.deck1, cfg.alpharune_dir)
    pool2 = deck_pool(args.deck2, cfg.alpharune_dir)
    deck_chooser = random.Random(args.seed)

    # Each pair: same seed and decks; A in seat P1, then A in seat P2.
    games = []
    for pair in range((args.games + 1) // 2):
        seed = args.seed * 100_000 + pair + 1
        deck1, deck2 = deck_chooser.choice(pool1), deck_chooser.choice(pool2)
        games.append((args.agent_a, args.agent_b, deck1, deck2, seed, cfg.max_decisions, 0))   # A is P1
        games.append((args.agent_b, args.agent_a, deck1, deck2, seed, cfg.max_decisions, 1))   # A is P2

    def run(game):
        *game_args, a_seat = game
        winner, length = play_game(*game_args)
        return winner, a_seat, length

    start = time.time()
    if args.threads > 1:
        with ThreadPoolExecutor(args.threads) as pool:
            results = list(pool.map(run, games))
    else:
        results = [run(game) for game in games]
    elapsed = time.time() - start

    a_wins = sum(winner == a_seat for winner, a_seat, _ in results)
    draws = sum(winner == -1 for winner, _, _ in results)
    b_wins = len(results) - a_wins - draws
    low, high = wilson_interval(a_wins, len(results))
    a_wins_as_p1 = sum(winner == 0 for winner, a_seat, _ in results if a_seat == 0)
    a_wins_as_p2 = sum(winner == 1 for winner, a_seat, _ in results if a_seat == 1)

    print(f"{args.agent_a} vs {args.agent_b}: {len(results)} games in {elapsed:.0f} s")
    print(f"  {args.agent_a} wins {a_wins}, {args.agent_b} wins {b_wins}, draws {draws}")
    print(f"  win rate of {args.agent_a}: {a_wins / len(results):.2f}  (95% CI {low:.2f}–{high:.2f})")
    print(f"  as P1: {a_wins_as_p1}/{len(results) // 2},  as P2: {a_wins_as_p2}/{len(results) // 2}")
    print(f"  average game length: {sum(length for *_, length in results) / len(results):.0f} decisions")


if __name__ == "__main__":
    main()
