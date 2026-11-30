"""Does alpharune's web program play the same game as our Python module?

Starts `riftbound` with both seats human (hot-seat), connects to its websocket,
and plays random moves for both players. Every move is also applied to a copy
of the game in riftbound_py, started with the same decks and seed. At each
decision it checks that both agree on whose turn it is and on the legal actions.

    python web/sync_test.py --games 5
"""
import argparse
import asyncio
import json
import os
import random
import subprocess
import time

import websockets

from rbml import riftbound_py


async def play_one_game(binary, deck1, deck2, seed, port):
    server = subprocess.Popen(
        [binary, "--deck1", deck1, "--deck2", deck2, "--agent1", "human", "--agent2", "human",
         "--seed", str(seed), "--port", str(port), "--replay-dir", "/tmp/rb_replays"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mirror = riftbound_py.Env()
    mirror.reset(deck1, deck2, seed)
    chooser = random.Random(seed)
    checked = 0
    try:
        for _ in range(100):                               # wait for the server to start
            try:
                connection = await websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=None)
                break
            except OSError:
                time.sleep(0.1)
        else:
            return "server did not start", checked

        async with connection:
            answered, seat = set(), None
            while True:
                frame = json.loads(await asyncio.wait_for(connection.recv(), timeout=30))
                if frame.get("game_over"):
                    server_winner = {"P1": 0, "P2": 1}.get(frame.get("winner"), -1)
                    if not mirror.done():
                        return f"server ended, mirror did not (after {checked})", checked
                    if mirror.winner() != server_winner:
                        return f"different winners: server {server_winner}, mirror {mirror.winner()}", checked
                    return "ok", checked
                if frame["type"] != "decision":
                    continue
                # The same decision can be sent more than once (e.g. after a seat
                # change); answer each one only once.
                decision_key = (frame["player"], frame["decision_id"])
                if decision_key in answered:
                    continue
                answered.add(decision_key)

                # Compare: whose decision, how many legal actions, and their types.
                server_player = {"P1": 0, "P2": 1}[frame["player"]]
                server_types = [action["type"] for action in frame["legal"]]
                mirror_types = list(mirror.legal_action_strings())
                if mirror.current_player() != server_player:
                    return f"decision {checked}: player {server_player} vs mirror {mirror.current_player()}", checked
                if server_types != mirror_types:
                    return (f"decision {checked}: legal actions differ\n  server {server_types[:8]}\n"
                            f"  mirror {mirror_types[:8]}"), checked

                index = chooser.randrange(len(frame["legal"]))
                # The server is seat-bound: a client answers only for the seat it
                # has taken, so switch to the deciding player's seat first.
                if seat != frame["player"]:
                    await connection.send(json.dumps({"type": "seat", "player": frame["player"]}))
                    seat = frame["player"]
                await connection.send(json.dumps({"type": "choose", "player": frame["player"],
                                                  "index": index, "decision_id": frame["decision_id"]}))
                mirror.step(index)
                checked += 1
    finally:
        server.kill()
        server.wait()


def main():
    parser = argparse.ArgumentParser()
    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--binary", default=os.path.join(project_folder, "build_py", "alpharune", "riftbound"))
    parser.add_argument("--decks", default=os.path.join(project_folder, "external", "alpharune", "decks"))
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    deck_names = ["fiora", "yi_rebuild", "ahri", "zed", "azir", "jayce"]
    for game in range(args.games):
        deck1 = os.path.join(args.decks, deck_names[game % len(deck_names)] + ".txt")
        deck2 = os.path.join(args.decks, deck_names[(game + 1) % len(deck_names)] + ".txt")
        seed = 1000 + game
        result, checked = asyncio.run(play_one_game(args.binary, deck1, deck2, seed, args.port))
        print(f"game {game} (seed {seed}): {result}  [{checked} decisions checked]")


if __name__ == "__main__":
    main()