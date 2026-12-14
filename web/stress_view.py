"""The stress tests (scripts/stress_test.py) on the board in the browser.

    python web/stress_view.py                                  # baseline_s1, text_s1, control_120m
    python web/stress_view.py --models baseline_s1@6M control_120m --scenario removal first-mate
    then open  http://127.0.0.1:8080

Each saved situation is loaded on the board (board.html, the same page as
relay.py), seen from the model's seat. A panel on the right shows every
model's probability for each of its options as bars, the option it would take
(greedy) and its value estimate. Hover over an option to see the cards it uses
on the board (gold: the card acting, red: its target); in a target question,
each target card on the board also carries every model's probability. For a
card scenario there are two views: the moment the card can be played, and
after playing it, the engine's question of where its effect goes.

Step through the views with the panel's buttons, the arrow keys, or the list.
The page only shows: clicking an action does nothing here.

How it works: for each view, riftbound is started with the scenario's decks
and seed, both seats human, on its own port (--upstream-port and up), and this
script replays the saved moves into it (as web/sync_test.py does), checking
each against its own copy of the game in riftbound_py. riftbound takes about
0.1 s per move, so all views are replayed at the start, in parallel (about
half a minute); the models' numbers are computed once before that. Moving
between views is then instant.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import urllib.request

import websockets
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECT, "scripts"))

import relay                                                                   # noqa: E402
import stress_test as st                                                       # noqa: E402
from rbml.config import Config                                                 # noqa: E402
from rbml.env import deck_file                                                 # noqa: E402

SEATS = ["P1", "P2"]
STRESS_SCRIPT = os.path.join(HERE, "stress_view.js")


# ── The views and their numbers ─────────────────────────────────────────────

def table_rows(rows, chosen, objects, models):
    """→ [{"words", "probs": {label: p}, "chosen": [labels], "source", "target"}], likeliest first."""
    out = []
    for words, probabilities in sorted(rows, key=lambda r: -max(r[1].values(), default=0)):
        ids = objects.get(words, {"source": [], "target": []})
        out.append({"words": words, "probs": probabilities,
                    "chosen": [m.label for m in models if chosen.get(m.label) == words],
                    "source": ids["source"], "target": ids["target"]})
    return out


def build_views(scenarios, models, alpharune_dir):
    """One view per decision to show: the scenario's own decision and, for a
    card scenario with a target question, that question."""
    views = []
    for scenario in scenarios:
        game, target_game = st.replay_all(scenario, alpharune_dir)
        if game is None:
            print(f"{scenario['name']}: doesn't replay the same with this engine build; searching a new one",
                  flush=True)
            scenario = st.find(scenario["name"], alpharune_dir) if scenario["name"] in st.KINDS else None
            game, target_game = st.replay_all(scenario, alpharune_dir) if scenario else (None, None)
            if game is None:
                print("  none found, skipped", flush=True)
                continue
        seat = scenario["seat"]
        focus = " / ".join(scenario["focus"]) if scenario.get("focus") else ""
        rows, chosen, values, paths, objects = st.ask(models, game, seat)
        tables = [{"title": "What does it do?", "rows": table_rows(rows, chosen, objects, models)}]
        if scenario.get("inline_target"):
            rows, chosen, objects = st.ask_inline_target(models, game, seat, st.ids_of(*scenario["focus"]))
            tables.append({"title": f"If it plays {focus}: which target?",
                           "rows": table_rows(rows, chosen, objects, models), "on_board": True})
        base = {"name": scenario["name"], "title": scenario["title"], "decks": scenario["decks"],
                "seat": seat, "seed": scenario["seed"], "answer": scenario.get("answer", "")}
        views.append({**base, "moves": scenario["moves"], "subtitle": "the decision",
                      "tables": tables, "values": values, "paths": paths})
        if target_game is not None:
            rows, chosen, values, paths, objects = st.ask(models, target_game, seat)
            views.append({**base, "moves": scenario["moves"] + scenario["target_moves"],
                          "subtitle": f"after playing {focus}",
                          "tables": [{"title": f"After playing {focus}: where does its effect go?",
                                      "rows": table_rows(rows, chosen, objects, models), "on_board": True}],
                          "values": values, "paths": paths})
    return views


# ── riftbound, replayed to a view ───────────────────────────────────────────

def die_with_parent():
    """In the riftbound process: stop when this script stops, however it ends
    (else a closed terminal leaves riftbounds holding the ports). Linux only."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)     # PR_SET_PDEATHSIG
    except Exception:
        pass


class Game:
    """riftbound running one view's game, and the mirror at the same decision."""

    def __init__(self, view, binary, port, alpharune_dir):
        folder = os.path.join(alpharune_dir, "decks")
        self.decks = [deck_file(view["decks"][0], folder), deck_file(view["decks"][1], folder)]
        self.view, self.port = view, port
        self.upstream = f"http://127.0.0.1:{port}"
        self.process = subprocess.Popen(
            [binary, "--deck1", self.decks[0], "--deck2", self.decks[1], "--agent1", "human", "--agent2", "human",
             "--god-mode", "off", "--render-html", "off", "--seed", str(view["seed"]), "--port", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=die_with_parent,
            env={**os.environ, "RIFTBOUND_ROOT": alpharune_dir})
        self.mirror = relay.Mirror(self.decks[0], self.decks[1], view["seed"])

    async def replay(self):
        """Plays the view's moves into riftbound (and the mirror)."""
        for _ in range(100):                                    # wait for riftbound to start
            try:
                connection = await websockets.connect(self.upstream.replace("http", "ws") + "/ws", max_size=None)
                break
            except OSError:
                await asyncio.sleep(0.1)
        else:
            raise RuntimeError("riftbound did not start")
        moves = self.view["moves"]
        game = self.mirror.game
        async with connection:
            seat, done, answered = None, 0, set()
            while done < len(moves):
                frame = json.loads(await asyncio.wait_for(connection.recv(), timeout=20))
                if frame.get("game_over"):
                    raise RuntimeError(f"riftbound's game ended after {done} of {len(moves)} moves")
                if frame.get("type") != "decision":
                    continue
                if seat != frame["player"]:                     # riftbound shows the actions only to that seat
                    await connection.send(json.dumps({"type": "seat", "player": frame["player"]}))
                    seat = frame["player"]
                    continue
                if not frame.get("legal") or (frame["player"], frame["decision_id"]) in answered:
                    continue                                    # the same decision, sent again
                if relay.SEAT_NUMBER[frame["player"]] != game.current_player() \
                        or len(frame["legal"]) != game.num_legal():
                    raise RuntimeError(f"riftbound and the mirror differ after {done} moves")
                answered.add((frame["player"], frame["decision_id"]))
                await connection.send(json.dumps({"type": "choose", "player": frame["player"],
                                                  "index": moves[done], "decision_id": frame["decision_id"]}))
                game.step(moves[done])
                done += 1
            # Wait until riftbound is at the view's decision too.
            while True:
                frame = json.loads(await asyncio.wait_for(connection.recv(), timeout=20))
                if frame.get("type") == "decision" and seat != frame["player"]:
                    await connection.send(json.dumps({"type": "seat", "player": frame["player"]}))
                    seat = frame["player"]
                    continue
                if (frame.get("type") == "decision" and frame.get("legal")
                        and (frame["player"], frame["decision_id"]) not in answered):
                    break
        if [a["type"] for a in frame["legal"]] != list(game.legal_action_strings()):
            raise RuntimeError("riftbound and the mirror differ at the view's decision")

    def stop(self):
        self.process.kill()
        self.process.wait()


class Show:
    """The views, which one is on, and a riftbound game for each, all started
    and replayed at the start (in parallel), so moving between them is instant."""

    def __init__(self, views, models, args, alpharune_dir):
        self.views, self.models = views, models
        self.games = [Game(view, args.binary, args.upstream_port + i, alpharune_dir) for i, view in enumerate(views)]
        self.errors = [""] * len(views)
        self.ready = [asyncio.create_task(self._replay(i)) for i in range(len(views))]
        self.index, self.browsers, self.tasks = 0, set(), set()

    async def _replay(self, index):
        try:
            await self.games[index].replay()
        except Exception as error:                               # keep going: the page says what failed
            self.errors[index] = f"could not load this view: {type(error).__name__} {error}"
            print(f"view {index + 1} ({self.views[index]['name']}): {self.errors[index]}", flush=True)

    @property
    def game(self):
        return self.games[self.index]

    @property
    def error(self):
        return self.errors[self.index]

    async def show(self, index):
        index = max(0, min(index, len(self.views) - 1))
        await self.ready[index]
        self.index = index
        view = self.views[index]
        print(f"view {index + 1}/{len(self.views)}: {view['name']} ({view['subtitle']})", flush=True)

    def payload(self):
        view = self.views[self.index]
        return {"type": "stress", "index": self.index, "error": self.error,
                "models": [m.label for m in self.models],
                "list": [f"{v['name']} · {v['subtitle']}" for v in self.views],
                "view": {k: v for k, v in view.items() if k != "moves"},
                "seat": SEATS[view["seat"]]}

    async def tell_all(self, message):
        for browser in list(self.browsers):
            try:
                await browser.send(json.dumps(message))
            except websockets.ConnectionClosed:
                pass

    def stop(self):
        for game in self.games:
            game.stop()


# ── The browser side ────────────────────────────────────────────────────────

def make_browser_handler(show):
    async def handle_browser(browser):
        show.browsers.add(browser)
        try:
            await browser.send(json.dumps(show.payload()))
            game = show.game
            if show.error:
                await relay_requests_only(browser, show)
                return
            seat = SEATS[show.views[show.index]["seat"]]
            upstream_url = game.upstream.replace("http", "ws") + f"/ws?seat={seat}"
            async with websockets.connect(upstream_url, max_size=None) as server:

                async def server_to_browser():
                    async for message in server:
                        frame = json.loads(message)
                        if frame.get("type") == "decision" and frame.get("player") == seat and frame.get("legal"):
                            if relay.annotate_actions(frame, game.mirror):
                                message = json.dumps(frame)
                        await browser.send(message)

                async def browser_to_server():
                    async for message in browser:
                        request = json.loads(message)
                        if await handle_stress_request(request, show):
                            continue
                        if request.get("type") in ("seat", "request_state"):
                            await server.send(message)       # look only: no choices, no edits

                tasks = [asyncio.create_task(server_to_browser()), asyncio.create_task(browser_to_server())]
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            await relay_requests_only(browser, show)          # (riftbound stopped: only at the end)
        except (websockets.ConnectionClosed, OSError):
            pass
        finally:
            show.browsers.discard(browser)
    return handle_browser


async def relay_requests_only(browser, show):
    async for message in browser:
        await handle_stress_request(json.loads(message), show)


async def handle_stress_request(request, show):
    """The panel's buttons: go to another view. → True if it was one."""
    if request.get("type") != "stress_goto":
        return False
    index = request.get("index")
    if isinstance(index, int):
        # A task of its own: it may wait for that view's replay to finish.
        show.tasks.add(task := asyncio.create_task(go_to(show, index)))
        task.add_done_callback(show.tasks.discard)
    return True


async def go_to(show, index):
    await show.tell_all({"type": "stress_loading", "index": index})
    await show.show(index)
    await show.tell_all({"type": "stress_reload"})


def make_page_server(show, card_images):
    images_json = json.dumps(card_images).encode()
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def reply(content_type, body):
        return Response(200, "OK", Headers([("Content-Type", content_type), ("Content-Length", str(len(body))),
                                            ("Cache-Control", "no-store")]), body)

    def serve_page(connection, request):
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        path, _, query = request.path.partition("?")
        seat = SEATS[show.views[show.index]["seat"]]
        if path in ("", "/") and f"seat={seat}" not in query:
            return Response(302, "Found", Headers([("Location", f"/?seat={seat}"), ("Content-Length", "0")]))
        if path == "/":
            with open(relay.BOARD_PAGE) as page:
                html = page.read()
            html = html.replace("<title>Riftbound – you vs the agent</title>", "<title>Riftbound – stress tests</title>")
            html = html.replace("</body>", '<script src="/stress_view.js"></script>\n</body>')
            return reply("text/html; charset=utf-8", html.encode())
        if path == "/stress_view.js":
            with open(STRESS_SCRIPT, "rb") as script:
                return reply("text/javascript; charset=utf-8", script.read())
        if path == "/card_images.json":
            return reply("application/json", images_json)
        game = show.game
        try:                                                    # anything else: riftbound's own files
            with no_proxy.open(game.upstream + request.path, timeout=5) as answer:
                body = answer.read()
                content_type = answer.headers.get("Content-Type", "text/html")
            return reply(content_type, body)
        except Exception as error:
            return Response(502, "Bad Gateway", Headers([("Content-Type", "text/plain")]), str(error).encode())
    return serve_page


# ── Putting it together ─────────────────────────────────────────────────────

async def main(args):
    alpharune_dir = Config().alpharune_dir
    wanted = lambda name: not args.scenario or any(part in name for part in args.scenario)
    scenarios = [s for s in st.load_scenarios(args.file) if wanted(s["name"])]
    if not scenarios:
        sys.exit(f"no scenarios in {args.file}; run scripts/stress_test.py --find first")
    models = []
    for spec in args.models:
        label, path = st.resolve_model(spec, args.runs)
        while label in [m.label for m in models]:
            label += "'"
        print(f"loading {label:<20} {path}", flush=True)
        models.append(st.Model(label, path))
    print("working out every model's choices ...", flush=True)
    views = build_views(scenarios, models, alpharune_dir)
    if not views:
        sys.exit("no scenario could be loaded")
    card_images = relay.card_image_map(os.path.join(alpharune_dir, "cards", "raw", "gallery_raw.json"))

    print(f"starting riftbound for each of the {len(views)} views and replaying their games ...", flush=True)
    show = Show(views, models, args, alpharune_dir)
    try:
        await show.show(0)
        async with serve(make_browser_handler(show), "127.0.0.1", args.port,
                         process_request=make_page_server(show, card_images), max_size=None):
            print(f"{len(views)} views. open  http://127.0.0.1:{args.port}   (Ctrl+C to stop)", flush=True)
            await asyncio.Future()
    finally:
        show.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=st.DEFAULT_MODELS,
                        help=f"checkpoints, run folders or run names (default: {' '.join(st.DEFAULT_MODELS)})")
    parser.add_argument("--runs", default="runs", help="where the run folders are (default: runs)")
    parser.add_argument("--scenario", nargs="*", default=[], help="only scenarios whose name contains one of these")
    parser.add_argument("--file", default=st.DEFAULT_FILE, help="the scenarios (default: scenarios/stress_tests.json)")
    parser.add_argument("--binary", default=os.path.join(PROJECT, "build_py", "alpharune", "riftbound"),
                        help="alpharune's riftbound program (default: the one setup.sh builds)")
    parser.add_argument("--port", type=int, default=8080, help="where you open the page")
    parser.add_argument("--upstream-port", type=int, default=8081,
                        help="riftbound's own ports: this one and up, one per view")
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        pass
