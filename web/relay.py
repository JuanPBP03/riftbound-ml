"""Play against your trained agent in the browser.

    python web/relay.py --run runs/run_1795998710 --model model_198656.pt
    python web/relay.py --agent scripted          (a built-in agent instead of a model)
    then open  http://127.0.0.1:8080  (you are sent on to /?seat=P1, your seat)

The page is board.html: the board drawn with card images. Click a highlighted
card to see only its actions; hover over an action to see the cards it uses
(gold: the card acting, red: its targets). alpharune's own text page is still
at /classic.

How it works:

    browser  ⇄  this relay (port 8080)  ⇄  riftbound, both seats "human" (port 8081)
                      │
                      └─ mirror: a copy of the same game in riftbound_py
                         → observation → your model → the agent's choice

  * riftbound runs the real game and the web page, exactly as when you play
    it directly. The relay passes the page and your clicks through unchanged.
  * The relay also connects to riftbound as a second client and takes the
    agent's seat. When the agent has to decide, the relay builds the
    observation from the mirror, asks the model, and sends the choice.
  * The mirror is started with the same decks and seed, and every action –
    yours and the agent's – is applied to it too, so it stays identical to
    the real game (sync_test.py checks this). At every decision the relay
    compares the legal actions of both and warns loudly if they ever differ.

One game per run: when the game ends, riftbound stops; run the relay again.
"""
import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import urllib.request

import torch
import websockets
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from rbml import riftbound_py                                                   # noqa: E402
from rbml.config import Config                                             # noqa: E402
from rbml.model import make_model                                          # noqa: E402
from rbml.observation import build_observation                             # noqa: E402
from rbml.choices import ChoiceSteps                                    # noqa: E402
from rbml.buffer import to_tensors                                         # noqa: E402
from rbml.env import deck_file, deck_pool                                            # noqa: E402
from rbml.ppo import policy                                                # noqa: E402

SEAT_NUMBER = {"P1": 0, "P2": 1}


# ── The mirror: our own copy of the game ─────────────────────────────────────

class Mirror:
    """A copy of the game in riftbound_py, kept in step with the real one."""

    def __init__(self, deck1, deck2, seed):
        self.game = riftbound_py.Env()
        self.game.reset(deck1, deck2, seed)
        self.answered = set()          # (player, decision_id) already applied

    def check(self, frame):
        """Warn if the real game's decision differs from the mirror's."""
        real_player = SEAT_NUMBER[frame["player"]]
        real_actions = [action["type"] for action in frame["legal"]]
        if (self.game.current_player() != real_player
                or list(self.game.legal_action_strings()) != real_actions):
            print("!!! OUT OF SYNC: the mirror no longer matches the real game. "
                  "The agent's choices from here on are not reliable.", flush=True)

    def apply(self, frame, index):
        """Apply one answered decision, once."""
        key = (frame["player"], frame["decision_id"])
        if key in self.answered:
            return False
        self.check(frame)
        self.game.step(index)
        self.answered.add(key)
        return True


# ── The agent: the model choosing from the mirror ────────────────────────────

class BuiltinAgent:
    """One of alpharune's agents (random, scripted, mcts:sims=N, ...) in the agent's seat."""

    def __init__(self, spec):
        self.spec = spec
        self.cfg = Config()
        self.decisions = 0

    def choose(self, mirror, seat):
        self.decisions += 1
        return mirror.game.agent_choose(self.spec, mirror.game.seed() * 1000 + self.decisions)


class Agent:
    def __init__(self, run_folder, model_file, greedy):
        with open(os.path.join(run_folder, "config.json")) as config_file:
            saved = json.load(config_file)
        known = Config.__dataclass_fields__
        self.cfg = Config(**{name: value for name, value in saved.items() if name in known})
        self.model = make_model(self.cfg)
        self.model.load_state_dict(torch.load(os.path.join(run_folder, model_file), map_location="cpu"))
        self.model.eval()
        self.greedy = greedy

    def choose(self, mirror, seat):
        if mirror.game.num_legal() == 1:                  # forced move: nothing to decide
            return 0
        # The same steps as in training (choices.py): pick the action, then
        # its targets, until the picks name one of the engine's actions.
        steps = ChoiceSteps(*mirror.game.legal_action_rows())
        while True:
            observation = build_observation(mirror.game, seat, self.cfg.representation, steps)
            with torch.no_grad():
                distribution, _ = policy(self.model, to_tensors([observation], "cpu"))
            option = distribution.probs.argmax(-1) if self.greedy else distribution.sample()
            engine_index = steps.pick(int(option[0]))
            if engine_index is not None:
                return engine_index


async def play_agent_seat(upstream_url, agent, mirror, agent_seat, browsers):
    """A second client to riftbound that takes the agent's seat and answers for it."""
    async with websockets.connect(upstream_url, max_size=None) as server:
        await server.send(json.dumps({"type": "seat", "player": agent_seat}))
        async for message in server:
            frame = json.loads(message)
            if frame.get("game_over"):
                print(f"game over – winner: {frame.get('winner')} "
                      f"(you are {other_seat(agent_seat)}, the agent is {agent_seat})", flush=True)
                return
            if frame.get("type") == "err":
                print(f"riftbound refused the agent's message: {frame.get('msg')}", flush=True)
            if frame.get("type") == "seat":
                print(f"agent seat {agent_seat}: {'taken' if frame.get('ok') else 'REFUSED'}", flush=True)
            if frame.get("type") == "seat" and not frame.get("ok"):
                print(f"could not take seat {agent_seat}: {frame.get('msg')}", flush=True)
                return
            if frame.get("type") != "decision" or frame["player"] != agent_seat:
                continue
            if not frame["legal"]:
                continue                                  # sent before our seat was taken: no actions shown
            if (frame["player"], frame["decision_id"]) in mirror.answered:
                continue                                  # the same decision sent again
            mirror.check(frame)
            index = agent.choose(mirror, SEAT_NUMBER[agent_seat])
            mirror.apply(frame, index)
            label = frame["legal"][index]["label"]
            print(f"agent: {label}", flush=True)
            for browser in list(browsers):                 # for the page's move list
                try:
                    await browser.send(json.dumps({"type": "agent_choice", "label": label}))
                except websockets.ConnectionClosed:
                    pass
            await server.send(json.dumps({"type": "choose", "player": agent_seat,
                                          "index": index, "decision_id": frame["decision_id"]}))


# ── The browser side: pass everything through, record your choices ──────────

def make_browser_handler(upstream, mirror, human_seat, browsers):
    async def handle_browser(browser):
        browsers.add(browser)
        upstream_url = upstream.replace("http", "ws") + browser.request.path   # keeps ?seat=P1
        pending = {}                                       # (player, decision_id) → frame
        async with websockets.connect(upstream_url, max_size=None) as server:

            async def server_to_browser():
                async for message in server:
                    frame = json.loads(message)
                    if frame.get("type") == "seat":
                        print(f"browser seat: {frame.get('player')} "
                              f"{'taken' if frame.get('ok') else 'REFUSED: ' + str(frame.get('msg'))}", flush=True)
                    if (frame.get("type") == "decision" and frame.get("player") == human_seat
                            and frame.get("legal")):
                        pending[(frame["player"], frame["decision_id"])] = frame
                        if add_action_objects(frame, mirror, human_seat):
                            message = json.dumps(frame)
                    await browser.send(message)

            async def browser_to_server():
                async for message in browser:
                    request = json.loads(message)
                    if request.get("type") == "seat":
                        print(f"browser asks for seat {request.get('player')}", flush=True)
                    if request.get("type") == "choose":
                        frame = pending.get((request.get("player"), request.get("decision_id")))
                        index = request.get("index")
                        if frame is not None and isinstance(index, int) and 0 <= index < len(frame["legal"]):
                            mirror.apply(frame, index)     # your move, applied to the mirror too
                    elif request.get("type", "").startswith("edit_"):
                        print("god-mode edits are ignored: they would break the mirror", flush=True)
                        continue
                    await server.send(message)

            tasks = [asyncio.create_task(server_to_browser()), asyncio.create_task(browser_to_server())]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                task.cancel()
        browsers.discard(browser)
    return handle_browser


OBJECT_ROLES = list(riftbound_py.Env.action_object_columns())


def add_action_objects(frame, mirror, seat):
    """Name the cards each of your actions uses (from the mirror), so the page
    can highlight them: {"source": id, "target1": id, ...} per action."""
    game = mirror.game
    if game.done() or game.current_player() != SEAT_NUMBER[seat] or game.num_legal() != len(frame["legal"]):
        return False
    _, objects = game.legal_action_rows()
    for action, row in zip(frame["legal"], objects):
        action["objects"] = {role: int(object_id) for role, object_id in zip(OBJECT_ROLES, row) if object_id >= 0}
    return True


def card_image_map(gallery_path):
    """Card name → image URL, keyed by the names the engine shows.

    alpharune's own map uses only a card's name ("Rengar"), but several
    different cards share a name and differ by subtitle ("Rengar, Trophy
    Hunter" vs "Rengar, Pouncing"), so hovering could show the wrong card.
    Here each card is keyed by name + subtitle, in both forms the engine
    uses ("Name, Subtitle" and "Name - Subtitle"). Of several printings of
    the same card, the regular one (no alternate art or showcase) is used."""
    with open(gallery_path) as gallery_file:
        gallery = json.load(gallery_file)

    def is_regular_printing(card):
        number = card.get("publicCode", "").split("/")[0]
        rarity = card.get("rarity", {}).get("value", {}).get("id", "")
        return number[-1:].isdigit() and rarity != "showcase"

    images = {}
    for card in sorted(gallery, key=lambda card: not is_regular_printing(card)):
        url = card.get("cardImage", {}).get("url")
        if not url:
            continue
        subtitle = card.get("subtitle")
        names = ([f"{card['name']}, {subtitle}", f"{card['name']} - {subtitle}"] if subtitle
                 else [card["name"]])
        for name in names:
            images.setdefault(name, url)               # first (most regular) printing wins
    return images


def replace_card_images(page, images):
    """Swap the CARD_IMAGES table inside riftbound's page for our own."""
    marker = "const CARD_IMAGES = "
    start = page.find(marker)
    if start < 0:
        return page
    start += len(marker)
    _, length = json.JSONDecoder().raw_decode(page[start:])
    table = json.dumps(images).replace("<", "\\u003c")  # never end the <script> early
    return page[:start] + table + page[start + length:]


BOARD_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "board.html")


def make_page_forwarder(upstream, human_seat, card_images):
    """Plain web requests: board.html at /, the image table, and alpharune's own
    page (fetched from riftbound) at /classic."""
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    images_json = json.dumps(card_images).encode()

    def reply(content_type, body):
        return Response(200, "OK", Headers([("Content-Type", content_type),
                                            ("Content-Length", str(len(body))),
                                            ("Cache-Control", "no-store")]), body)

    def forward_page(connection, request):
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None                                    # a websocket: handled above
        path, _, query = request.path.partition("?")
        if path in ("", "/", "/classic") and "seat=" not in query:
            # The pages only take a seat if their address says which (?seat=P1);
            # without it, they just watch.
            return Response(302, "Found", Headers([("Location", f"{path or '/'}?seat={human_seat}"),
                                                   ("Content-Length", "0")]))
        if path == "/":
            with open(BOARD_PAGE, "rb") as page:
                return reply("text/html; charset=utf-8", page.read())
        if path == "/card_images.json":
            return reply("application/json", images_json)
        upstream_path = "/?" + query if path == "/classic" else request.path
        try:
            with no_proxy.open(upstream + upstream_path, timeout=5) as reply_from_riftbound:
                body = reply_from_riftbound.read()
                content_type = reply_from_riftbound.headers.get("Content-Type", "text/html")
            if "html" in content_type:
                body = replace_card_images(body.decode(), card_images).encode()
            return Response(200, "OK", Headers([("Content-Type", content_type),
                                                ("Content-Length", str(len(body)))]), body)
        except Exception as error:
            return Response(502, "Bad Gateway", Headers([("Content-Type", "text/plain")]),
                            f"riftbound is not reachable: {error}".encode())
    return forward_page


# ── Putting it together ─────────────────────────────────────────────────────

def other_seat(seat):
    return "P1" if seat == "P2" else "P2"


async def main(args):
    seed = args.seed or random.randrange(1, 2**31)
    human_seat, agent_seat = other_seat(args.agent_seat), args.agent_seat
    if args.agent:
        agent = BuiltinAgent(args.agent)
    elif args.run and args.model:
        agent = Agent(args.run, args.model, args.greedy)
    else:
        sys.exit("give --run and --model for a trained agent, or --agent for a built-in one")
    # Decks: by default the agent gets the first deck of its training pool and
    # you get the first deck of its opponents' pool. Names or paths both work.
    decks_folder = os.path.join(agent.cfg.alpharune_dir, "decks")
    agent_deck = (deck_file(args.agent_deck, decks_folder) if args.agent_deck
                  else deck_pool(agent.cfg.learner_decks, agent.cfg.alpharune_dir)[0])
    human_deck = (deck_file(args.human_deck, decks_folder) if args.human_deck
                  else deck_pool(agent.cfg.opponent_decks, agent.cfg.alpharune_dir)[0])
    deck1, deck2 = (agent_deck, human_deck) if agent_seat == "P1" else (human_deck, agent_deck)

    server = subprocess.Popen(
        [args.binary, "--deck1", deck1, "--deck2", deck2,
         "--agent1", "human", "--agent2", "human", "--god-mode", "off",
         "--seed", str(seed), "--port", str(args.upstream_port)],
        stdout=subprocess.DEVNULL,
        # riftbound finds the card images (for hovering over card names) in
        # <alpharune>/cards/raw/gallery_raw.json via RIFTBOUND_ROOT.
        env={**os.environ, "RIFTBOUND_ROOT": agent.cfg.alpharune_dir})
    upstream = f"http://127.0.0.1:{args.upstream_port}"
    mirror = Mirror(deck1, deck2, seed)
    card_images = card_image_map(os.path.join(agent.cfg.alpharune_dir, "cards", "raw", "gallery_raw.json"))
    print(f"seed {seed}; agent plays {agent_seat} with {os.path.basename(agent_deck)} "
          f"({args.agent or agent.cfg.representation + ' model'}), you play {human_seat} with {os.path.basename(human_deck)}")

    try:
        await asyncio.sleep(1.0)                           # let riftbound start
        browsers = set()                                   # open pages, told the agent's moves
        async with serve(make_browser_handler(upstream, mirror, human_seat, browsers), "127.0.0.1", args.port,
                         process_request=make_page_forwarder(upstream, human_seat, card_images), max_size=None):
            print(f"open  http://127.0.0.1:{args.port}/?seat={human_seat}", flush=True)
            await play_agent_seat(upstream.replace("http", "ws") + "/ws", agent, mirror, agent_seat, browsers)
            await asyncio.sleep(3)                         # let the page show the final frame
    finally:
        server.kill()
        server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--binary", default=os.path.join(project_folder, "build_py", "alpharune", "riftbound"),
                        help="alpharune's riftbound program (default: the one setup.sh builds)")
    parser.add_argument("--run", default="", help="a run folder (its config.json says which model)")
    parser.add_argument("--model", default="", help="checkpoint file inside the run folder")
    parser.add_argument("--agent", default="", help="instead of a model: a built-in agent "
                                                    "(random, scripted, mcts:sims=N, ismcts:sims=N)")
    parser.add_argument("--agent-deck", default="", help="deck name or file (default: from the run's config)")
    parser.add_argument("--human-deck", default="", help="deck name or file (default: from the run's config)")
    parser.add_argument("--agent-seat", default="P2", choices=["P1", "P2"])
    parser.add_argument("--seed", type=int, default=0, help="0 = random")
    parser.add_argument("--greedy", action="store_true", help="always the most likely action (default: sample)")
    parser.add_argument("--port", type=int, default=8080, help="where you open the page")
    parser.add_argument("--upstream-port", type=int, default=8081, help="riftbound's own port")
    asyncio.run(main(parser.parse_args()))