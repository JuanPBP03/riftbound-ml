"""Play against your trained agent in the browser.

    python web/relay.py --model runs/run_1795998710/model_198656.pt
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
import re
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
from rbml.checkpoint import load_model                                     # noqa: E402
from rbml.observation import build_observation                             # noqa: E402
from rbml.choices import choice_steps                                    # noqa: E402
from rbml.buffer import to_tensors                                         # noqa: E402
from rbml.env import deck_file, deck_pool, is_rune_payment                                            # noqa: E402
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

    def choose(self, mirror, seat, labels=None, names=None):
        self.decisions += 1
        return mirror.game.agent_choose(self.spec, mirror.game.seed() * 1000 + self.decisions)


class Agent:
    def __init__(self, checkpoint_path, greedy, explain=False):
        self.cfg, self.model = load_model(checkpoint_path)
        self.greedy = greedy
        self.explain = explain

    def choose(self, mirror, seat, labels=None, names=None):
        """labels: the options' words, names: object id → card name (both for --explain)."""
        if mirror.game.num_legal() == 1:                  # forced move: nothing to decide
            return 0
        if self.cfg.auto_pay and is_rune_payment(mirror.game):
            return 0                                      # trained to leave payments to the engine
        # The same steps as in training (choices.py): pick the action, then
        # its targets, until the picks name one of the engine's actions.
        steps = choice_steps(mirror.game, self.cfg.moves_in_steps)
        while True:
            observation = build_observation(mirror.game, seat, self.cfg.representation, steps)
            with torch.no_grad():
                distribution, _ = policy(self.model, to_tensors([observation], "cpu"))
            option = distribution.probs.argmax(-1) if self.greedy else distribution.sample()
            if self.explain and labels:
                self.print_options(steps, distribution.probs[0], int(option[0]), labels, names or {})
            engine_index = steps.pick(int(option[0]))
            if engine_index is not None:
                return engine_index


    @staticmethod
    def print_options(steps, probabilities, chosen, labels, names):
        """--explain: the agent's most likely options at this step, with their probabilities.
        An option that still leaves picks to make shows what its engine actions share."""
        stage = ["action", "first pick", "second pick"][min(steps.stage, 2)]
        print(f"  agent's options ({stage}, {len(steps.option_rows)}):", flush=True)
        for option in probabilities.argsort(descending=True)[:5].tolist():
            rows = steps.option_rows[option]
            pick = steps.option_picks[option]
            if len(rows) == 1:
                words = labels[rows[0]]
            elif pick is not None:                     # a target or card picked, more to come
                words = f"pick {names.get(int(pick), 'none') if pick >= 0 else 'none'}  ({len(rows)} ways to finish)"
            else:
                texts = [labels[row] for row in rows]
                shared = os.path.commonprefix(texts).rstrip(" →@:-#0123456789")
                # ... and the shared ending: a move's destination ("Move … -> Grove")
                ending = os.path.commonprefix([t[::-1] for t in texts])[::-1]
                ending = ending[ending.find(" -> "):] if " -> " in ending else ""
                words = f"{shared or 'choose'} …{ending}  ({len(rows)} ways to finish)"
            marker = "→" if option == chosen else " "
            print(f"   {marker} {probabilities[option]:6.1%}  {words}", flush=True)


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
            labels = readable_labels(frame, mirror, for_agent=True)
            names = object_names(frame)                    # the agent's view: includes its hand
            index = agent.choose(mirror, SEAT_NUMBER[agent_seat], labels, names)
            _, objects = mirror.game.legal_action_rows()
            used = dict(zip(OBJECT_ROLES, (int(object_id) for object_id in objects[index])))
            mirror.apply(frame, index)
            label = labels[index]
            print(f"agent: {label}", flush=True)
            public = public_label(label, frame["legal"][index]["type"], used, names, mirror,
                                  SEAT_NUMBER[other_seat(agent_seat)])
            for browser in list(browsers):                 # for the page's move list
                try:
                    await browser.send(json.dumps({"type": "agent_choice", "label": public}))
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
                        if annotate_actions(frame, mirror):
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


def object_names(frame):
    """Object id → card name, for every card the frame shows."""
    names = {}
    for zone in frame.get("zones", {}).values():
        for part in ("hand", "base", "trash", "banishment"):
            for card in zone.get(part, []):
                names[card["id"]] = card["name"]
    for battlefield in frame.get("battlefields", []):
        for card in battlefield["units"]:
            names[card["id"]] = card["name"]
    return names


def public_label(label, action_type, used, names, mirror, viewer):
    """The agent's move as you may know it. riftbound words it for the agent,
    naming cards in its hand ("Hide Zhonya's Hourglass #12 @ ..."); a card you
    still can't see after the move (hidden face down, set aside in a
    mulligan, ...) becomes "a hidden card". A card being played is revealed by
    playing it, even while its costs are still being paid.
    used: role → object id of the move (legal_action_rows), checked after it."""
    if not hasattr(mirror.game, "identity_visible"):     # (older builds of riftbound_py)
        return label
    played = used.get("source", -1) if re.search(r": Play", action_type) else -1
    hidden = [object_id for object_id in set(used.values())
              if object_id >= 0 and object_id != played and not mirror.game.identity_visible(object_id, viewer)]
    if not hidden:
        return label
    if "MulliganDecision" in action_type:
        count = re.search(r"\[(\d+) cards?\]", action_type)
        return f"Mulligan: set aside {count.group(1) if count else 'some'} card(s)"
    for object_id in hidden:
        name = names.get(object_id)
        if name:                                       # the name, with its "#123" and "[S]" if shown
            label = re.sub(re.escape(name) + r"(?: #\d+)?(?:\[\w\])?(?:\(\d+M\))?", "a hidden card", label)
    return label


def in_step(frame, mirror):
    """Whether the mirror is at this frame's decision (then it can describe it)."""
    game = mirror.game
    return (not game.done() and game.current_player() == SEAT_NUMBER[frame["player"]]
            and game.num_legal() == len(frame["legal"]))


def readable_labels(frame, mirror, for_agent=False):
    """The options' labels, with the bare numbers riftbound shows for some
    answers ("Choose: =16": a spell on the chain, by its id) replaced by the
    engine's description ("the spell your Rampage on the chain (chain position 0)").
    for_agent: "your" there means the agent's, so it is reworded for you."""
    labels = [action["label"] for action in frame["legal"]]
    if not in_step(frame, mirror):
        return labels
    for index, words in enumerate(mirror.game.legal_action_labels()):
        if labels[index].startswith("Choose: =") and words.startswith(("the spell ", "the ability of ")):
            if for_agent:
                words = re.sub(r"\byour\b", "its", words).replace("the opponent's", "your")
            labels[index] = "Target: " + words
    return labels


def annotate_actions(frame, mirror):
    """For the page: readable labels, the cards each of your actions uses
    (from the mirror), so it can highlight them: {"source": id, "target1": id, ...},
    and the chain with each item's targets."""
    if not in_step(frame, mirror):
        return False
    _, objects = mirror.game.legal_action_rows()
    for action, label, row, words in zip(frame["legal"], readable_labels(frame, mirror), objects,
                                         mirror.game.legal_action_labels()):
        action["label"] = label
        action["objects"] = {role: int(object_id) for role, object_id in zip(OBJECT_ROLES, row) if object_id >= 0}
        # riftbound's frame has no Champion Zone, so the page can't otherwise tell
        # which card there these actions use (it draws the champion from the text view).
        if " in the Champion Zone" in words:
            action["from_champion_zone"] = True
    # The chain with what each item targets (riftbound's frame has only names, in its text view).
    if hasattr(mirror.game, "chain_items"):                 # (older builds of riftbound_py lack it)
        frame["chain"] = [{**item, "controller": "P1" if item["controller"] == 0 else "P2"}
                          for item in mirror.game.chain_items()]
    if hasattr(mirror.game, "hidden_cards"):               # face-down cards, named only if yours
        frame["hidden"] = [{**card, "controller": "P1" if card["controller"] == 0 else "P2"}
                           for card in mirror.game.hidden_cards(SEAT_NUMBER[frame["player"]])]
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
    elif args.model:
        agent = Agent(args.model, args.greedy, args.explain)
    else:
        sys.exit("give --model for a trained agent, or --agent for a built-in one")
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
    parser.add_argument("--model", default="", help="a checkpoint: runs/<run>/model_<n>.pt or resume.pt "
                                                    "(the run's config.json, next to it, says which network)")
    parser.add_argument("--agent", default="", help="instead of a model: a built-in agent "
                                                    "(random, scripted, mcts:sims=N, ismcts:sims=N)")
    parser.add_argument("--agent-deck", default="", help="deck name or file (default: from the run's config)")
    parser.add_argument("--human-deck", default="", help="deck name or file (default: from the run's config)")
    parser.add_argument("--agent-seat", default="P2", choices=["P1", "P2"])
    parser.add_argument("--seed", type=int, default=0, help="0 = random")
    parser.add_argument("--explain", action="store_true",
                        help="print the agent's most likely options and their probabilities at each choice "
                             "(this shows its hand: for looking into its play, not for a fair game)")
    parser.add_argument("--greedy", action="store_true", help="always the most likely action (default: sample)")
    parser.add_argument("--port", type=int, default=8080, help="where you open the page")
    parser.add_argument("--upstream-port", type=int, default=8081, help="riftbound's own port")
    asyncio.run(main(parser.parse_args()))