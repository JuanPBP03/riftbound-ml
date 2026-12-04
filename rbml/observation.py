"""Builds what the agent sees at one decision.

    build_observation(game, player, representation, steps) → dict of numpy arrays

`steps` is the current decision split into steps (choices.ChoiceSteps): the
agent is shown the current step's options, not the engine's full list.

Two representations (config.representation):
    "flat"   – alpharune's 10,944-number vector, unchanged.
    "tokens" – the same information as tables of rows (see observation_layout.py),
               plus pointers from actions to the units they involve.

Token mode only REARRANGES what alpharune already gives this player (its masked
vector, and board_units(), which uses the same visibility rules), so nothing
hidden from the player can leak in.
"""
import numpy as np

from rbml import observation_layout as layout   # positions, column names, limits


# ─── Entry point ─────────────────────────────────────────────────────────────

def build_observation(game, player, representation, steps):
    if representation == "flat":
        return build_flat(game, player, steps)
    if representation == "tokens":
        return build_tokens(game, player, steps)
    raise ValueError(f"unknown representation {representation!r}; use 'flat' or 'tokens'")


# ─── Flat mode ───────────────────────────────────────────────────────────────

def build_flat(game, player, steps):
    actions, mask = legal_actions(steps)
    return {"state": game.observation(player), "actions": actions, "mask": mask}


# ─── Token mode ──────────────────────────────────────────────────────────────

def build_tokens(game, player, steps):
    """Every part of a token-mode observation. Each token table comes with a
    matching '<name>_mask' saying which rows are real."""
    flat = game.observation(player)
    units, unit_object_ids = game.board_units(player)
    units, unit_object_ids = units_to_keep(units, unit_object_ids, steps)
    actions, mask = legal_actions(steps)

    tables = {
        "battlefields": battlefield_rows(flat),
        "champions": champion_rows(flat),
        "hand": hand_rows(flat),
        "chain": chain_rows(flat),
        "units": unit_rows(units, unit_object_ids, steps.moving_units),
        "zone_cards": zone_card_rows(flat),
        "delayed": delayed_rows(game, player),
    }
    observation = {"global": global_numbers(flat), "legends": legend_ids(flat),
                   "actions": actions, "mask": mask,
                   "action_target": action_pointers(steps, unit_object_ids)}
    for name, rows in tables.items():
        max_rows, columns = layout.TOKEN_TYPES[name]
        observation[name], observation[f"{name}_mask"] = pad(rows, max_rows, len(columns), name)
    return observation


# ─── Token mode: one function per part ───────────────────────────────────────

def delayed_rows(game, player):
    """Delayed abilities still waiting (the wrapper's rows), at most 8: the
    observation itself only counts them."""
    rows = np.asarray(game.delayed_abilities(player), dtype=np.float32)
    return rows[:layout.TOKEN_TYPES["delayed"][0]].tolist()



def global_numbers(flat):
    """Game-level numbers: scores, runes, turn, phase, zone sizes, ... (not card ids)."""
    positions = [*layout.GLOBALS,
                 *(layout.MY_BLOCK + offset for offset in layout.PLAYER_NUMBERS),
                 *(layout.OPPONENT_BLOCK + offset for offset in layout.PLAYER_NUMBERS),
                 *layout.COST_MODIFIERS, *layout.PLAY_LOCKOUT, *layout.EXTRA_GLOBALS]
    return flat[positions].astype(np.float32)


def legend_ids(flat):
    """My legend's and the opponent's legend's card ids (embedded into the global token)."""
    return np.array([flat[layout.MY_BLOCK + layout.LEGEND_ID], flat[layout.OPPONENT_BLOCK + layout.LEGEND_ID]], dtype=np.float32)


def battlefield_rows(flat):
    """One row per battlefield in play: its 9-number header + scored this turn + who brought it."""
    rows = []
    recorded = min(int(flat[layout.BATTLEFIELD_COUNT]), layout.TOKEN_TYPES["battlefields"][0])
    for b in range(recorded):                    # the flat vector has room for 4
        start = layout.BATTLEFIELD_BLOCK + b * layout.BATTLEFIELD_BLOCK_SIZE
        header = list(flat[start:start + 9])
        slot = one_hot(b, 4)                     # which battlefield this is, matching the units' marker
        rows.append(header + [flat[layout.SCORED_THIS_TURN + 2 * b], flat[layout.SCORED_THIS_TURN + 2 * b + 1],
                              flat[layout.BROUGHT_BY + b]] + slot)
    return rows


def units_to_keep(units, unit_object_ids, steps):
    """At most layout.TOKEN_TYPES["units"] units (40). Rarely there are more
    (token-heavy boards: 41 was seen against MCTS). Then the units the current
    options involve are kept first (so every pointer still finds its unit),
    then units at battlefields, then units at base, in the engine's order."""
    max_units = layout.TOKEN_TYPES["units"][0]
    if len(units) <= max_units:
        return units, unit_object_ids
    _, option_objects = steps.options()
    involved = {int(object_id) for object_id in np.asarray(option_objects).ravel() if object_id >= 0}
    location = layout.WRAPPER_UNIT_COLUMNS.index("location")

    def priority(row):
        if int(unit_object_ids[row]) in involved:
            return 0
        return 1 if units[row][location] > 0 else 2
    keep = sorted(sorted(range(len(units)), key=priority)[:max_units])   # back in the engine's order
    return units[keep], unit_object_ids[keep]


def unit_rows(units, object_ids=(), moving=frozenset()):
    """The wrapper's unit rows, with the 'location' number (0 = base, 1-4 =
    battlefield) turned into the one-hot location columns, and 'moving_now'
    for the units in a move still being declared (choices.ChoiceSteps.moving_units)."""
    location = layout.WRAPPER_UNIT_COLUMNS.index("location")
    rows = []
    for unit, object_id in zip(units, object_ids if len(object_ids) else [-1] * len(units)):
        other_columns = [value for i, value in enumerate(unit) if i != location]
        rows.append(other_columns + one_hot(int(unit[location]), len(layout.LOCATION_COLUMNS))
                    + [1.0 if int(object_id) in moving else 0.0])
    return rows


def champion_rows(flat):
    """Champions still waiting in their champion zone. Once played, a champion
    is a unit on the board and appears in 'units' instead."""
    rows = []
    for block, mine in ((layout.MY_BLOCK, 1.0), (layout.OPPONENT_BLOCK, 0.0)):
        if flat[block + layout.CHAMPION_ID] > 0 and flat[block + layout.CHAMPION_IN_ZONE] > 0:
            rows.append([flat[block + layout.CHAMPION_ID], mine])
    return rows


def hand_rows(flat):
    """Cards in my hand: [card id, cost]. (The opponent's hand is hidden; its
    size is in the global numbers.)"""
    return [[flat[layout.MY_BLOCK + id_offset], flat[layout.MY_BLOCK + cost_offset]]
            for id_offset, cost_offset in zip(layout.HAND_IDS, layout.HAND_COSTS)
            if flat[layout.MY_BLOCK + id_offset] > 0]


def chain_rows(flat):
    """Items on the chain, in order: [source card id, mine, target card id 1, target card id 2].
    The chain can hold more items, but the flat vector only records the first 4;
    the full chain size is still in the global numbers."""
    recorded = min(int(flat[layout.CHAIN_SIZE]), layout.TOKEN_TYPES["chain"][0])
    return [[flat[layout.CHAIN_SOURCES + 2 * i], flat[layout.CHAIN_SOURCES + 2 * i + 1],
             flat[layout.CHAIN_TARGETS + 2 * i], flat[layout.CHAIN_TARGETS + 2 * i + 1]]
            for i in range(recorded)]


def zone_card_rows(flat):
    """One row per distinct card in each off-board zone: [card id, zone index, count].
    A card with no copies left simply has no row."""
    rows = []
    for zone in range(len(layout.ZONE_NAMES)):
        start = layout.ZONE_LISTS + zone * layout.CARD_VOCAB
        counts = flat[start:start + layout.CARD_VOCAB]
        for position in np.flatnonzero(counts):
            rows.append([position + 1, zone, counts[position]])     # position i holds card id i+1
    return rows


def action_pointers(steps, unit_object_ids):
    """For each option and each role (layout.POINTER_ROLES: source, targets,
    moved unit, chosen object, the unit asking the question): the row in
    'units' of the unit involved, or -1.
    Matching uses the engine's object ids, so it picks the exact unit even
    when two copies of the same card are on the board."""
    row_of_object = {int(object_id): row for row, object_id in enumerate(unit_object_ids)}
    pointers = np.full((layout.MAX_ACTIONS, len(layout.POINTER_ROLES)), -1, dtype=np.int64)
    _, option_objects = steps.options()
    for action_index, object_ids in enumerate(option_objects[:layout.MAX_ACTIONS]):
        for role, object_id in enumerate(object_ids[layout.POINTER_OBJECT_POSITIONS]):
            pointers[action_index, role] = row_of_object.get(int(object_id), -1)
    return pointers


# ─── Shared helpers ──────────────────────────────────────────────────────────

def one_hot(index, size):
    """[0, …, 1, …, 0] with the 1 at `index`."""
    values = [0.0] * size
    values[index] = 1.0
    return values


def legal_actions(steps):
    """The current step's options (our action features + the step columns),
    padded to 64 rows, and a mask of the real rows.

    Rarely there are more than 64 options in one step (e.g. "name a tag"
    lists 137 names). Then only the first 64 are offered; option i is still
    option i of the step, so the chosen row can be passed to steps.pick()."""
    option_features, _ = steps.options()
    features = list(option_features)[:layout.MAX_ACTIONS]
    actions, mask = pad(features, layout.MAX_ACTIONS, layout.ACTION_FEATURE_SIZE, "legal action")
    return actions, mask


def pad(rows, max_rows, num_columns, name):
    """A list of rows → a fixed-size (max_rows, num_columns) table + mask.
    Real rows go at the top; the rest are zeros with mask False. More rows than
    the limit is a rare edge case (a very long game, a huge board); the extra
    rows are dropped rather than ending training (units are chosen before
    this, in units_to_keep)."""
    rows = rows[:max_rows]
    table = np.zeros((max_rows, num_columns), dtype=np.float32)
    if rows:
        table[:len(rows)] = np.asarray(rows, dtype=np.float32)
    mask = np.zeros(max_rows, dtype=bool)
    mask[:len(rows)] = True
    return table, mask