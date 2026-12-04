"""Constants describing what the agent sees. No logic here, only numbers and names.

Two kinds of constants:
  1. Positions in alpharune's flat 10,944-number vector (where to read things).
  2. The token tables that token mode builds (how many rows, what each column means).

Positions come from alpharune's src/ml/feature_extractor.h (the `layout` namespace)
and from counting the fields written by extractPlayerFeatures.
"""
from rbml import riftbound_py
from rbml.choices import FEATURE_COLUMNS, OBJECT_COLUMNS, STAGE_COLUMNS

# ─── Sizes reported by the engine ────────────────────────────────────────────
STATE_SIZE = riftbound_py.Env.observation_size()               # 10944
# Each option row: our action features (Env.legal_action_rows(); the column
# names come from native/env.cpp, actionRowColumns) + which step of the choice
# this is (choices.py: action / first pick / second pick, and "more to choose").
ACTION_COLUMNS = list(FEATURE_COLUMNS) + STAGE_COLUMNS
ACTION_FEATURE_SIZE = len(ACTION_COLUMNS)                       # 101 + 4 = 105
MAX_ACTIONS = 64
CARD_VOCAB = 2048                                              # card ids are 1..2048, 0 = none


# ─── 1. Positions in the flat vector ─────────────────────────────────────────

# Each player has a 70-number block: mine starts at 18, the opponent's at 88.
MY_BLOCK = 18
OPPONENT_BLOCK = 88

# Offsets inside a player block
CHAMPION_ID, CHAMPION_IN_ZONE = 8, 9
LEGEND_ID = 10
HAND_IDS = range(19, 29)            # up to 10 card ids
HAND_COSTS = range(29, 39)          # their costs, same order

# Player-block offsets that are plain game numbers (not card ids, not unit details):
#   0-7 score, XP, hand size, deck size, rune deck size, energy, burned out, cards played
#   9 champion in zone, 11 legend exhausted, 12-18 power per domain, 39-52 runes,
#   60 gear count, 63-69 trash/banish sizes, discarded, battlefields scored/controlled,
#   Legion, cost modifiers
PLAYER_NUMBERS = ([*range(0, 8), 9, 11, *range(12, 19), *range(39, 53), 60, *range(63, 70)])

# Game-level numbers outside the player blocks
GLOBALS = range(0, 10)              # turn, phase, whose turn, chain size, showdown, ...
COST_MODIFIERS = range(362, 366)
PLAY_LOCKOUT = range(10710, 10712)
EXTRA_GLOBALS = range(10904, 10928) # includes the battlefield count at 10927

CHAIN_SIZE = 5                      # position of "number of chain items" (in GLOBALS)
CHAIN_SOURCES = 10                  # chain item i: source id at 10+2i, "mine" at 11+2i
CHAIN_TARGETS = 354                 # chain item i: target ids at 354+2i, 355+2i

BATTLEFIELD_BLOCK = 158             # battlefield b starts at 158 + 49*b
BATTLEFIELD_BLOCK_SIZE = 49         # first 9 numbers are the battlefield's own header
SCORED_THIS_TURN = 366              # battlefield b: 366+2b (by me), 367+2b (by opponent)
BROUGHT_BY = 10928                  # battlefield b: who brought it
BATTLEFIELD_COUNT = 10927

ZONE_LISTS = 470                    # five lists of 2048 counts: position i holds card id i+1
ZONE_NAMES = ["my deck", "my trash", "my banishment", "opponent trash", "opponent banishment"]

ACTION_CARD_ID_POSITIONS = [i for i, name in enumerate(ACTION_COLUMNS) if name.endswith("_id")]   # 10 card ids


# ─── 2. Token tables (token mode) ────────────────────────────────────────────
# Each token type is a table: up to MAX rows, one per card/unit/battlefield,
# with the named columns below. Columns ending in "_id" hold card ids; the model
# looks those up in the card table instead of reading them as numbers.

# Where something is, as a one-hot (a category, not an amount). Units use all five;
# a battlefield token uses the four battlefield columns to mark its own slot, so
# "unit at battlefield 1" and "battlefield 1" carry the same marker.
LOCATION_COLUMNS = ["in_base", "at_battlefield_1", "at_battlefield_2",
                    "at_battlefield_3", "at_battlefield_4"]

BATTLEFIELD_COLUMNS = ["card_id", "controller", "contested", "combat", "showdown",
                       "facedown_count", "i_am_attacker", "combat_phase", "is_token",
                       "scored_by_me", "scored_by_opponent", "brought_by",
                       *LOCATION_COLUMNS[1:]]
CHAMPION_COLUMNS = ["card_id", "mine"]
HAND_COLUMNS = ["card_id", "cost"]
CHAIN_COLUMNS = ["source_id", "mine", "target1_id", "target2_id"]
# The wrapper's 21 unit columns, with its single "location" number (0 = base,
# 1-4 = battlefield) replaced by the one-hot LOCATION_COLUMNS.
WRAPPER_UNIT_COLUMNS = riftbound_py.Env.unit_columns()
# Plus "moving_now": 1 for the units already in a move its player is still
# adding units to (config.moves_in_steps; a model without it ignores the column).
UNIT_COLUMNS = [name for name in WRAPPER_UNIT_COLUMNS if name != "location"] + LOCATION_COLUMNS + ["moving_now"]
ZONE_COLUMNS = ["card_id", "zone", "count"]
# Delayed abilities still waiting to fire (Imperial Decree's "this turn", Deadly
# Flourish's "when it dies", ...): the wrapper's columns, card id first.
DELAYED_COLUMNS = riftbound_py.Env.delayed_columns()

# name → (maximum rows, column names). This order is also the order of the tokens
# in the model's sequence (after the single global token).
TOKEN_TYPES = {
    "battlefields": (4, BATTLEFIELD_COLUMNS),
    "champions": (2, CHAMPION_COLUMNS),
    "hand": (10, HAND_COLUMNS),
    "chain": (4, CHAIN_COLUMNS),
    "units": (40, UNIT_COLUMNS),            # largest seen in 150 scripted games: 19; 41 once vs MCTS (observation.units_to_keep)
    "zone_cards": (64, ZONE_COLUMNS),       # largest seen in 150 scripted games: 38
    "delayed": (8, DELAYED_COLUMNS),        # read only by a model with config.delayed_tokens
}
# Token types a model reads only when switched on (older checkpoints have no
# input layer for them).
OPTIONAL_TOKEN_TYPES = {"delayed": "delayed_tokens"}

# Pointers: for each action, which units-row it involves in each of these roles (-1 = none)
# (object columns of Env.legal_action_rows(); the mulligan cards are in hand, not units)
POINTER_ROLES = ["source", "target1", "target2", "moved_unit", "chosen", "asking"]
POINTER_OBJECT_POSITIONS = [OBJECT_COLUMNS.index(role) for role in POINTER_ROLES]


def card_id_columns(columns):
    """Indices of the columns that hold card ids (names ending in '_id')."""
    return [index for index, name in enumerate(columns) if name.endswith("_id")]


# Number of game numbers in the global row
GLOBAL_SIZE = len(GLOBALS) + 2 * len(PLAYER_NUMBERS) + len(COST_MODIFIERS) + \
              len(PLAY_LOCKOUT) + len(EXTRA_GLOBALS)
