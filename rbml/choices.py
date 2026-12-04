"""Turning one long list of legal actions into a few short choices.

alpharune lists every complete action as its own option: "play Singularity on
units B and D" is one row, and with 20 units on the board Singularity alone is
211 rows. Here the list is split into steps, and the agent picks one step at a
time:

    1. which action:   play Singularity / play Lonely Poro / move to battlefield 1 / end turn
    2. first pick:     none / A / B / C / D            (only if there is one to make)
    3. second pick:    none / C / D                    (only if there is one to make)

The picks are an action's two targets, for a mulligan the (up to) two cards
set aside, or (with config.moves_in_steps) for a standard move the unit that
moves: one pick, "move to battlefield 1", then which unit. Without it, every
unit-and-destination pair is its own action: with 14 ways to move, moving as a whole lost to a
single End Turn whenever the agent played its top option, even when it
preferred to move. Each step is an ordinary decision for the agent (an observation, a
few options, a pick). The engine is not touched until the steps add up to
exactly one of its own rows; that row's index is then played. So the engine
still decides what is legal, and nothing about the rules changes.

Order-free picks: alpharune lists a set like {B, D} once (Singularity: "up to
two units"; a mulligan's two cards), so a fixed slot order would make the agent
learn alpharune's sorting. Where a group never lists a pair in both orders, its
picks are treated as a set: after picking D, every unit that forms a legal set
with D is offered. Where both orders are listed (Deathgrip: kill one, pump the
other), the picks have roles, and the first pick is the first role.

More units join a move through the engine's own questions ("move another
unit with this move?"), asked before anything moves. With moves_in_steps
each such question shows the move so far, as the steps of one action do:
its destination in every option, and its units marked 'moving_now'
(patches/alpharune/0002 keeps the move in progress where the wrapper can
read it).

Everything else that tells rows apart (the card or ability, where a unit is
played or moved to, the answer to a question, ...) stays in step 1. No row has
picks of two kinds (checked over 60 games: only standard moves have a moved
unit, and never with targets).

Rows come from Env.legal_action_rows(); columns are looked up by name.
"""
import numpy as np

from rbml import riftbound_py

FEATURE_COLUMNS = riftbound_py.Env.action_row_columns()
OBJECT_COLUMNS = riftbound_py.Env.action_object_columns()
NO_PICK = -1

# The pairs of slots that can be split into steps: (feature columns holding the
# picks' card ids, object columns holding their object ids).
PICK_SLOTS = {
    "targets": (["target1_id", "target2_id"], ["target1", "target2"]),
    "mulligan": (["mulligan1_id", "mulligan2_id"], ["mulligan1", "mulligan2"]),
    "move": (["moved_unit_id"], ["moved_unit"]),       # one pick: which unit moves (config.moves_in_steps)
}
PICK_FEATURES = {kind: [FEATURE_COLUMNS.index(c) for c in f] for kind, (f, _) in PICK_SLOTS.items()}
PICK_OBJECTS = {kind: [OBJECT_COLUMNS.index(c) for c in o] for kind, (_, o) in PICK_SLOTS.items()}

# For a move still being declared (see ChoiceSteps.__init__).
MOVE_JOIN_COLUMN = FEATURE_COLUMNS.index("prompt_move_another_unit")
PLACE_COLUMNS = [FEATURE_COLUMNS.index(c) for c in
                 ["place_base", "place_battlefield_1", "place_battlefield_2", "place_battlefield_3", "place_battlefield_4"]]

STAGES = ["action", "first pick", "second pick"]
# Columns added to every option row: the step (one-hot), and whether picking
# this option leads to another step.
STAGE_COLUMNS = ["stage_" + stage.replace(" ", "_") for stage in STAGES] + ["more_to_choose"]


def choice_steps(game, moves_in_steps=False):
    """ChoiceSteps for the game's current decision (its decider's move in
    progress included, when moves_in_steps)."""
    features, objects = game.legal_action_rows()
    in_progress = game.move_in_progress(game.current_player()) if moves_in_steps else (-1, [])
    return ChoiceSteps(features, objects, moves_in_steps, in_progress)


class ChoiceSteps:
    """The current decision, split into steps. Made fresh at every decision.

        steps = ChoiceSteps(*game.legal_action_rows())
        features, objects = steps.options()       # what to show the agent now
        engine_index = steps.pick(option)         # None while more steps follow
    """

    def __init__(self, features, objects, moves_in_steps=False, move_in_progress=(-1, [])):
        # The pick kinds in use: "move" only with config.moves_in_steps (models
        # trained before it saw every unit-and-destination move as one action).
        self.pick_features = {kind: cols for kind, cols in PICK_FEATURES.items() if moves_in_steps or kind != "move"}
        self.pick_objects = {kind: cols for kind, cols in PICK_OBJECTS.items() if moves_in_steps or kind != "move"}
        self.features = np.asarray(features, dtype=np.float32)    # (num_legal, columns)
        # A move still being declared ("move another unit with this move?"):
        # its units, and its destination written into every option, like a
        # move action's own. Nothing has moved yet, so the board doesn't show
        # either. Only with moves_in_steps (Env.move_in_progress).
        place, units = move_in_progress if moves_in_steps else (-1, [])
        self.moving_units = frozenset(int(u) for u in units)
        if place >= 0 and len(self.features) and self.features[0, MOVE_JOIN_COLUMN]:
            self.features = self.features.copy()
            self.features[:, PLACE_COLUMNS[place]] = 1.0
        self.objects = np.asarray(objects, dtype=np.int64)        # (num_legal, object columns)
        self.stage = 0
        self.rows = list(range(len(self.features)))              # engine rows still possible
        self.first_pick = None
        self.kind = "targets"                                    # which slots the picks fill
        self.order_free = False
        self.groups = self._group_by_action()
        self._build_options()

    # ── What the agent is shown ──

    def options(self):
        """The current step's options as rows: (features + stage columns, objects)."""
        return self.option_features, self.option_objects

    def pick(self, option):
        """Take option number `option`. Returns the engine row to play once the
        choice is complete, otherwise None (the next step is ready)."""
        self._take(option)
        while True:
            if len(self.rows) == 1 or self.stage >= len(STAGES):
                return self.rows[0]          # (rows that still differ in nothing shown are equivalent)
            self._build_options()
            if len(self.option_rows) > 1:
                return None
            self._take(0)                    # only one way on: nothing to decide, take it

    def _take(self, option):
        self.rows = self.option_rows[option]
        if self.stage == 0:
            self.kind = self._pick_kind(self.rows)
            self.order_free = self._picks_are_order_free(self.rows)
        elif self.stage == 1:
            self.first_pick = self.option_picks[option]
        self.stage += 1

    # ── Grouping ──

    def _group_by_action(self):
        """Rows that are the same action except for their picks → one group."""
        all_pick_features = sum(self.pick_features.values(), [])
        all_pick_objects = sum(self.pick_objects.values(), [])
        groups = {}
        for row in range(len(self.features)):
            key_features = self.features[row].copy()
            key_features[all_pick_features] = 0
            key_objects = self.objects[row].copy()
            key_objects[all_pick_objects] = NO_PICK
            groups.setdefault((key_features.tobytes(), key_objects.tobytes()), []).append(row)
        return list(groups.values())

    def _pick_kind(self, rows):
        for kind, slots in self.pick_objects.items():
            if (self.objects[rows][:, slots] != NO_PICK).any():
                return kind
        return "targets"

    def _picks_of(self, row):
        """The row's (first, second) picks; a one-slot kind has no second."""
        picks = [self.objects[row, slot] for slot in self.pick_objects[self.kind]]
        return picks + [NO_PICK] * (2 - len(picks))

    def _picks_are_order_free(self, rows):
        pairs = {tuple(self._picks_of(row)) for row in rows}
        pairs = {(a, b) for a, b in pairs if b != NO_PICK}
        return bool(pairs) and not any((b, a) in pairs for a, b in pairs)

    # ── Building each step's options ──

    def _build_options(self):
        if self.stage == 0:
            option_rows = [rows for rows in self.groups if set(rows) & set(self.rows)]
            option_picks = [None] * len(option_rows)
        else:
            by_pick = {}
            for row in self.rows:
                first, second = self._picks_of(row)
                if self.stage == 1:
                    if self.order_free and first != NO_PICK:
                        candidates = [first, second] if second != NO_PICK else [first]
                    else:
                        candidates = [first]
                else:   # second pick: whatever completes the row with the first pick
                    if self.order_free and second == self.first_pick and first != NO_PICK:
                        candidates = [first]
                    else:
                        candidates = [second]
                for pick in candidates:
                    by_pick.setdefault(pick, []).append(row)
            option_picks = list(by_pick)
            option_rows = [by_pick[pick] for pick in option_picks]
        self.option_rows, self.option_picks = option_rows, option_picks
        self._build_option_table()

    def _build_option_table(self):
        """One row per option: a representative engine row with the picks set
        to what is chosen so far, plus the stage columns."""
        features, objects = [], []
        for rows, pick in zip(self.option_rows, self.option_picks):
            row = rows[0]
            feature_row = self.features[row].copy()
            object_row = self.objects[row].copy()
            if self.stage == 0:
                chosen = []
            elif self.stage == 1:
                chosen = [pick]
            else:
                chosen = [self.first_pick, pick]
            if self.stage > 0:
                for slot, (feature_col, object_col) in enumerate(zip(self.pick_features[self.kind],
                                                                     self.pick_objects[self.kind])):
                    object_id = chosen[slot] if slot < len(chosen) else NO_PICK
                    object_row[object_col] = object_id
                    feature_row[feature_col] = self._card_of(object_id)
            else:   # the action itself: its picks are still to come
                for kind in self.pick_objects:
                    if len(rows) > 1:
                        feature_row[self.pick_features[kind]] = 0
                        object_row[self.pick_objects[kind]] = NO_PICK
            stage_columns = np.zeros(len(STAGE_COLUMNS), dtype=np.float32)
            stage_columns[self.stage] = 1.0
            stage_columns[-1] = 1.0 if len(rows) > 1 else 0.0
            features.append(np.concatenate([feature_row, stage_columns]))
            objects.append(object_row)
        self.option_features = np.asarray(features, dtype=np.float32).reshape(
            len(features), len(FEATURE_COLUMNS) + len(STAGE_COLUMNS))
        self.option_objects = np.asarray(objects, dtype=np.int64).reshape(len(objects), len(OBJECT_COLUMNS))

    def _card_of(self, object_id):
        """The card id the engine's rows give this pick (0 = none / not visible)."""
        if object_id == NO_PICK:
            return 0.0
        for feature_col, object_col in zip(self.pick_features[self.kind], self.pick_objects[self.kind]):
            rows = np.nonzero(self.objects[:, object_col] == object_id)[0]
            if len(rows):
                return self.features[rows[0], feature_col]
        return 0.0
