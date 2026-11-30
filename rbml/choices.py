"""Turning one long list of legal actions into a few short choices.

alpharune lists every complete action as its own option: "play Singularity on
units B and D" is one row, and with 20 units on the board Singularity alone is
211 rows. Here the list is split into steps, and the agent picks one step at a
time:

    1. which action:        play Singularity / play Lonely Poro / move ... / end turn
    2. its first target:    none / A / B / C / D            (only if it has targets)
    3. its second target:   none / C / D                    (only if it has two)

Each step is an ordinary decision for the agent (an observation, a few options,
a pick). The engine is not touched until the steps add up to exactly one of its
own rows; that row's index is then played. So the engine still decides what is
legal, and nothing about the rules changes.

Order-free targets: alpharune lists a set like {B, D} once (Singularity: "up to
two units"), so a fixed slot order would make the agent learn alpharune's
sorting. Where a card never lists a pair in both orders, its targets are treated
as a set: after picking D, every unit that forms a legal set with D is offered.
Where both orders are listed (Deathgrip: kill one, pump the other), the targets
have roles, and the first pick is the first role.

Only the two target slots are split. Everything else that tells rows apart (the
card or ability, where a unit is played, which units move, ...) stays in step 1.
"""
import numpy as np

# Where the two targets sit in alpharune's 25 action features and in the
# 6 object columns of Env.legal_action_objects().
TARGET_FEATURES = [15, 16]       # target card ids
TARGET_OBJECTS = [1, 2]          # target object ids
NO_TARGET = -1

STAGES = ["action", "first target", "second target"]
# Columns added to every option row: the step (one-hot), and whether picking
# this option leads to another step.
STAGE_COLUMNS = ["stage_" + stage.replace(" ", "_") for stage in STAGES] + ["more_to_choose"]


class ChoiceSteps:
    """The current decision, split into steps. Made fresh at every decision.

        steps = ChoiceSteps(features, objects)   # the engine's legal rows
        features, objects = steps.options()       # what to show the agent now
        engine_index = steps.pick(option)         # None while more steps follow
    """

    def __init__(self, features, objects):
        self.features = np.asarray(features, dtype=np.float32)    # (num_legal, 25)
        self.objects = np.asarray(objects, dtype=np.int64)        # (num_legal, 6)
        self.stage = 0
        self.rows = list(range(len(self.features)))              # engine rows still possible
        self.first_target = None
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
        self.rows = self.option_rows[option]
        if self.stage == 0:
            self.order_free = self._targets_are_order_free(self.rows)
        elif self.stage == 1:
            self.first_target = self.option_targets[option]
        self.stage += 1
        while True:
            if len(self.rows) == 1:
                return self.rows[0]
            if self.stage >= len(STAGES):
                return self.rows[0]          # rows that differ in nothing shown: equivalent
            self._build_options()
            if len(self.option_rows) > 1:
                return None
            # Only one way to go on: no decision to make, take it and continue.
            self.rows = self.option_rows[0]
            if self.stage == 1:
                self.first_target = self.option_targets[0]
            self.stage += 1

    # ── Building each step's options ──

    def _group_by_action(self):
        """Rows that are the same action except for their targets → one group."""
        groups = {}
        for row in range(len(self.features)):
            key_features = self.features[row].copy()
            key_features[TARGET_FEATURES] = 0
            key_objects = self.objects[row].copy()
            key_objects[TARGET_OBJECTS] = NO_TARGET
            groups.setdefault((key_features.tobytes(), key_objects.tobytes()), []).append(row)
        return list(groups.values())

    def _targets_are_order_free(self, rows):
        pairs = {(self.objects[row, 1], self.objects[row, 2]) for row in rows
                 if self.objects[row, 2] != NO_TARGET}
        return bool(pairs) and not any((second, first) in pairs for first, second in pairs)

    def _targets_of(self, row):
        return [self.objects[row, slot] for slot in TARGET_OBJECTS]

    def _build_options(self):
        option_rows, option_targets = [], []
        if self.stage == 0:
            option_rows = [rows for rows in self.groups if set(rows) & set(self.rows)]
            option_targets = [None] * len(option_rows)
        else:
            by_target = {}
            for row in self.rows:
                first, second = self._targets_of(row)
                if self.stage == 1:
                    candidates = [first, second] if self.order_free else [first]
                    if self.order_free and first == NO_TARGET:
                        candidates = [NO_TARGET]
                else:   # second target: whatever completes the row with the first pick
                    if self.order_free and second == self.first_target and first != NO_TARGET:
                        candidates = [first]
                    else:
                        candidates = [second]
                for target in candidates:
                    if self.order_free and self.stage == 1 and target == NO_TARGET and first != NO_TARGET:
                        continue
                    by_target.setdefault(target, []).append(row)
            option_targets = list(by_target)
            option_rows = [by_target[target] for target in option_targets]
        self.option_rows, self.option_targets = option_rows, option_targets
        self._build_option_table()

    def _build_option_table(self):
        """One row per option: a representative engine row with the targets set
        to what is chosen so far, plus the stage columns."""
        features, objects = [], []
        for rows, target in zip(self.option_rows, self.option_targets):
            row = rows[0]
            feature_row = self.features[row].copy()
            object_row = self.objects[row].copy()
            chosen = [] if self.stage == 0 else [self.first_target if self.stage == 2 else target]
            if self.stage == 2:
                chosen.append(target)
            for slot in range(2):
                object_id = chosen[slot] if slot < len(chosen) else NO_TARGET
                object_row[TARGET_OBJECTS[slot]] = object_id
                feature_row[TARGET_FEATURES[slot]] = self._card_of(object_id)
            stage_columns = np.zeros(len(STAGE_COLUMNS), dtype=np.float32)
            stage_columns[self.stage] = 1.0
            stage_columns[-1] = 1.0 if len(rows) > 1 else 0.0
            features.append(np.concatenate([feature_row, stage_columns]))
            objects.append(object_row)
        self.option_features = np.asarray(features, dtype=np.float32)
        self.option_objects = np.asarray(objects, dtype=np.int64)

    def _card_of(self, object_id):
        """The card id the engine's features give this target (0 = none)."""
        if object_id == NO_TARGET:
            return 0.0
        for slot in range(2):
            rows = np.nonzero(self.objects[:, TARGET_OBJECTS[slot]] == object_id)[0]
            if len(rows):
                return self.features[rows[0], TARGET_FEATURES[slot]]
        return 0.0
