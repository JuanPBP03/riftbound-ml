"""Extra rewards on top of the game result, from a reward file (config.reward_file).

Without a file the reward is the game result only: +1 win, -1 loss, 0 draw.
A file adds terms, each a named signal (below) with a weight, in two sections:

    # teachers/combat.toml
    [bonus]              # plain rewards: these CHANGE what the agent optimizes
    combat_won = 0.3
    combat_lost = -0.3

    [potential]          # shaping: reward = γ·Φ(next) − Φ(now), with Φ = 0 at the
    point_difference = 0.1   # game's end. The best policy stays the same (Ng et al.,
                             # 1999); feedback just comes sooner.

The game result is always part of the reward and isn't in the file.

  [bonus] signals (counted between one of the agent's decisions and its next):
    combat_won        combats that ended with the agent controlling the battlefield
    combat_lost       ... with the opponent controlling it
    points_scored     points the agent scored
    points_conceded   points the opponent scored
  [potential] signals (a value of the game state, the agent's point of view):
    point_difference  the agent's points minus the opponent's

A combat = a battlefield contested while both players have units there (only
one side there is a capture, not a combat); its winner is whoever controls the
battlefield once it's no longer contested. (Same rule as audit_targets.py.)

To add a signal: a function here, and its name in BONUS_SIGNALS or POTENTIALS.

Rewards are worked out for the learner's seat, so a reward file can't be used
with "self" opponents (the learner on both seats) yet.
"""
try:
    import tomllib                                   # Python 3.11+
except ModuleNotFoundError:                          # older Python: pip install tomli
    import tomli as tomllib

import numpy as np

from rbml import riftbound_py

BONUS_SIGNALS = ("combat_won", "combat_lost", "points_scored", "points_conceded")
POTENTIALS = ("point_difference",)

UNIT = {name: i for i, name in enumerate(riftbound_py.Env.unit_columns())}
BATTLEFIELD, BATTLEFIELD_SIZE = 158, 49          # alpharune features: battlefield b's header at 158 + 49*b
CONTROLLER, CONTESTED = 1, 2                     # header fields (controller: 0 none, 1 observer, 2 other)


class RewardSpec:
    """A parsed reward file: {signal: weight} for the [bonus] and [potential] sections."""

    def __init__(self, bonus=None, potential=None, source=""):
        self.bonus, self.potential, self.source = dict(bonus or {}), dict(potential or {}), source
        for name in self.bonus:
            if name not in BONUS_SIGNALS:
                raise ValueError(f"{source}: unknown [bonus] signal {name!r}; known: {', '.join(BONUS_SIGNALS)}")
        for name in self.potential:
            if name not in POTENTIALS:
                raise ValueError(f"{source}: unknown [potential] signal {name!r}; known: {', '.join(POTENTIALS)}")

    @classmethod
    def load(cls, path):
        """"" -> no extra rewards."""
        if not path:
            return cls()
        with open(path, "rb") as file:
            sections = tomllib.load(file)
        unknown = set(sections) - {"bonus", "potential"}
        if unknown:
            raise ValueError(f"{path}: unknown section(s) {sorted(unknown)}; use [bonus] and [potential]")
        return cls(sections.get("bonus"), sections.get("potential"), source=path)

    def is_empty(self):
        return not self.bonus and not self.potential

    def changes_objective(self):
        return bool(self.bonus)

    def needs_combats(self):
        return any(name.startswith("combat_") for name in self.bonus)

    def describe(self):
        if self.is_empty():
            return "reward: game result only"
        terms = ", ".join([f"{n} {w:+g}" for n, w in self.bonus.items()]
                          + [f"potential {n} ×{w:g}" for n, w in self.potential.items()])
        verdict = ("objective CHANGED by bonus terms (" + ", ".join(self.bonus) + ")"
                   if self.changes_objective() else "objective unchanged (potential terms only)")
        return f"reward: game result + {terms} [{self.source}]; {verdict}"


class CombatTracker:
    """Follows the combats of one game, step by step: call update() after every
    engine step. ended_won[seat] counts the combats seat has won so far."""

    def __init__(self):
        self.active, self.won = set(), [0, 0]

    def update(self, game):
        features = np.asarray(game.observation(0))              # seat 0's view; winners converted below
        rows, _ = (np.asarray(part) for part in game.board_units(0))
        now = set()
        for slot in range(4):
            header = BATTLEFIELD + BATTLEFIELD_SIZE * slot
            if features[header + CONTESTED]:
                sides = {int(row[UNIT["mine"]] > 0) for row in rows if int(row[UNIT["location"]]) == slot + 1}
                if sides == {0, 1}:
                    now.add(slot)
        for slot in self.active - now:
            controller = int(features[BATTLEFIELD + BATTLEFIELD_SIZE * slot + CONTROLLER])
            if controller in (1, 2):
                self.won[controller - 1] += 1                   # 1 = seat 0 controls it, 2 = seat 1
        self.active = now


class RewardTracker:
    """The extra rewards of one game, for the learner's seat."""

    def __init__(self, spec, gamma):
        self.spec, self.gamma = spec, gamma
        self.combats = CombatTracker() if spec.needs_combats() else None

    def reset(self, game, seat):
        self.seat = seat
        if self.combats is not None:
            self.combats = CombatTracker()
            self.combats.update(game)
        self.totals = {name: 0.0 for name in [*self.spec.bonus, *self.spec.potential]}
        self.at_decision = self._signals(game)

    def after_engine_step(self, game):
        if self.combats is not None:
            self.combats.update(game)

    def _signals(self, game):
        scores = game.scores()
        me, other = self.seat, 1 - self.seat
        values = {"my_points": scores[me], "their_points": scores[other]}
        if self.combats is not None:
            values["won"], values["lost"] = self.combats.won[me], self.combats.won[other]
        return values

    def decision_reward(self, game, done):
        """The extra reward for the decision just completed: bonus events since
        the previous decision, plus γ·Φ(now) − Φ(before) (Φ = 0 once the game is over)."""
        if self.spec.is_empty():
            return 0.0
        before, now = self.at_decision, self._signals(game)
        events = {"points_scored": now["my_points"] - before["my_points"],
                  "points_conceded": now["their_points"] - before["their_points"]}
        if self.combats is not None:
            events["combat_won"] = now["won"] - before["won"]
            events["combat_lost"] = now["lost"] - before["lost"]
        reward = 0.0
        for name, weight in self.spec.bonus.items():
            term = weight * events[name]
            self.totals[name] += term
            reward += term
        for name, weight in self.spec.potential.items():
            phi_before = weight * potential(name, before)
            phi_now = 0.0 if done else weight * potential(name, now)
            term = self.gamma * phi_now - phi_before
            self.totals[name] += term
            reward += term
        self.at_decision = now
        return reward


def potential(name, values):
    if name == "point_difference":
        return values["my_points"] - values["their_points"]
    raise ValueError(f"unknown potential {name!r}")
