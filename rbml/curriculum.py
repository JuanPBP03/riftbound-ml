"""The opponent schedule: which opponents training plays against, and when.

A curriculum is a list of stages, each starting at some number of learner
decisions and naming an opponent mix (the same syntax as config.opponent):

    "0: random;  20%: 3*scripted+snapshot;  50%: scripted+ismcts:sims=30+2*snapshot"

Stages are separated by ";", and each is "START: OPPONENT". START is a share of
total_steps ("20%") or a number of decisions ("150000", "150k", "1.5M"); the
first stage starts at 0. A stage begins at the first update that starts at or
after its START, and games already being played finish against their opponent.

Snapshot self-play: "snapshot" in a mix is a frozen copy of the learner,
saved every config.snapshot_every updates. Each game against one draws a
copy from the most recent config.snapshot_pool copies ("snapshot", uniform)
or takes the newest ("snapshot:latest"). Weights mix the two, e.g.
"4*snapshot:latest+snapshot" plays the newest copy 4 games in 5 and an older
one otherwise, so the learner keeps beating the strategies it used to play.
The very first copy is the untrained network, saved before training starts.
"""
import os
import re

import torch

from rbml.env import opponent_pool


def parse_curriculum(spec, total_steps):
    """"0: random; 20%: snapshot" → [(0, "random"), (start, "snapshot")]."""
    stages = []
    for part in (part.strip() for part in spec.split(";") if part.strip()):
        start_text, colon, opponent = part.partition(":")
        if not colon or not opponent.strip():
            raise ValueError(f"curriculum stage {part!r}: write it as START: OPPONENT, e.g. '20%: scripted'")
        start, opponent = parse_start(start_text.strip(), total_steps), opponent.strip()
        opponent_pool(opponent)                                   # fail now, not hours in
        if stages and start <= stages[-1][0]:
            raise ValueError(f"curriculum stage {part!r} must start after the one before it")
        stages.append((start, opponent))
    if not stages:
        raise ValueError(f"curriculum {spec!r} is empty")
    if stages[0][0] != 0:
        raise ValueError(f"the curriculum's first stage must start at 0, not {stages[0][0]}")
    return stages


def parse_start(text, total_steps):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(%|k|K|m|M)?", text)
    if not match:
        raise ValueError(f"curriculum start {text!r}: use a share like '20%' or decisions like '150k'")
    number, unit = float(match.group(1)), match.group(2)
    scale = {None: 1, "%": total_steps / 100, "k": 1e3, "K": 1e3, "m": 1e6, "M": 1e6}[unit]
    return int(round(number * scale))


def schedule(cfg):
    """The stages for this config: its curriculum, or config.opponent all along."""
    if cfg.curriculum.strip():
        return parse_curriculum(cfg.curriculum, cfg.total_steps)
    opponent_pool(cfg.opponent)
    return [(0, cfg.opponent)]


def stage_at(stages, total_decisions):
    """Index of the stage that is on after total_decisions decisions."""
    return max(index for index, (start, _) in enumerate(stages) if start <= total_decisions)


def uses_snapshots(stages):
    return any(agent.startswith("snapshot") for _, spec in stages for agent in opponent_pool(spec)[0])


class SnapshotPool:
    """The learner's frozen copies, as files in <run>/snapshots/. Every copy
    stays on disk (evaluate.py can play them); opponents draw from the most
    recent `size`."""

    def __init__(self, run_dir, size, names=()):
        self.folder = os.path.join(run_dir, "snapshots")
        self.size = size
        self.names = list(names)                    # file names, oldest first

    def save(self, model, total_decisions):
        os.makedirs(self.folder, exist_ok=True)
        name = f"snapshot_{total_decisions}.pt"
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        temporary = os.path.join(self.folder, name + ".tmp")
        torch.save(weights, temporary)
        os.replace(temporary, os.path.join(self.folder, name))   # opponents never see half a file
        if name in self.names:                      # re-saved after a resume
            self.names.remove(name)
        self.names = (self.names + [name])[-self.size:]

    def paths(self):
        return [os.path.join(self.folder, name) for name in self.names]
