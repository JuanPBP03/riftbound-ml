"""Load a trained model from a checkpoint file.

A checkpoint holds only weights; which network they belong to (flat or
tokens, cross-attention, ...) is in the run's config.json, next to it.
Both kinds of checkpoint work: model_<n>.pt (just the weights) and resume.pt
(the weights under "model", plus the optimizer and counters)."""
import dataclasses
import json
import os

import torch

from rbml.config import Config
from rbml.model import make_model


def load_model(checkpoint_path):
    """→ (the run's Config, the model on the CPU in eval mode)."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "config.json")
    with open(config_path) as file:
        saved = json.load(file)
    known = {field.name for field in dataclasses.fields(Config)}
    cfg = Config(**{name: value for name, value in saved.items() if name in known})
    if not os.path.isdir(cfg.alpharune_dir):
        # Trained on another machine (e.g. your PC's path, read on Colab): use this one's alpharune.
        cfg = dataclasses.replace(cfg, alpharune_dir=Config().alpharune_dir)
    model = make_model(cfg)
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(weights["model"] if "model" in weights else weights)
    model.eval()
    return cfg, model
