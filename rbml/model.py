"""Which network to use, and the rule every network follows.

The contract (train.py and ppo.py rely only on this):

    action_scores, value = model(observation)

    observation:    dict of tensors, each with a leading batch dimension
                    (the parts that observation.py builds)
    action_scores:  (batch, 64) – one score per action row; higher = more likely.
                    Padding rows need no special handling: ppo.py masks them.
    value:          (batch,)    – how good the position looks for the learner

The networks themselves live in:
    model_flat.py    – FlatMLP: the baseline, an MLP over the flat vector
    model_tokens.py  – TokenAttention: tokens + attention + action pointers

Run check.py after changing either; it checks both against this contract.
"""
import torch


def make_model(cfg):
    """The network that matches config.representation."""
    if cfg.representation == "flat":
        from rbml.model_flat import FlatMLP
        return FlatMLP()
    if cfg.representation == "tokens":
        from rbml.model_tokens import TokenAttention
        return TokenAttention(cross_attention=cfg.cross_attention)
    raise ValueError(f"unknown representation {cfg.representation!r}")


def squash(values):
    """Shrinks large raw numbers so they don't swamp the network: sign(x)·log(1+|x|).
    0 stays 0, small values barely change, 2000 becomes about 7.6.
    TODO(custom): replace with proper per-field scaling (e.g. points / 8)."""
    return torch.sign(values) * torch.log1p(values.abs())
