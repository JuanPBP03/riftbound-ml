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
    use_attention_kernel(cfg.attention_kernel)
    if cfg.representation == "flat":
        from rbml.model_flat import FlatMLP
        return FlatMLP(value_sees_choice=cfg.value_sees_choice)
    if cfg.representation == "tokens":
        from rbml.model_tokens import TokenAttention
        return TokenAttention(cross_attention=cfg.cross_attention, value_sees_choice=cfg.value_sees_choice,
                              card_embedding=cfg.card_embedding, alpharune_dir=cfg.alpharune_dir,
                              delayed_tokens=cfg.delayed_tokens, moves_in_steps=cfg.moves_in_steps)
    raise ValueError(f"unknown representation {cfg.representation!r}")


def use_attention_kernel(kernel):
    """config.attention_kernel, for the whole process (PyTorch's switch is global)."""
    if kernel not in ("auto", "math"):
        raise ValueError(f"attention_kernel {kernel!r}: use 'auto' or 'math'")
    use_others = kernel == "auto"
    torch.backends.cuda.enable_flash_sdp(use_others)
    torch.backends.cuda.enable_mem_efficient_sdp(use_others)
    torch.backends.cuda.enable_math_sdp(True)


def mean_of_options(action_summaries, mask):
    """The average of the legal options' summaries (padding rows left out):
    what the value head sees of the choice when value_sees_choice is on.
    Within a decision split into steps, every option of a later step carries
    what was picked before (the spell, the first target) and the step flags,
    so the average says what has been chosen so far. (batch, size)."""
    weights = mask.unsqueeze(-1).to(action_summaries.dtype)
    return (action_summaries * weights).sum(1) / weights.sum(1).clamp(min=1)


def squash(values):
    """Shrinks large raw numbers so they don't swamp the network: sign(x)·log(1+|x|).
    0 stays 0, small values barely change, 2000 becomes about 7.6.
    TODO(custom): replace with proper per-field scaling (e.g. points / 8)."""
    return torch.sign(values) * torch.log1p(values.abs())
