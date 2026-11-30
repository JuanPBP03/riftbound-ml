"""Safety net: run this after ANY change. Takes well under a minute.

    PYTHONPATH=<folder with riftbound_py> python check.py

It checks each part on its own, then runs a tiny training, for BOTH
representations ("flat" and "tokens"). If everything prints OK, your change
didn't break the pipeline. If something fails, the message says which part
and why.
"""
import tempfile

import numpy as np
import torch

from rbml.config import Config

REPRESENTATIONS = ["flat", "tokens"]


def run_check(name, check_function):
    try:
        check_function()
        print(f"  OK    {name}")
        return True
    except Exception as error:
        print(f"  FAIL  {name}: {type(error).__name__}: {error}")
        return False


def check_env(representation):
    from rbml.env import RiftboundEnv
    from rbml.observation_layout import ACTION_FEATURE_SIZE, MAX_ACTIONS
    env = RiftboundEnv(Config(representation=representation), seed=1)
    observation = env.reset()
    assert observation["actions"].shape == (MAX_ACTIONS, ACTION_FEATURE_SIZE), \
        f"actions shape {observation['actions'].shape}"
    assert observation["mask"].shape == (MAX_ACTIONS,) and observation["mask"].any(), \
        "mask is empty or the wrong shape"
    done, decisions = False, 0
    while not done:                                   # play one full game with random legal actions
        if representation == "tokens":
            check_pointers(observation)
        legal_actions = np.flatnonzero(observation["mask"])
        observation, reward, done = env.step(np.random.choice(legal_actions))
        decisions += 1
        assert decisions < 5000, "game never ended"
    assert env.last_game["outcome"] in (-1.0, 0.0, 1.0)
    assert env.engine_errors == 0, "engine errors during the game"


def check_pointers(observation):
    """Every pointer must point at a real unit row (or be -1)."""
    pointers = observation["action_target"]
    real_unit_rows = np.flatnonzero(observation["units_mask"])
    used = pointers[pointers >= 0]
    assert np.isin(used, real_unit_rows).all(), "an action points at a padding unit row"
    assert (pointers[~observation["mask"]] == -1).all(), "a padding action has a pointer"


def check_model(representation):
    from rbml.buffer import to_tensors
    from rbml.env import RiftboundEnv
    from rbml.model import make_model
    from rbml.observation_layout import MAX_ACTIONS
    cfg = Config(representation=representation)
    env = RiftboundEnv(cfg, seed=2)
    observation = to_tensors([env.reset(), env.reset()], "cpu")   # a batch of 2
    action_scores, value = make_model(cfg)(observation)
    assert action_scores.shape == (2, MAX_ACTIONS), \
        f"action_scores should be (batch, 64), got {tuple(action_scores.shape)}"
    assert value.shape == (2,), f"value should be (batch,), got {tuple(value.shape)}"
    assert torch.isfinite(action_scores).all() and torch.isfinite(value).all(), "NaN/inf in model output"


def check_training(representation):
    from train import train
    cfg = Config(representation=representation, num_envs=2, num_steps=64, total_steps=256,
                 num_minibatches=2, run_dir=tempfile.mkdtemp(), save_every=1, init_model="")
    train(cfg)


if __name__ == "__main__":
    results = []
    for representation in REPRESENTATIONS:
        print(f"checking representation = {representation!r}:")
        results += [run_check("environment plays a full game", lambda: check_env(representation)),
                    run_check("model follows the contract", lambda: check_model(representation)),
                    run_check("tiny training run", lambda: check_training(representation))]
    print("ALL OK" if all(results) else "SOMETHING FAILED (see above)")
