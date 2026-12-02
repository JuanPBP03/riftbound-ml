"""Stores one rollout: everything PPO needs to learn from it. No need to edit.

It makes one storage array per observation part, copying each part's shape
and type from an example observation, so it adapts automatically when
env.build_observation returns new or different parts.
"""
import numpy as np
import torch


def to_tensors(observations, device):
    """List of observation dicts (one per game) → one dict of batched tensors."""
    return {part: torch.as_tensor(np.stack([observation[part] for observation in observations]), device=device)
            for part in observations[0]}


class RolloutBuffer:
    def __init__(self, num_steps, num_envs, example_observation, device):
        storage_shape = (num_steps, num_envs)
        self.observations = {
            part: torch.zeros(storage_shape + example.shape, dtype=example.dtype, device=device)
            for part, example in example_observation.items()
        }
        self.actions = torch.zeros(storage_shape, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(storage_shape, device=device)
        self.values = torch.zeros(storage_shape, device=device)
        self.rewards = torch.zeros(storage_shape, device=device)
        self.starts_new_game = torch.zeros(storage_shape, device=device)   # 1 if this observation began a game
        # 1 if this step only picked part of an action (the next observation is
        # the same decision's next step; choices.py)
        self.continues_choice = torch.zeros(storage_shape, device=device)
        # Whose decision each step was (0/1), and whether its game was a "self"
        # game where the learner plays both seats (compute_advantages).
        self.seats = torch.zeros(storage_shape, dtype=torch.long, device=device)
        self.both_seats = torch.zeros(storage_shape, dtype=torch.bool, device=device)

    def store(self, step, observation, action, log_prob, value, reward, starts_new_game, continues_choice,
              seats=None, both_seats=None):
        for part in self.observations:
            self.observations[part][step] = observation[part]
        self.actions[step] = action
        self.log_probs[step] = log_prob
        self.values[step] = value
        self.rewards[step] = reward
        self.starts_new_game[step] = starts_new_game
        self.continues_choice[step] = continues_choice
        self.seats[step] = 0 if seats is None else seats
        self.both_seats[step] = False if both_seats is None else both_seats

    def flat_observations(self):
        """Observations with the (step, game) dimensions merged into one."""
        return {part: stored.reshape((-1,) + stored.shape[2:]) for part, stored in self.observations.items()}