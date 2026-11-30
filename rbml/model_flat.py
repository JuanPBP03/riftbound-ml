"""The baseline network: an MLP over alpharune's flat vector.

    state (10,944) ──► state encoder ──► state summary (256) ─┬─► value head ──► value
                                                               │
    each action (25) ─► action encoder ─► action summary (64) ─┴─► action scorer ──► score

Card ids are fed in as plain (squashed) numbers here, which is exactly the
limitation the token model is meant to fix.
"""
import torch
import torch.nn as nn

from rbml.model import squash
from rbml.observation_layout import ACTION_FEATURE_SIZE, STATE_SIZE

STATE_SUMMARY_SIZE = 256
ACTION_SUMMARY_SIZE = 64


class FlatMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_encoder = nn.Sequential(
            nn.Linear(STATE_SIZE, STATE_SUMMARY_SIZE), nn.ReLU(),
            nn.Linear(STATE_SUMMARY_SIZE, STATE_SUMMARY_SIZE), nn.ReLU())
        self.action_encoder = nn.Sequential(nn.Linear(ACTION_FEATURE_SIZE, ACTION_SUMMARY_SIZE), nn.ReLU())
        self.action_scorer = nn.Sequential(
            nn.Linear(STATE_SUMMARY_SIZE + ACTION_SUMMARY_SIZE, 128), nn.ReLU(), nn.Linear(128, 1))
        self.value_head = nn.Sequential(nn.Linear(STATE_SUMMARY_SIZE, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, observation):
        state_summary = self.state_encoder(squash(observation["state"]))        # (batch, 256)
        action_summaries = self.action_encoder(squash(observation["actions"]))  # (batch, 64, 64)

        # Give every action row a copy of the state summary, then score each pair.
        state_per_action = state_summary.unsqueeze(1).expand(-1, action_summaries.shape[1], -1)
        scorer_input = torch.cat([state_per_action, action_summaries], dim=-1)
        action_scores = self.action_scorer(scorer_input).squeeze(-1)            # (batch, 64)

        value = self.value_head(state_summary).squeeze(-1)                      # (batch,)
        return action_scores, value
