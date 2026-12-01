"""Training: wires the other files together.

    python scripts/train.py                                   # settings from rbml/config.py
    python scripts/train.py --representation tokens --seed 2  # any setting overridden
    tensorboard --logdir runs
"""
import dataclasses
import json
import os
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from rbml.buffer import RolloutBuffer
from rbml.config import Config, config_from_command_line
from rbml.games import make_games
from rbml.model import make_model
from rbml.ppo import compute_advantages, policy, ppo_update


def train(cfg: Config):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    print(f"training on: {device}, representation: {cfg.representation}")
    run_dir = os.path.join(cfg.run_dir, f"{cfg.run_name or 'run'}_{time.strftime('%Y-%m-%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as config_file:
        json.dump(dataclasses.asdict(cfg), config_file, indent=2)
    writer = SummaryWriter(run_dir)

    games = make_games(cfg)            # before anything touches the GPU (worker processes)
    model = make_model(cfg).to(device)
    if cfg.init_model:
        model.load_state_dict(torch.load(cfg.init_model, map_location=device))
        print(f"continuing from {cfg.init_model}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    fast_model = compiled(model, cfg.compile_model)   # same weights; used for every forward pass

    observation = to_device(games.reset(), device)
    example_observation = {part: batch[0] for part, batch in observation.items()}
    buffer = RolloutBuffer(cfg.num_steps, cfg.num_envs, example_observation, device)
    starts_new_game = torch.zeros(cfg.num_envs, device=device)
    num_updates = max(1, cfg.total_steps // (cfg.num_envs * cfg.num_steps))
    total_decisions, start_time = 0, time.time()

    for update in range(1, num_updates + 1):
        # Learning-rate annealing: full rate at the start, close to 0 at the end.
        optimizer.param_groups[0]["lr"] = cfg.learning_rate * (1 - (update - 1) / num_updates)

        # 1. Play: collect num_steps decisions in every game
        finished_games = []
        for step in range(cfg.num_steps):
            with torch.no_grad():
                distribution, value = policy(fast_model, observation)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)

            actions_on_cpu = action.cpu().tolist()          # one GPU→CPU copy for all games
            next_observation, rewards, dones, continues, just_finished = games.step(actions_on_cpu)
            finished_games += just_finished

            buffer.store(step, observation, action, log_prob, value,
                         torch.as_tensor(rewards, device=device), starts_new_game,
                         torch.as_tensor(continues, dtype=torch.float32, device=device))
            observation = to_device(next_observation, device)
            starts_new_game = torch.as_tensor(dones, dtype=torch.float32, device=device)
            total_decisions += cfg.num_envs

        # 2. Score each action, 3. Learn from them
        with torch.no_grad():
            _, value_after_rollout = policy(fast_model, observation)
        advantages, returns = compute_advantages(buffer, value_after_rollout, starts_new_game,
                                                 cfg.gamma, cfg.gae_lambda)
        losses, diagnostics = ppo_update(fast_model, optimizer, buffer, advantages, returns, cfg)

        # Log and save
        for loss_name, loss_value in losses.items():
            writer.add_scalar(f"losses/{loss_name}", loss_value, total_decisions)
        for name, diagnostic_value in diagnostics.items():
            writer.add_scalar(f"diagnostics/{name}", diagnostic_value, total_decisions)
        if finished_games:
            win_rate = np.mean([game["outcome"] == 1.0 for game in finished_games])
            writer.add_scalar("games/win_rate", win_rate, total_decisions)
            writer.add_scalar("games/length", np.mean([game["length"] for game in finished_games]),
                              total_decisions)
        else:
            win_rate = float("nan")
        writer.add_scalar("games/engine_errors", games.engine_errors(), total_decisions)
        decisions_per_second = total_decisions / (time.time() - start_time)
        print(f"update {update}/{num_updates}  games {len(finished_games)}  "
              f"win rate {win_rate:.2f}  {decisions_per_second:.0f} decisions/s")
        if update % cfg.save_every == 0 or update == num_updates:
            torch.save(model.state_dict(), os.path.join(run_dir, f"model_{total_decisions}.pt"))

    writer.close()
    games.close()
    return run_dir


def to_device(observation, device):
    """Dict of numpy arrays (one row per game) → dict of tensors on `device`."""
    return {part: torch.as_tensor(array).to(device, non_blocking=True) for part, array in observation.items()}


def compiled(model, mode):
    """The model wrapped by torch.compile (same parameters), or the model itself."""
    if mode == "none":
        return model
    backend = "cudagraphs" if mode == "cudagraphs" else "inductor"
    print(f"compiling the model with torch.compile (backend {backend}); the first update is slower")
    return CompiledModel(model, torch.compile(model, backend=backend, dynamic=False))


class CompiledModel:
    """Calls the compiled model; everything else (parameters, saving) is the
    original model's. dynamic=False above: one compiled version per batch size
    (games per step, minibatch size) instead of shapes that vary at run time,
    which CUDA graphs can't replay. The outputs are copied, because a CUDA
    graph reuses its output memory on the next call."""

    def __init__(self, model, compiled_model):
        self.model, self.compiled_model = model, compiled_model

    def __call__(self, observation):
        torch.compiler.cudagraph_mark_step_begin()     # a new call: earlier outputs may be reused
        action_scores, value = self.compiled_model(observation)
        return action_scores.clone(), value.clone()

    def parameters(self):
        return self.model.parameters()


if __name__ == "__main__":
    train(config_from_command_line())