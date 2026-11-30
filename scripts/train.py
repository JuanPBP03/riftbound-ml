"""Training: wires the other files together.

    python scripts/train.py                                   # settings from rbml/config.py
    python scripts/train.py --representation tokens --seed 2  # any setting overridden
    tensorboard --logdir runs
"""
import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor
import os
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from rbml.buffer import RolloutBuffer, to_tensors
from rbml.config import Config, config_from_command_line
from rbml.env import RiftboundEnv, step_games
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

    envs = [RiftboundEnv(cfg, seed=cfg.seed * 100 + env_index) for env_index in range(cfg.num_envs)]
    pool = ThreadPoolExecutor(cfg.num_threads) if cfg.num_threads > 1 else None
    model = make_model(cfg).to(device)
    if cfg.init_model:
        model.load_state_dict(torch.load(cfg.init_model, map_location=device))
        print(f"continuing from {cfg.init_model}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    current_observations = [env.reset() for env in envs]           # one per game
    observation = to_tensors(current_observations, device)         # batched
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
                distribution, value = policy(model, observation)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)

            actions_on_cpu = action.cpu().tolist()          # one GPU→CPU copy for all games
            current_observations, rewards, dones, continues, just_finished = step_games(envs, actions_on_cpu, pool)
            finished_games += just_finished

            buffer.store(step, observation, action, log_prob, value,
                         torch.tensor(rewards, device=device), starts_new_game,
                         torch.tensor(continues, dtype=torch.float32, device=device))
            observation = to_tensors(current_observations, device)
            starts_new_game = torch.tensor(dones, dtype=torch.float32, device=device)
            total_decisions += cfg.num_envs

        # 2. Score each action, 3. Learn from them
        with torch.no_grad():
            _, value_after_rollout = policy(model, observation)
        advantages, returns = compute_advantages(buffer, value_after_rollout, starts_new_game,
                                                 cfg.gamma, cfg.gae_lambda)
        losses, diagnostics = ppo_update(model, optimizer, buffer, advantages, returns, cfg)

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
        writer.add_scalar("games/engine_errors", sum(env.engine_errors for env in envs), total_decisions)
        decisions_per_second = total_decisions / (time.time() - start_time)
        print(f"update {update}/{num_updates}  games {len(finished_games)}  "
              f"win rate {win_rate:.2f}  {decisions_per_second:.0f} decisions/s")
        if update % cfg.save_every == 0 or update == num_updates:
            torch.save(model.state_dict(), os.path.join(run_dir, f"model_{total_decisions}.pt"))

    writer.close()
    if pool is not None:
        pool.shutdown()
    return run_dir


if __name__ == "__main__":
    train(config_from_command_line())