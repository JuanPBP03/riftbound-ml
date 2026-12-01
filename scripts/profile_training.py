"""Where does training time go? Times a few real training iterations, split
into their parts, without saving anything.

    python scripts/profile_training.py                           # settings from rbml/config.py
    python scripts/profile_training.py --representation tokens --opponent scripted \
        --num_envs 128 --num_steps 64 --num_minibatches 32 --num_workers 12 --iterations 2

Every training setting can be given, with the same names as for train.py.

One training iteration = collect (play num_envs × num_steps decisions) + update
(PPO learns from them). Collection is split further into:
    network       the model choosing actions (forward pass)
    engine        the game + the opponent's moves (with workers: everything the
                  workers do, as the trainer waits for it)
    observations  building the agent's observations in Python
    to tensors    stacking them into batched tensors
"""
import argparse
import os
import sys
import time

import torch

from rbml import env as env_module
from rbml.buffer import RolloutBuffer
from rbml.config import config_from_command_line
from rbml.games import make_games
from rbml.model import make_model
from rbml.ppo import compute_advantages, policy, ppo_update

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import compiled, to_device                                    # noqa: E402


class Stopwatch:
    """Adds up time per named part: with stopwatch("network"): ..."""

    def __init__(self):
        self.totals = {}

    def __call__(self, part):
        stopwatch = self

        class Timer:
            def __enter__(self):
                self.start = time.perf_counter()

            def __exit__(self, *_):
                elapsed = time.perf_counter() - self.start
                stopwatch.totals[part] = stopwatch.totals.get(part, 0.0) + elapsed
        return Timer()


def profile(cfg, iterations):
    stopwatch = Stopwatch()
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available()
                          else "cpu" if cfg.device == "auto" else cfg.device)

    # Time observation building separately: it happens inside env.step()/reset().
    # (Not with threads: several games build at once, so the times would overlap.)
    original_build = env_module.build_observation

    def timed_build(*args, **kwargs):
        with stopwatch("observations"):
            return original_build(*args, **kwargs)
    # (Nor with worker processes: that happens in the workers.)
    if cfg.num_threads <= 1 and cfg.num_workers == 0:
        env_module.build_observation = timed_build

    games = make_games(cfg)
    model = make_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    fast_model = compiled(model, cfg.compile_model)
    observation = to_device(games.reset(), device)
    buffer = RolloutBuffer(cfg.num_steps, cfg.num_envs,
                           {part: batch[0] for part, batch in observation.items()}, device)
    starts_new_game = torch.zeros(cfg.num_envs, device=device)
    stopwatch.totals.clear()                       # don't count the setup

    for _ in range(iterations):
        for step in range(cfg.num_steps):
            with stopwatch("network"), torch.inference_mode():
                distribution, value = policy(fast_model, observation)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)
                actions_on_cpu = action.cpu().tolist()
            with stopwatch("engine + observations"):
                next_observation, rewards, dones, continues, _ = games.step(actions_on_cpu)
            buffer.store(step, observation, action, log_prob, value,
                         torch.as_tensor(rewards, device=device), starts_new_game,
                         torch.as_tensor(continues, dtype=torch.float32, device=device))
            with stopwatch("to tensors"):
                observation = to_device(next_observation, device)
            starts_new_game = torch.tensor(dones, dtype=torch.float32, device=device)

        with stopwatch("update"):
            with torch.inference_mode():
                _, value_after_rollout = policy(fast_model, observation)
            advantages, returns = compute_advantages(buffer, value_after_rollout, starts_new_game,
                                                     cfg.gamma, cfg.gae_lambda)
            ppo_update(fast_model, optimizer, buffer, advantages, returns, cfg)
            if device.type == "cuda":
                torch.cuda.synchronize()

    env_module.build_observation = original_build
    games.close()
    totals = stopwatch.totals
    if "observations" in totals:
        totals["engine"] = totals.pop("engine + observations") - totals["observations"]
    return totals, device


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--iterations", type=int, default=3)
    args, config_args = parser.parse_known_args()
    cfg = config_from_command_line(config_args)

    totals, device = profile(cfg, args.iterations)
    decisions = args.iterations * cfg.num_envs * cfg.num_steps
    total_time = sum(totals.values())
    print(f"{cfg.representation} model vs {cfg.opponent}, {cfg.num_envs} games × {cfg.num_steps} steps, "
          f"{cfg.num_workers} worker process(es), {cfg.num_threads} thread(s), "
          f"on {device}: {decisions / total_time:.0f} decisions/s overall")
    for part in ["network", "engine", "observations", "engine + observations", "to tensors", "update"]:
        if part in totals:
            print(f"  {part:21} {totals[part]:6.1f} s   {totals[part] / total_time:4.0%}")


if __name__ == "__main__":
    main()