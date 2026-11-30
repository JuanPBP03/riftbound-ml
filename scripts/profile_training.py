"""Where does training time go? Times a few real training iterations, split
into their parts, without saving anything.

    python profile_training.py                                   # settings from config.py
    python profile_training.py --representation tokens --opponent scripted --num-envs 32

One training iteration = collect (play num_envs × num_steps decisions) + update
(PPO learns from them). Collection is split further into:
    network       the model choosing actions (forward pass)
    engine        the game + the opponent's moves
    observations  building the agent's observations in Python
    to tensors    stacking them into batched tensors
"""
import argparse
import dataclasses
import time

import torch

from rbml import env as env_module
from rbml.buffer import RolloutBuffer, to_tensors
from rbml.config import Config
from rbml.env import RiftboundEnv, step_games
from concurrent.futures import ThreadPoolExecutor
from rbml.model import make_model
from rbml.ppo import compute_advantages, policy, ppo_update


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
    if cfg.num_threads <= 1:
        env_module.build_observation = timed_build

    envs = [RiftboundEnv(cfg, seed=cfg.seed * 100 + index) for index in range(cfg.num_envs)]
    pool = ThreadPoolExecutor(cfg.num_threads) if cfg.num_threads > 1 else None
    model = make_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    current_observations = [env.reset() for env in envs]
    observation = to_tensors(current_observations, device)
    buffer = RolloutBuffer(cfg.num_steps, cfg.num_envs,
                           {part: batch[0] for part, batch in observation.items()}, device)
    starts_new_game = torch.zeros(cfg.num_envs, device=device)
    stopwatch.totals.clear()                       # don't count the setup

    for _ in range(iterations):
        for step in range(cfg.num_steps):
            with stopwatch("network"), torch.no_grad():
                distribution, value = policy(model, observation)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)
                actions_on_cpu = action.cpu().tolist()
            with stopwatch("engine + observations"):
                current_observations, rewards, dones, continues, _ = step_games(envs, actions_on_cpu, pool)
            buffer.store(step, observation, action, log_prob, value,
                         torch.tensor(rewards, device=device), starts_new_game,
                         torch.tensor(continues, dtype=torch.float32, device=device))
            with stopwatch("to tensors"):
                observation = to_tensors(current_observations, device)
            starts_new_game = torch.tensor(dones, dtype=torch.float32, device=device)

        with stopwatch("update"):
            with torch.no_grad():
                _, value_after_rollout = policy(model, observation)
            advantages, returns = compute_advantages(buffer, value_after_rollout, starts_new_game,
                                                     cfg.gamma, cfg.gae_lambda)
            ppo_update(model, optimizer, buffer, advantages, returns, cfg)
            if device.type == "cuda":
                torch.cuda.synchronize()

    env_module.build_observation = original_build
    if pool is not None:
        pool.shutdown()
    totals = stopwatch.totals
    if "observations" in totals:
        totals["engine"] = totals.pop("engine + observations") - totals["observations"]
    return totals, device


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--representation")
    parser.add_argument("--opponent")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--num-threads", type=int)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    overrides = {name: value for name, value in vars(args).items()
                 if name != "iterations" and value is not None}
    cfg = dataclasses.replace(Config(), **overrides)

    totals, device = profile(cfg, args.iterations)
    decisions = args.iterations * cfg.num_envs * cfg.num_steps
    total_time = sum(totals.values())
    print(f"{cfg.representation} model vs {cfg.opponent}, {cfg.num_envs} games × {cfg.num_steps} steps, "
          f"{cfg.num_threads} thread(s), "
          f"on {device}: {decisions / total_time:.0f} decisions/s overall")
    for part in ["network", "engine", "observations", "engine + observations", "to tensors", "update"]:
        if part in totals:
            print(f"  {part:21} {totals[part]:6.1f} s   {totals[part] / total_time:4.0%}")


if __name__ == "__main__":
    main()