"""Training: wires the other files together.

    python scripts/train.py                                   # settings from rbml/config.py
    python scripts/train.py --representation tokens --seed 2  # any setting overridden
    tensorboard --logdir runs
"""
import dataclasses
import json
import os
import shutil
import time

import numpy as np
import torch

from rbml.buffer import RolloutBuffer
from rbml.config import Config, config_from_command_line
from rbml.curriculum import SnapshotPool, schedule, stage_at, uses_snapshots
from rbml.env import opponent_pool
from rbml.games import make_games
from rbml.model import make_model
from rbml.ppo import compute_advantages, policy, ppo_update
from rbml.rewards import RewardSpec


def widen_value_head(weights, model):
    """Starting with value_sees_choice from a model trained without it: the
    value head's first layer takes more inputs now. The old weights go in
    the columns they had, the new columns (the options' average) start at
    0, so the value starts out exactly as the old model's."""
    name = "value_head.0.weight"
    old, new = weights.get(name), model.state_dict()[name]
    if old is not None and old.shape[1] < new.shape[1] and old.shape[0] == new.shape[0]:
        widened = torch.zeros_like(new)
        widened[:, :old.shape[1]] = old
        weights[name] = widened
        print("value_sees_choice: the value head's new inputs start at 0")


def train(cfg: Config):
    checkpoint = None
    if cfg.resume:
        checkpoint = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        cfg = resumed_config(checkpoint["config"], cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    print(f"training on: {device}, representation: {cfg.representation}")
    if checkpoint is not None:
        run_dir = os.path.dirname(os.path.abspath(cfg.resume))    # the same run folder: logs continue
        print(f"resuming {run_dir} after update {checkpoint['update']} "
              f"({checkpoint['total_decisions']} decisions)")
    else:
        run_dir = os.path.join(cfg.run_dir, f"{cfg.run_name or 'run'}_{time.strftime('%Y-%m-%d_%H%M%S')}")
        os.makedirs(run_dir, exist_ok=True)
        if cfg.reward_file:
            # The run's own copy: it records what this run optimized, and resuming uses it.
            copy = os.path.join(run_dir, "reward.toml")
            shutil.copyfile(cfg.reward_file, copy)
            cfg = dataclasses.replace(cfg, reward_file=copy)
        with open(os.path.join(run_dir, "config.json"), "w") as config_file:
            json.dump(dataclasses.asdict(cfg), config_file, indent=2)
    # Imported here, not at the top: worker processes re-import this file when
    # they start, and TensorBoard pulls in TensorFlow where it's installed
    # (Colab), which floods the output with its start-up messages.
    from torch.utils.tensorboard import SummaryWriter
    # purge_step: on resume, drop anything logged after the checkpoint (it is replayed)
    writer = SummaryWriter(run_dir, purge_step=checkpoint["total_decisions"] + 1 if checkpoint else None)

    reward_spec = RewardSpec.load(cfg.reward_file)
    print(reward_spec.describe())
    if not reward_spec.is_empty() and any("self" in opponent_pool(spec)[0] for _, spec in schedule(cfg)):
        raise ValueError("a reward file can't be used with 'self' opponents yet (rbml/rewards.py)")

    games = make_games(cfg)            # before anything touches the GPU (worker processes)
    model = make_model(cfg).to(device)
    if cfg.init_model and checkpoint is None:
        weights = torch.load(cfg.init_model, map_location=device)
        weights = weights["model"] if "model" in weights else weights      # resume.pt or model_<n>.pt
        widen_value_head(weights, model)
        model.load_state_dict(weights)
        print(f"starting from the weights in {cfg.init_model}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    first_update, total_decisions = 1, 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_random_state(checkpoint["random_state"])
        first_update, total_decisions = checkpoint["update"] + 1, checkpoint["total_decisions"]

    # Opponents: the curriculum's stages (or config.opponent all along), and
    # the learner's frozen copies for snapshot self-play.
    stages = schedule(cfg)
    self_play = uses_snapshots(stages)
    if self_play and cfg.snapshot_every < 1:
        raise ValueError("snapshot opponents need snapshot_every >= 1")
    snapshots = SnapshotPool(run_dir, cfg.snapshot_pool, checkpoint.get("snapshots", ()) if checkpoint else ())
    if self_play and not snapshots.names:
        snapshots.save(model, total_decisions)         # the first opponent copy: the untrained network
    stage = stage_at(stages, total_decisions)
    games.set_opponents(stages[stage][1], snapshots.paths())
    opponents_sent = (stage, list(snapshots.names))
    if len(stages) > 1:
        print(f"curriculum: stage {stage + 1}/{len(stages)}: {stages[stage][1]}")

    observation = to_device(games.reset(), device)
    seats, both_seats = seat_tensors(games, device)                # whose decision each observation is
    example_observation = {part: batch[0] for part, batch in observation.items()}
    buffer = RolloutBuffer(cfg.num_steps, cfg.num_envs, example_observation, device)
    starts_new_game = torch.zeros(cfg.num_envs, device=device)
    num_updates = max(1, cfg.total_steps // (cfg.num_envs * cfg.num_steps))
    start_time, decisions_at_start = time.time(), total_decisions

    for update in range(first_update, num_updates + 1):
        # Learning-rate annealing: full rate at the start, learning_rate × lr_floor at the end.
        progress = (update - 1) / num_updates
        optimizer.param_groups[0]["lr"] = cfg.learning_rate * (1 - progress * (1 - cfg.lr_floor))
        # Next curriculum stage and/or new snapshots: from each game's next game on.
        stage = stage_at(stages, total_decisions)
        if (stage, snapshots.names) != opponents_sent:
            if stage != opponents_sent[0]:
                print(f"curriculum: stage {stage + 1}/{len(stages)} from {total_decisions} decisions: "
                      f"{stages[stage][1]}")
            games.set_opponents(stages[stage][1], snapshots.paths())
            opponents_sent = (stage, list(snapshots.names))

        # 1. Play: collect num_steps decisions in every game
        finished_games = []
        for step in range(cfg.num_steps):
            with torch.no_grad():
                distribution, value = policy(model, observation)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)

            actions_on_cpu = action.cpu().tolist()          # one GPU→CPU copy for all games
            next_observation, rewards, dones, continues, just_finished = games.step(actions_on_cpu)
            finished_games += just_finished

            buffer.store(step, observation, action, log_prob, value,
                         torch.as_tensor(rewards, device=device), starts_new_game,
                         torch.as_tensor(continues, dtype=torch.float32, device=device), seats, both_seats)
            observation = to_device(next_observation, device)
            seats, both_seats = seat_tensors(games, device)
            starts_new_game = torch.as_tensor(dones, dtype=torch.float32, device=device)
            total_decisions += cfg.num_envs

        # 2. Score each action, 3. Learn from them
        with torch.no_grad():
            _, value_after_rollout = policy(model, observation)
        if cfg.upgo_coef > 0:
            advantages, returns, upgo_returns = compute_advantages(
                buffer, value_after_rollout, starts_new_game, cfg.gamma, cfg.gae_lambda,
                seats, both_seats, with_upgo=True)
        else:
            advantages, returns = compute_advantages(buffer, value_after_rollout, starts_new_game,
                                                     cfg.gamma, cfg.gae_lambda, seats, both_seats)
            upgo_returns = None
        losses, diagnostics = ppo_update(model, optimizer, buffer, advantages, returns, cfg, upgo_returns)
        if self_play and update % cfg.snapshot_every == 0:
            snapshots.save(model, total_decisions)

        # Log and save
        for loss_name, loss_value in losses.items():
            writer.add_scalar(f"losses/{loss_name}", loss_value, total_decisions)
        for name, diagnostic_value in diagnostics.items():
            writer.add_scalar(f"diagnostics/{name}", diagnostic_value, total_decisions)
        # "self" games are the learner against itself (~0.5 by design): the
        # headline win rate is over the other games, when there are any.
        rated_games = [game for game in finished_games if game["opponent"] != "self"] or finished_games
        if finished_games:
            win_rate = np.mean([game["outcome"] == 1.0 for game in rated_games])
            writer.add_scalar("games/win_rate", win_rate, total_decisions)
            writer.add_scalar("games/length", np.mean([game["length"] for game in finished_games]),
                              total_decisions)
            opponents = sorted({game["opponent"] for game in finished_games})
            if len(opponents) > 1:                         # a mix: also the win rate against each
                for opponent in opponents:
                    against = [game["outcome"] == 1.0 for game in finished_games if game["opponent"] == opponent]
                    writer.add_scalar(f"games/win_rate_vs/{opponent}", np.mean(against), total_decisions)
        else:
            win_rate = float("nan")
        writer.add_scalar("games/engine_errors", games.engine_errors(), total_decisions)
        writer.add_scalar("diagnostics/learning_rate", optimizer.param_groups[0]["lr"], total_decisions)
        for term in [*reward_spec.bonus, *reward_spec.potential]:          # reward file terms, per game
            totals = [game["reward_terms"].get(term, 0.0) for game in finished_games]
            if totals:
                writer.add_scalar(f"rewards/{term}", np.mean(totals), total_decisions)
        if len(stages) > 1:
            writer.add_scalar("curriculum/stage", stage + 1, total_decisions)
        decisions_per_second = (total_decisions - decisions_at_start) / (time.time() - start_time)
        print(f"update {update}/{num_updates}  games {len(finished_games)}  "
              f"win rate {win_rate:.2f}  {decisions_per_second:.0f} decisions/s")
        if update % cfg.save_every == 0 or update == num_updates:
            torch.save(model.state_dict(), os.path.join(run_dir, f"model_{total_decisions}.pt"))
            writer.flush()
            save_resume_checkpoint(run_dir, cfg, model, optimizer, update, total_decisions, snapshots.names)

    writer.close()
    games.close()
    return run_dir


# ─── Resuming ─────────────────────────────────────────────────────────────────

# Settings that change only speed, not results: a resumed run may use other
# values (e.g. a different machine). Everything else comes from the checkpoint.
SPEED_ONLY_SETTINGS = ("device", "num_workers", "num_threads")


def seat_tensors(games, device):
    """games.seats() as tensors: each observation's deciding seat, and whether
    its game is a "self" game (the learner plays both seats)."""
    seats, both_seats = games.seats()
    return (torch.as_tensor(seats, dtype=torch.long, device=device),
            torch.as_tensor(both_seats, dtype=torch.bool, device=device))


def save_resume_checkpoint(run_dir, cfg, model, optimizer, update, total_decisions, snapshots=()):
    """resume.pt: everything to continue this run (overwritten each time).
    Written to a temporary file first, so a disconnect mid-write can't leave a
    broken checkpoint behind."""
    checkpoint = {
        "config": dataclasses.asdict(cfg),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": update,
        "total_decisions": total_decisions,
        "snapshots": list(snapshots),            # the snapshot pool (file names in <run>/snapshots/)
        "random_state": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                         "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
    }
    temporary = os.path.join(run_dir, "resume.pt.tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, os.path.join(run_dir, "resume.pt"))


def resumed_config(saved, given):
    """The checkpoint's settings, with only the speed-only ones taken from this
    command line. The games get new seeds (game_seed_offset), so the resumed
    run doesn't replay the games its first part started with."""
    defaults = dataclasses.asdict(Config())
    known = {name: value for name, value in saved.items() if name in defaults}
    for name in SPEED_ONLY_SETTINGS:
        known[name] = getattr(given, name)
    ignored = [name for name, value in dataclasses.asdict(given).items()
               if name not in SPEED_ONLY_SETTINGS + ("resume",) and value != defaults[name]
               and value != known.get(name)]
    if ignored:
        print(f"resuming: ignoring {', '.join(ignored)} (a resumed run keeps its settings)")
    known["resume"] = given.resume
    known["game_seed_offset"] = saved.get("game_seed_offset", 0) + 1
    return Config(**known)


def restore_random_state(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def to_device(observation, device):
    """Dict of numpy arrays (one row per game) → dict of tensors on `device`."""
    return {part: torch.as_tensor(array).to(device, non_blocking=True) for part, array in observation.items()}


if __name__ == "__main__":
    train(config_from_command_line())