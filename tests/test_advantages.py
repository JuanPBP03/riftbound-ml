"""Checks compute_advantages on random rollouts, against two simple references.

    python tests/test_advantages.py

1. Games where the learner plays one seat (every opponent but "self") must
   give exactly what the single-chain GAE always gave (copied below).
2. "self" games (the learner plays both seats) must match GAE run separately
   on each seat's own decisions: that seat's rewards, plus minus the final
   reward if the other seat made the last move, and a value after the rollout
   of +V (the seat about to move) or -V (the other one).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rbml.ppo import compute_advantages  # noqa: E402


class Buffer:
    pass


def old_compute_advantages(buffer, value_after_rollout, done_after_rollout, gamma, gae_lambda):
    """compute_advantages as it was before seats (one chain per game)."""
    num_steps = buffer.rewards.shape[0]
    advantages = torch.zeros_like(buffer.rewards)
    continues = buffer.continues_choice.bool()
    running_advantage = 0.0
    for step in reversed(range(num_steps)):
        if step == num_steps - 1:
            game_continues = 1.0 - done_after_rollout
            next_value = value_after_rollout
        else:
            game_continues = 1.0 - buffer.starts_new_game[step + 1]
            next_value = buffer.values[step + 1]
        step_gamma = torch.where(continues[step], 1.0, gamma)
        step_lambda = torch.where(continues[step], 1.0, gae_lambda)
        surprise = buffer.rewards[step] + step_gamma * next_value * game_continues - buffer.values[step]
        running_advantage = surprise + step_gamma * step_lambda * game_continues * running_advantage
        advantages[step] = running_advantage
    return advantages


def random_rollout(num_steps, num_envs, self_share, generator):
    """Random games with boundaries, split choices, seats and final rewards.
    Returns the buffer plus what comes after the rollout."""
    buffer = Buffer()
    buffer.values = torch.rand(num_steps, num_envs, generator=generator) * 2 - 1
    buffer.rewards = torch.zeros(num_steps, num_envs)
    buffer.starts_new_game = torch.zeros(num_steps, num_envs)
    buffer.continues_choice = torch.zeros(num_steps, num_envs)
    buffer.seats = torch.zeros(num_steps, num_envs, dtype=torch.long)
    buffer.both_seats = torch.zeros(num_steps, num_envs, dtype=torch.bool)
    seat_after = torch.zeros(num_envs, dtype=torch.long)
    both_after = torch.zeros(num_envs, dtype=torch.bool)
    done_after = torch.zeros(num_envs)
    for env in range(num_envs):
        def new_game():
            both = bool(torch.rand(1, generator=generator) < self_share)
            return both, int(torch.randint(0, 2, (1,), generator=generator))
        both, seat = new_game()
        for step in range(num_steps + 1):
            continues = bool(torch.rand(1, generator=generator) < 0.2)
            ends = (not continues) and bool(torch.rand(1, generator=generator) < 0.08)
            if step == num_steps:                     # the observation after the rollout
                seat_after[env], both_after[env] = seat, both
                break
            buffer.seats[step, env], buffer.both_seats[step, env] = seat, both
            buffer.continues_choice[step, env] = float(continues)
            if ends:
                buffer.rewards[step, env] = float(torch.randint(-1, 2, (1,), generator=generator))
                if step + 1 < num_steps:
                    buffer.starts_new_game[step + 1, env] = 1.0
                else:
                    done_after[env] = 1.0
                both, seat = new_game()
            elif not continues and both:              # the turn may pass to the other seat
                if torch.rand(1, generator=generator) < 0.5:
                    seat = 1 - seat
    return buffer, seat_after, both_after, done_after


def per_seat_reference(buffer, value_after, done_after, seat_after, both_after, gamma, gae_lambda):
    """Cut each game into its seats' own decision sequences and run plain GAE on
    each, and UPGO: G = r + γ·(G of the next decision if its own one-step
    surprise was ≥ 0, else its value); the decision after the rollout is never
    upgoing (nothing known yet), and the last one of a finished game gets r."""
    num_steps, num_envs = buffer.rewards.shape
    advantages = torch.zeros(num_steps, num_envs)
    upgo = torch.zeros(num_steps, num_envs)
    for env in range(num_envs):
        games, current = [], []
        for step in range(num_steps):
            if step > 0 and buffer.starts_new_game[step, env]:
                games.append((current, True))
                current = []
            current.append(step)
        games.append((current, bool(done_after[env])))
        for game_number, (steps, finished) in enumerate(games):
            last = game_number == len(games) - 1
            both = bool(buffer.both_seats[steps[0], env])
            end_reward = float(buffer.rewards[steps[-1], env]) if finished else 0.0
            last_mover = int(buffer.seats[steps[-1], env])
            for seat in (0, 1):
                mine = [s for s in steps if int(buffer.seats[s, env]) == seat]
                if not mine:
                    continue
                rewards = [float(buffer.rewards[s, env]) for s in mine]
                if finished and both and seat != last_mover:
                    rewards[-1] += -end_reward
                if finished or not last:
                    bootstrap, has_next = 0.0, 0.0
                elif seat == int(seat_after[env]):
                    bootstrap, has_next = float(value_after[env]), 1.0
                elif both:
                    bootstrap, has_next = -float(value_after[env]), 1.0
                else:
                    bootstrap, has_next = 0.0, 0.0
                running = 0.0
                upgo_next, upgoing_next = 0.0, False
                for k in reversed(range(len(mine))):
                    s = mine[k]
                    cont = bool(buffer.continues_choice[s, env])
                    g, l = (1.0, 1.0) if cont else (gamma, gae_lambda)
                    if k == len(mine) - 1:
                        next_value, alive = bootstrap, has_next
                    else:
                        next_value, alive = float(buffer.values[mine[k + 1], env]), 1.0
                    surprise = rewards[k] + g * next_value * alive - float(buffer.values[s, env])
                    running = surprise + g * l * alive * (running if k < len(mine) - 1 else 0.0)
                    advantages[s, env] = running
                    upgo[s, env] = rewards[k] + g * alive * (upgo_next if upgoing_next else next_value)
                    upgo_next, upgoing_next = float(upgo[s, env]), surprise >= 0
    return advantages, upgo


def main():
    generator = torch.Generator().manual_seed(0)
    gamma, gae_lambda = 0.995, 0.95
    worst_single = worst_self = worst_upgo = worst_default = 0.0
    for trial in range(30):
        # 1. no self games: identical to the old single-chain GAE
        buffer, seat_after, both_after, done_after = random_rollout(64, 16, 0.0, generator)
        value_after = torch.rand(16, generator=generator) * 2 - 1
        new, _ = compute_advantages(buffer, value_after, done_after, gamma, gae_lambda, seat_after, both_after)
        old = old_compute_advantages(buffer, value_after, done_after, gamma, gae_lambda)
        worst_single = max(worst_single, (new - old).abs().max().item())
        # 2. a mix with self games: matches GAE per seat
        buffer, seat_after, both_after, done_after = random_rollout(64, 16, 0.6, generator)
        new, returns = compute_advantages(buffer, value_after, done_after, gamma, gae_lambda, seat_after, both_after)
        reference, upgo_reference = per_seat_reference(buffer, value_after, done_after, seat_after, both_after,
                                                       gamma, gae_lambda)
        worst_self = max(worst_self, (new - reference).abs().max().item())
        # 3. UPGO returns on the same chains, and with_upgo leaves the rest untouched
        with_upgo = compute_advantages(buffer, value_after, done_after, gamma, gae_lambda, seat_after, both_after,
                                       with_upgo=True)
        worst_upgo = max(worst_upgo, (with_upgo[2] - upgo_reference).abs().max().item())
        worst_default = max(worst_default, (with_upgo[0] - new).abs().max().item(),
                            (with_upgo[1] - returns).abs().max().item())
    print(f"one seat per game vs the old GAE:  max difference {worst_single:.2e}")
    print(f"self games vs GAE per seat:        max difference {worst_self:.2e}")
    print(f"UPGO returns vs UPGO per seat:     max difference {worst_upgo:.2e}")
    print(f"GAE with and without with_upgo:    max difference {worst_default:.2e} (must be 0)")
    ok = worst_single < 1e-5 and worst_self < 1e-5 and worst_upgo < 1e-5 and worst_default == 0
    print("OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
