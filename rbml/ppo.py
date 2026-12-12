"""The PPO algorithm, as three functions. No need to edit.

Follows CleanRL's ppo.py (Huang et al., JMLR 2022), including two of its
standard details: learning-rate annealing (in train.py) and advantage
normalisation.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


def policy(model, observation):
    """Run the model; return the action distribution and the value.
    Padding rows (mask False) get probability 0.

    The batch is trimmed first (see trim_padding), so the distribution has
    as many rows as the batch's longest list of legal actions, not always 64.
    Action i is still the engine's action i."""
    observation = trim_padding(observation)
    action_scores, value = model(observation)
    action_scores = action_scores.masked_fill(~observation["mask"], -1e8)
    return Categorical(logits=action_scores), value


# Tables that are padded to a fixed size, and the parts trimmed along with
# each: "<table>": (its mask, parts with the same rows). Tables an observation
# doesn't have (e.g. units in flat mode) are skipped.
PADDED_TABLES = {
    "actions": ("mask", ["actions", "action_target"]),
    **{name: (f"{name}_mask", [name]) for name in
       ["battlefields", "champions", "hand", "chain", "units", "zone_cards", "delayed"]},
}


def trim_padding(observation):
    """Cut every padded table down to the longest one in this batch.

    observation.py pads each table to its maximum (64 actions, 40 units, 64
    zone cards, ...) with the real rows at the top. Most of that is padding,
    and the models mask padding out, so dropping the rows no game in the batch
    uses gives the same results with much less work – attention cost grows
    with the square of the number of tokens. Pointers stay valid: they only
    point at real unit rows, which are never cut. At least one row is kept
    per table so no shape is ever 0."""
    present = [(mask_name, parts) for mask_name, parts in PADDED_TABLES.values()
               if mask_name in observation]
    counts = torch.stack([observation[mask_name].sum(dim=1).max() for mask_name, _ in present])
    trimmed = dict(observation)
    for (mask_name, parts), rows_used in zip(present, counts.tolist()):   # one GPU→CPU copy
        keep = max(int(rows_used), 1)
        for part in [mask_name, *parts]:
            if part in observation:                       # flat mode has no action_target
                trimmed[part] = observation[part][:, :keep]
    return trimmed


def compute_advantages(buffer, value_after_rollout, done_after_rollout, gamma, gae_lambda,
                       seat_after_rollout=None, both_after_rollout=None, with_upgo=False):
    """GAE: for each stored action, how much better things went than the
    value head expected. Works backwards so a win/loss reaches earlier actions.

    Each game's decisions are followed per seat: a decision's "next" is the
    same seat's next decision in that game. Against other opponents only the
    learner's seat ever appears, so that's simply the next step. In "self"
    games (buffer.both_seats) the learner plays both seats, whose decisions
    interleave: each seat gets its own chain, the last mover gets the result
    (env.step's reward), and the other seat's last decision gets the opposite
    (the game is zero-sum). If such a game is still going when the rollout
    ends, the seat not about to move has no value estimate of its own; it uses
    minus the mover's (exact for a correct value of a zero-sum game).

    seat_after_rollout / both_after_rollout: the same for the observation
    after the rollout (default: seat 0, not a self game).

    with_upgo: also return UPGO returns (Vinyals et al. 2019, AlphaStar),
    computed on the same per-seat chains: a third tensor, see upgo_return
    below. The advantages and returns are the same either way."""
    num_steps, num_envs = buffer.rewards.shape
    device = buffer.rewards.device
    advantages = torch.zeros_like(buffer.rewards)
    # Within one action picked in steps (card, then targets), the next
    # observation is the same moment of the game: no discounting, and the
    # credit passes to the earlier picks undiminished (γ = λ = 1 there).
    continues = buffer.continues_choice.bool()
    games = torch.arange(num_envs, device=device)
    if seat_after_rollout is None:
        seat_after_rollout = torch.zeros(num_envs, dtype=torch.long, device=device)
    if both_after_rollout is None:
        both_after_rollout = torch.zeros(num_envs, dtype=torch.bool, device=device)

    # Per game and seat, about that seat's next decision (later in the rollout,
    # or just after it): its value, its advantage, whether there is one in this
    # game (1) or the game ended first (0), and a final result still owed to
    # the seat's last decision (the other seat ended the game).
    next_value = torch.zeros(num_envs, 2, device=device)
    next_advantage = torch.zeros(num_envs, 2, device=device)
    has_next = torch.zeros(num_envs, 2, device=device)
    owed = torch.zeros(num_envs, 2, device=device)
    # UPGO, per game and seat, about that seat's next decision: its UPGO
    # return, and whether it went at least as well as its value predicted
    # (its one-step surprise ≥ 0). After the rollout nothing is known about
    # the next decision's outcome, so it's not "upgoing": bootstrap from V.
    next_upgo = torch.zeros(num_envs, 2, device=device)
    next_upgoing = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    upgo_returns = torch.zeros_like(buffer.rewards)
    # After the rollout: the mover's value, and minus it for the other seat of a self game.
    other_seat = 1 - seat_after_rollout
    next_value[games, seat_after_rollout] = value_after_rollout
    next_value[games, other_seat] = torch.where(both_after_rollout, -value_after_rollout, 0.0)
    has_next[games, seat_after_rollout] = 1.0
    has_next[games, other_seat] = both_after_rollout.float()

    for step in reversed(range(num_steps)):
        game_ended = done_after_rollout if step == num_steps - 1 else buffer.starts_new_game[step + 1]
        # A game ended at this step: what comes after belongs to the next game.
        keep = (1.0 - game_ended).unsqueeze(1)
        next_value, next_advantage, has_next, owed = (next_value * keep, next_advantage * keep,
                                                      has_next * keep, owed * keep)
        next_upgo = next_upgo * keep
        seat, other = buffer.seats[step], 1 - buffer.seats[step]
        # In a self game, the seat that didn't make the last decision lost what the mover won.
        owed[games, other] = torch.where(buffer.both_seats[step] & game_ended.bool(),
                                         -buffer.rewards[step], owed[games, other])

        reward = buffer.rewards[step] + owed[games, seat]
        step_gamma = torch.where(continues[step], 1.0, gamma)
        step_lambda = torch.where(continues[step], 1.0, gae_lambda)
        # One-step surprise: reward + value of the seat's next decision − value predicted now.
        surprise = reward + step_gamma * next_value[games, seat] * has_next[games, seat] - buffer.values[step]
        advantage = surprise + step_gamma * step_lambda * has_next[games, seat] * next_advantage[games, seat]
        advantages[step] = advantage

        # UPGO return: like a Monte Carlo return, but it follows the seat's
        # next decision only while that decision turned out at least as well
        # as expected; past the first one that didn't, it trusts the value
        # instead: G_t = r_t + γ·(G_next if upgoing(next) else V_next). Without
        # a Q head, "turned out well" is the one-step estimate of Q(s, a)
        # beating V(s): r + γ·V(seat's next decision) ≥ V(s), i.e. surprise ≥ 0.
        # (has_next is 0 once the game ended, so the last decision gets r.)
        upgoing = next_upgoing[games, seat]
        continuation = torch.where(upgoing, next_upgo[games, seat], next_value[games, seat])
        upgo_return = reward + step_gamma * has_next[games, seat] * continuation
        upgo_returns[step] = upgo_return

        next_value[games, seat] = buffer.values[step]
        next_advantage[games, seat] = advantage
        has_next[games, seat] = 1.0
        owed[games, seat] = 0.0
        next_upgo[games, seat] = upgo_return
        next_upgoing[games, seat] = surprise >= 0
    returns = advantages + buffer.values
    if with_upgo:
        return advantages, returns, upgo_returns
    return advantages, returns


def ppo_update(model, optimizer, buffer, advantages, returns, cfg, upgo_returns=None):
    """A few passes over the rollout in random minibatches.
    Returns two dicts for logging: the losses, and health checks (diagnostics).

    upgo_returns (from compute_advantages(..., with_upgo=True)) with
    cfg.upgo_coef > 0 adds UPGO's policy-gradient term to PPO's: the same
    clipped surrogate, on the UPGO advantage G_upgo − V(s) instead of GAE's.
    It is not centred (its optimism is the point: it pushes only towards
    actions that led to better-than-expected play, and an "unlucky" action
    is judged by V rather than by later mistakes), only scaled by the same
    std as the minibatch's GAE advantages, so upgo_coef = 1 weighs the two
    alike. On-policy at the first epoch (ratio 1, ρ = 1); the clip keeps
    later epochs from moving further than PPO's own term may.

    This is BGAE's loss (Zhao & Sugawara, "Action Selection in Reinforcement
    Learning with Upgoing Policy Update", ICMLA 2024, Eqs. 11-12): PPO's
    clipped loss + upgo_coef x the same clipped loss on the UPGO advantage.
    Their η blend of the UPGO and GAE advantages (Eq. 8) is left out: its
    operator isn't defined precisely enough to reproduce."""
    use_upgo = upgo_returns is not None and cfg.upgo_coef > 0
    if use_upgo:
        all_upgo_advantages = (upgo_returns - buffer.values).reshape(-1)
        upgo_losses = []
    observations = buffer.flat_observations()
    actions = buffer.actions.reshape(-1)
    old_log_probs = buffer.log_probs.reshape(-1)
    all_advantages = advantages.reshape(-1)
    all_returns = returns.reshape(-1)
    batch_size = len(actions)
    minibatch_size = batch_size // cfg.num_minibatches
    approx_kl_values, clip_fractions = [], []
    policy_losses, value_losses, entropies = [], [], []

    for _ in range(cfg.update_epochs):
        # The order on the model's device, so taking a minibatch doesn't copy
        # indices to the GPU (and wait for it) once per stored part.
        shuffled = torch.as_tensor(np.random.permutation(batch_size), device=actions.device)
        for start in range(0, batch_size, minibatch_size):
            indices = shuffled[start:start + minibatch_size]
            distribution, value = policy(model, {part: stored[indices] for part, stored in observations.items()})
            new_log_probs = distribution.log_prob(actions[indices])

            # How much more (or less) likely each stored action is now than when it was played.
            log_ratio = new_log_probs - old_log_probs[indices]
            ratio = log_ratio.exp()
            advantage = all_advantages[indices]
            advantage_std = advantage.std()
            advantage = (advantage - advantage.mean()) / (advantage_std + 1e-8)
            clipped_ratio = torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
            policy_loss = torch.max(-advantage * ratio, -advantage * clipped_ratio).mean()
            value_loss = 0.5 * ((value - all_returns[indices]) ** 2).mean()
            entropy = distribution.entropy().mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy
            if use_upgo:
                upgo_advantage = all_upgo_advantages[indices] / (advantage_std + 1e-8)
                upgo_loss = torch.max(-upgo_advantage * ratio, -upgo_advantage * clipped_ratio).mean()
                loss = loss + cfg.upgo_coef * upgo_loss
                upgo_losses.append(upgo_loss.detach())

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            # For logging: every minibatch, averaged at the end. Kept on the
            # GPU until then: .item() here would make the CPU wait for the GPU
            # every minibatch, leaving the GPU idle while the next one is set up.
            policy_losses.append(policy_loss.detach())
            value_losses.append(value_loss.detach())
            entropies.append(entropy.detach())

            # Health checks (no effect on learning):
            with torch.no_grad():
                # How far this minibatch's policy has moved from the one that played.
                # (A low-noise estimate of the KL divergence; CleanRL's formula.)
                approx_kl_values.append(((ratio - 1) - log_ratio).mean())
                # Fraction of samples whose ratio went outside the clip range.
                clip_fractions.append(((ratio - 1).abs() > cfg.clip_coef).float().mean())

    # All the logged numbers in one GPU→CPU copy.
    averages = torch.stack([torch.stack(values).mean() for values in
                            (policy_losses, value_losses, entropies, approx_kl_values, clip_fractions)]).tolist()
    losses = {"policy_loss": averages[0], "value_loss": averages[1], "entropy": averages[2]}
    diagnostics = {"approx_kl": averages[3],
                   "clip_fraction": averages[4],
                   "explained_variance": explained_variance(buffer.values.reshape(-1), all_returns)}
    if use_upgo:
        losses["upgo_loss"] = torch.stack(upgo_losses).mean().item()
        # How optimistic UPGO is here: its mean advantage (GAE's is ~0), and
        # the share of decisions whose UPGO return differs from the GAE return.
        diagnostics["upgo_advantage_mean"] = all_upgo_advantages.mean().item()
        diagnostics["upgo_vs_gae_gap"] = (upgo_returns - returns).abs().mean().item()
    return losses, diagnostics


def explained_variance(predicted_values, returns):
    """How much of the spread in the actual returns the value head predicted.
    1 = perfect, 0 = no better than always predicting the average, < 0 = worse.
    Uses the values from when the rollout was played (before this update)."""
    returns_variance = returns.var()
    if returns_variance == 0:
        return float("nan")
    return (1 - (returns - predicted_values).var() / returns_variance).item()