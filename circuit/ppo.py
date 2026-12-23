import numpy as np
import torch
import torch.nn as nn
from network import (
    ACTION_HIGH,
    ACTION_LOW
)

# PPO Loss function
def calculate_ppo_loss(
        actor,
        critic,
        states,
        actions,
        old_log_probs,
        advantages,
        returns,
        clip_eps=0.2,
        value_coef=0.5,
        entropy_coef=0.01
    ):

    distribution = actor.forward(states)
    y = torch.tanh(actions)
    log_probs = distribution.log_prob(actions).sum(dim=-1)

    tanh_correction = torch.log(
        1 - y.pow(2) + 1e-6
    ).sum(dim=-1)

    scale_correction = torch.log(
        (ACTION_HIGH - ACTION_LOW) / 2.0
    ).sum(dim=-1)

    log_probs = (
        log_probs
        - tanh_correction
        - scale_correction
    )

    entropy = distribution.entropy().sum(dim=-1).mean()

    values = critic(states).squeeze(-1)

    ratio = torch.exp(log_probs - old_log_probs)

    surr1 = ratio * advantages

    surr2 = torch.clamp(
            ratio,
            1 - clip_eps,
            1 + clip_eps
        ) * advantages

    actor_loss = -torch.min(
            surr1, surr2
        ).mean()

    critic_loss = nn.functional.mse_loss(
            values, returns
        )

    loss = (
            actor_loss
            + value_coef * critic_loss
            - entropy_coef * entropy
        )

    return loss, actor_loss, critic_loss


# Generalized Advantage Estimation
def calculate_gae(
        rewards,
        values,
        next_values,
        terminated,
        truncated,
        gamma,
        gae_lambda
    ):

    advantages = np.zeros(len(rewards), dtype=np.float32)

    gae = 0.0

    for t in reversed(range(len(rewards))):

        # Bootstrap unless genuinely terminated
        delta = (
            rewards[t]
            + gamma * next_values[t] * (1 - terminated[t])
            - values[t]
        )

        # Stop GAE recursion at either episode boundary
        episode_end = terminated[t] or truncated[t]

        gae = (
            delta
            + gamma * gae_lambda
            * (1 - episode_end)
            * gae
        )

        advantages[t] = gae

    returns = advantages + np.asarray(values)

    return advantages, returns


# Collect rollout episodes
def collect_rollout(
        env,
        actor,
        device="cpu"
    ):
    return
