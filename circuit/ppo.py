import numpy as np
import torch
import torch.nn as nn
from config import ACTION_LOW, ACTION_HIGH

ACTION_LOW = torch.tensor(ACTION_LOW)
ACTION_HIGH = torch.tensor(ACTION_HIGH)

# PPO Loss function
def calculate_ppo_loss(
        actor,
        critic,
        states,
        u,
        old_log_probs,
        advantages,
        returns,
        clip_eps=0.2,
        value_coef=0.5,
        entropy_coef=0.01
    ):

    distribution = actor.forward(states)
    y = torch.tanh(u)
    log_probs = distribution.log_prob(u).sum(dim=-1)

    tanh_correction = torch.log(
        1 - y.pow(2) + 1e-6
    ).sum(dim=-1)

    scale_correction = torch.log(
        (ACTION_HIGH - ACTION_LOW).to(y.device) / 2.0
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
        critic,
        steps=2048,
        device="cpu"
    ):

    buffer = {
        "states": [],
        "u": [],
        "rewards": [],
        "values": [],
        "next_values": [],
        "log_probs": [],
        "terminated": [],
        "truncated": [],
        "success": [],
        "episode_id": [],
    }

    state, info = env.reset()

    episode_id = 0

    for _ in range(steps):

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=device
        )

        if state_tensor.ndim == 1:
            state_tensor = state_tensor.unsqueeze(0)

        with torch.no_grad():
            action, log_prob, u = actor.get_action(
                state_tensor,
            )
            value = critic(state_tensor)

        next_state, reward, terminated, truncated, info = (
            env.step(action.detach().cpu().numpy())
        )

        next_tensor = torch.as_tensor(
            next_state,
            dtype=torch.float32,
            device=device
        )

        if next_tensor.ndim == 1:
            next_tensor = next_tensor.unsqueeze(0)

        with torch.no_grad():

            if terminated:
                next_value = 0.0

            else:
                next_value = critic(next_tensor).item()

        buffer["states"].append(state)
        buffer["u"].append(u.detach())
        buffer["rewards"].append(reward)
        buffer["values"].append(value.item())
        buffer["next_values"].append(next_value)
        buffer["log_probs"].append(log_prob.item())

        buffer["terminated"].append(terminated)
        buffer["truncated"].append(truncated)
        buffer["success"].append(info.get("success", False))
        buffer["episode_id"].append(episode_id)

        state = next_state

        if terminated or truncated:
            episode_id += 1
            state, info = env.reset()

    return buffer