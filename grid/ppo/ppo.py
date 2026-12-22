import torch
import numpy as np

def calculate_ppo_loss(
    agent,
    states,
    actions,
    old_log_probs,
    advantages,
    returns,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.01
):

    logits, values = agent(states)

    distribution = torch.distributions.Categorical(logits=logits)

    new_log_probs = distribution.log_prob(actions)

    entropy = distribution.entropy().mean()

    ratios = torch.exp(
        new_log_probs - old_log_probs
    )

    surr1 = ratios * advantages

    surr2 = torch.clamp(
        ratios,
        1 - clip_eps,
        1 + clip_eps
    ) * advantages

    actor_loss = -torch.min(
        surr1, surr2
    ).mean()

    critic_loss = (
        returns - values
    ).pow(2).mean()

    total_loss = (
        actor_loss
        + value_coef * critic_loss
        - entropy_coef * entropy
    )

    return total_loss, actor_loss, critic_loss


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


# Collect episodes
def collect_rollout(env,
        agent,
        steps=256,
        device="cpu"
    ):

    buffer = {
        "states": [],
        "actions": [],
        "rewards": [],
        "values": [],
        "next_values": [],
        "log_probs": [],
        "terminated": [],
        "truncated": [],
        "success": []
    }

    state, info = env.reset()

    for _ in range(steps):

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():
            action, log_prob, value = agent.get_action(
                state_tensor
            )

        next_state, reward, terminated, truncated, info = (
            env.step(action.item())
        )

        next_tensor = torch.as_tensor(
            next_state,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():

            if terminated:
                next_value = 0.0

            else:
                _, next_value_tensor = agent.forward(
                    next_tensor
                )

                next_value = next_value_tensor.item()

        buffer["states"].append(state)
        buffer["actions"].append(action.item())
        buffer["rewards"].append(reward)
        buffer["values"].append(value.item())
        buffer["next_values"].append(next_value)
        buffer["log_probs"].append(log_prob.item())
        buffer["terminated"].append(terminated)
        buffer["truncated"].append(truncated)
        buffer["success"].append(info["success"])

        state = next_state

        if terminated or truncated:
            state, info = env.reset()

    return buffer
