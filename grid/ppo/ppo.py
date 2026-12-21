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
    terminated,
    last_value,
    gamma=0.99,
    lam=0.95
):

    advantages = np.zeros(len(rewards))
    gae = 0.0

    for t in reversed(range(len(rewards))):

        if t == len(rewards) - 1:
            next_value = last_value
            next_nonterminal = 1.0 - terminated[t]
        else:
            next_value = values[t + 1]
            next_nonterminal = 1.0 - terminated[t]

        delta = (
            rewards[t]
            + gamma * next_value * next_nonterminal
            - values[t]
        )

        gae = (
            delta
            + gamma * lam * next_nonterminal * gae
        )

        advantages[t] = gae

    returns = advantages + values

    return advantages, returns

