import pygame
import torch
import numpy as np

from network import Actor, Critic
from simulator.environment import RacingEnv
from ppo import collect_rollout, calculate_gae, calculate_ppo_loss


if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# Reproducible random generator
rng = __import__("numpy").random.default_rng()

env = RacingEnv()
action_dim = env.action_space.shape[-1]
state_dim = env.observation_space.shape[0]


actor = Actor(
    state_dim=state_dim,
    action_dim=action_dim
).to(device)

critic = Critic(
    state_dim=state_dim,
).to(device)

actor_optimizer = torch.optim.Adam(
    actor.parameters(),
    lr=2e-4
)

critic_optimizer = torch.optim.Adam(
    critic.parameters(),
    lr=1e-3
)


# Hyperparameters
TOTAL_ITERATIONS = 800
EPOCHS = 4
BATCH_SIZE = 256

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2


CIRCUITS_PER_ROLLOUT = 4
AVERAGE_POINTS_PER_LAP = 256
AVERAGE_STEPS_PER_POINT = 1.0

ROLLOUT_STEPS = int(
    CIRCUITS_PER_ROLLOUT
    * AVERAGE_POINTS_PER_LAP
    * AVERAGE_STEPS_PER_POINT
)

iterations = []
mean_rewards = []
for iteration in range(TOTAL_ITERATIONS):

    buffer = collect_rollout(
        env,
        actor,
        critic,
        steps=ROLLOUT_STEPS,
        device=device
    )

    average_reward = np.mean(buffer["rewards"])
    # Collect training data
    iterations.append(iteration)
    mean_rewards.append(average_reward)

    print(
        f"Iteration: {iteration} | "
        f"Mean reward: {average_reward:.6f}"
    )

    advantages, returns = calculate_gae(
        buffer["rewards"],
        buffer["values"],
        buffer["next_values"],
        buffer["terminated"],
        buffer["truncated"],
        GAMMA,
        GAE_LAMBDA
    )

    states = torch.tensor(
        np.array(buffer["states"]),
        dtype=torch.float32,
        device=device
    )

    u = torch.stack(
        buffer["u"]
    ).to(device=device, dtype=torch.float32)

    old_log_probs = torch.tensor(
        buffer["log_probs"],
        dtype=torch.float32,
        device=device
    )

    advantages = torch.tensor(
        advantages, dtype=torch.float32,
        device=device
    )

    returns = torch.tensor(
        returns, dtype=torch.float32,
        device=device
    )

    advantages = (
        advantages - advantages.mean()
    ) / (advantages.std() + 1e-8)

    n = len(states)

    for epoch in range(EPOCHS):

        indices = torch.randperm(n, device=device)

        for start in range(0, n, BATCH_SIZE):

            batch_idx = indices[
                start:start + BATCH_SIZE
            ]

            loss, actor_loss, critic_loss = (
                calculate_ppo_loss(
                    actor,
                    critic,
                    states[batch_idx],
                    u[batch_idx],
                    old_log_probs[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    CLIP_EPS
                )
            )

            actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                actor.parameters(), 0.5
            )
            actor_optimizer.step()

            critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                critic.parameters(), 0.5
            )
            critic_optimizer.step()


torch.save(
    {
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
    },
    "ppo_model.pth"
)

print("Model saved successfully!")




# Plotting rewards vs iterations
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

plt.plot(
    iterations,
    mean_rewards,
    color="blue",
    linewidth=1.5,
    label="Mean Reward"
)

plt.xlabel("Iteration")
plt.ylabel("Mean Reward")
plt.title("PPO Training Reward")
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig("ppo_mean_reward.png", dpi=300)
plt.close()

print("Training reward graph saved as ppo_mean_reward.png!")