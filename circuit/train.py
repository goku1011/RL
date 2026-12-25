import pygame
import torch
import numpy as np

from config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    TRACK_WIDTH
)
from simulator.track import Track
from simulator.car import RLCar

from network import Actor, Critic
from simulator.environment import RacingEnv
from ppo import collect_rollout, calculate_gae, calculate_ppo_loss

# pygame.init()
# screen = pygame.display.set_mode(
#     (SCREEN_WIDTH, SCREEN_HEIGHT)
# )
# pygame.display.set_caption(
#     "Car Driving Simulator - RL Project"
# )
# clock = pygame.time.Clock()
# font = pygame.font.SysFont("Arial", 22)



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
    lr=3e-4
)

critic_optimizer = torch.optim.Adam(
    critic.parameters(),
    lr=1e-3
)


# Hyperparameters
TOTAL_ITERATIONS = 10
ROLLOUT_LAPS = 4
EPOCHS = 5
BATCH_SIZE = 128

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2


CIRCUITS_PER_ROLLOUT = 8
AVERAGE_POINTS_PER_LAP = 400
AVERAGE_STEPS_PER_POINT = 1.0

ROLLOUT_STEPS = int(
    CIRCUITS_PER_ROLLOUT
    * AVERAGE_POINTS_PER_LAP
    * AVERAGE_STEPS_PER_POINT
)

reward_history = []
success_history = []

for iteration in range(TOTAL_ITERATIONS):

    buffer = collect_rollout(
        env,
        actor,
        critic,
        steps=ROLLOUT_STEPS,
        device=device
    )

    success_count = sum(buffer["success"])
    terminated_count = sum(buffer["terminated"])
    truncated_count = sum(buffer["truncated"])
    episode_count = terminated_count + truncated_count
    success_rate = (
        100 * success_count / episode_count
        if episode_count > 0 else 0
    )

    average_reward = np.mean(buffer["rewards"])

    reward_history.append(average_reward)
    success_history.append(success_rate)

    print(
        f"Iteration {iteration} | "
        f"Average Reward: {average_reward:.2f} | "
        f"Success Rate: {success_rate:.1f}%"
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