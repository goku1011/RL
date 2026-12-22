from environment import GridWorldEnv
from network import ActorCritic
from ppo import calculate_ppo_loss, calculate_gae, collect_rollout
import numpy as np

import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# Hyperparameters
TOTAL_ITERATIONS = 150
ROLLOUT_STEPS = 2048
EPOCHS = 4
BATCH_SIZE = 64

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2


env = GridWorldEnv(
    grid_size=10,
    max_steps=512,
    randomize=True,
    pit_count=10
)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

agent = ActorCritic(
    action_dim=action_dim,
    in_channels=5
).to(device)

optimizer = torch.optim.Adam(
    agent.parameters(),
    lr=3e-4
)


print("Selected device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))



for iteration in range(TOTAL_ITERATIONS):

    buffer = collect_rollout(
        env,
        agent,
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


    print(
        f"Iteration {iteration} | "
        f"Episodes: {episode_count} | "
        f"Success: {success_count} ({success_rate:.1f}%) | "
        f"Terminated: {terminated_count} | "
        f"Truncated: {truncated_count}"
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

    coordinates = torch.tensor(
        np.array(buffer["coordinates"]),
        dtype=torch.float32,
        device=device
    )

    actions = torch.tensor(
        buffer["actions"],
        dtype=torch.long,
        device=device
    )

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
                    agent,
                    states[batch_idx],
                    coordinates[batch_idx],
                    actions[batch_idx],
                    old_log_probs[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    CLIP_EPS
                )
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                agent.parameters(), 0.5
            )

            optimizer.step()

    # print(
    #     f"Iteration {iteration} | "
    #     f"Loss: {loss.item():.4f}"
    # )

torch.save(
    {
        key: value.cpu()
        for key, value in agent.state_dict().items()
    },
    "ppo_model.pth"
)
print("Model saved successfully!")