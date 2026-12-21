from environment import GridWorldEnv
from network import ActorCritic
from ppo import calculate_ppo_loss, calculate_gae
import torch
import numpy as np

env = GridWorldEnv(
    grid_size=10,
    max_steps=256
)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

agent = ActorCritic(
    state_dim=state_dim,
    action_dim=action_dim
)

optimizer = torch.optim.Adam(
    agent.parameters(),
    lr=3e-4
)

# Hyperparameters
TOTAL_ITERATIONS = 100
ROLLOUT_STEPS = 256
EPOCHS = 4
BATCH_SIZE = 64

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2



def collect_rollout(env, agent, steps=256):

    buffer = {
        "states": [],
        "actions": [],
        "rewards": [],
        "values": [],
        "log_probs": [],
        "terminated": [],
        "truncated": []
    }

    state, info = env.reset()

    for _ in range(steps):

        state_tensor = torch.tensor(
            state, dtype=torch.float32
        )

        with torch.no_grad():
            action, log_prob, value = agent.get_action(
                state_tensor
            )

        next_state, reward, terminated, truncated, info = (
            env.step(action.item())
        )

        buffer["states"].append(state)
        buffer["actions"].append(action.item())
        buffer["rewards"].append(reward)
        buffer["values"].append(value.item())
        buffer["log_probs"].append(log_prob.item())
        buffer["terminated"].append(terminated)
        buffer["truncated"].append(truncated)

        state = next_state

        if terminated or truncated:
            state, info = env.reset()

    with torch.no_grad():
        _, last_value = agent.forward(
            torch.tensor(state, dtype=torch.float32)
        )

    buffer["last_value"] = last_value.item()

    return buffer




for iteration in range(TOTAL_ITERATIONS):

    buffer = collect_rollout(
        env, agent, ROLLOUT_STEPS
    )

    advantages, returns = calculate_gae(
        buffer["rewards"],
        buffer["values"],
        buffer["terminated"],
        buffer["last_value"],
        GAMMA,
        GAE_LAMBDA
    )

    states = torch.tensor(
        np.array(buffer["states"]),
        dtype=torch.float32
    )

    actions = torch.tensor(
        buffer["actions"],
        dtype=torch.long
    )

    old_log_probs = torch.tensor(
        buffer["log_probs"],
        dtype=torch.float32
    )

    advantages = torch.tensor(
        advantages, dtype=torch.float32
    )

    returns = torch.tensor(
        returns, dtype=torch.float32
    )

    advantages = (
        advantages - advantages.mean()
    ) / (advantages.std() + 1e-8)

    n = len(states)

    for epoch in range(EPOCHS):

        indices = torch.randperm(n)

        for start in range(0, n, BATCH_SIZE):

            batch_idx = indices[
                start:start + BATCH_SIZE
            ]

            loss, actor_loss, critic_loss = (
                calculate_ppo_loss(
                    agent,
                    states[batch_idx],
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

    print(
        f"Iteration {iteration} | "
        f"Loss: {loss.item():.4f}"
    )

torch.save(
    agent.state_dict(),
    "ppo_model.pth"
)
print("Model saved successfully!")