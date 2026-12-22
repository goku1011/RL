
# evaluate.py

import numpy as np
import torch

from environment import GridWorldEnv
from network import ActorCritic


def select_action(agent, state, coordinates, device):

    state = torch.tensor(
        state,
        dtype=torch.float32,
        device=device
    )

    if state.ndim == 3:
        state = state.unsqueeze(0)

    coordinates = torch.tensor(
        coordinates,
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        logits, value = agent(state, coordinates)

        # Deterministic action
        action = torch.argmax(logits, dim=-1)

    return action.item()


def evaluate(
    agent,
    env,
    episodes=100,
    device="cpu"
):

    agent.eval()

    rewards = []
    episode_lengths = []

    successes = 0
    pit_falls = 0
    timeouts = 0

    for episode in range(episodes):

        state, coordinates, info = env.reset()

        total_reward = 0
        steps = 0

        while True:

            action = select_action(
                agent,
                state,
                coordinates,
                device
            )

            state, coordinates, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward
            steps += 1

            if terminated or truncated:

                if info["success"]:
                    successes += 1

                elif terminated:
                    pit_falls += 1

                elif truncated:
                    timeouts += 1

                break

        rewards.append(total_reward)
        episode_lengths.append(steps)

    # Calculate statistics
    success_rate = successes / episodes * 100
    pit_rate = pit_falls / episodes * 100
    timeout_rate = timeouts / episodes * 100

    avg_reward = np.mean(rewards)
    avg_steps = np.mean(episode_lengths)

    print("\n========== PPO EVALUATION ==========")

    print(f"Episodes       : {episodes}")
    print(f"Success rate   : {success_rate:.2f}%")
    print(f"Pit rate       : {pit_rate:.2f}%")
    print(f"Timeout rate   : {timeout_rate:.2f}%")

    print(f"Average reward : {avg_reward:.2f}")
    print(f"Average steps  : {avg_steps:.2f}")

    print("====================================\n")

    agent.train()

    return {
        "success_rate": success_rate,
        "pit_rate": pit_rate,
        "timeout_rate": timeout_rate,
        "avg_reward": avg_reward,
        "avg_steps": avg_steps,
        "rewards": rewards,
        "episode_lengths": episode_lengths
    }


# ---------------------------------
# MAIN
# ---------------------------------

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    env = GridWorldEnv(
        grid_size=10,
        max_steps=512,
        randomize=True,
        pit_count=7
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = ActorCritic(
        action_dim=action_dim,
        in_channels=5
    ).to(device)


    # Load trained model
    checkpoint = torch.load(
        "ppo_model.pth",
        map_location=device,
        weights_only=True
    )

    agent.load_state_dict(checkpoint)

    results = evaluate(
        agent,
        env,
        episodes=100,
        device=device
    )

