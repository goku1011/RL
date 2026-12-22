
# visualize.py

import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt

import numpy as np
import torch
# import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from environment import GridWorldEnv
from network import ActorCritic


ACTIONS = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT"
}


def get_action_and_probs(agent, state, coordinates, device):

    state = torch.tensor(
        state,
        dtype=torch.float32,
        device=device
    )

    if state.ndim == 3:
        state = state.unsqueeze(0)

    with torch.no_grad():

        logits, value = agent(state, coordinates)

        probabilities = torch.softmax(
            logits, dim=-1
        )

        action = torch.argmax(
            probabilities, dim=-1
        )

    return (
        action.item(),
        probabilities.squeeze(0).cpu().numpy(),
        value.item()
    )


def visualize_episode(agent, env, device="cpu"):

    agent.eval()

    state, coordinates, info = env.reset()

    path = [env.agent_position]

    total_reward = 0

    # Grid colors
    cmap = ListedColormap([
        "white",       # Empty
        "royalblue",   # Agent
        "crimson",     # Pit
        "limegreen"    # Goal
    ])

    fig, ax = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    grid_ax = ax[0]
    policy_ax = ax[1]

    for step in range(env.max_steps):

        action, probs, value = get_action_and_probs(
            agent,
            state,
            coordinates,
            device
        )

        state, coordinates, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

        path.append(env.agent_position)

        # --------------------------
        # DRAW GRID
        # --------------------------

        grid = np.zeros(
            (env.grid_size, env.grid_size)
        )

        for r, c in env.pits:
            grid[r, c] = 2

        gr, gc = env.goal
        grid[gr, gc] = 3

        ar, ac = env.agent_position
        grid[ar, ac] = 1

        grid_ax.clear()

        grid_ax.imshow(
            grid,
            cmap=cmap,
            vmin=0,
            vmax=3
        )

        # Grid lines
        grid_ax.set_xticks(
            np.arange(-0.5, env.grid_size, 1)
        )

        grid_ax.set_yticks(
            np.arange(-0.5, env.grid_size, 1)
        )

        grid_ax.grid(
            color="black",
            linewidth=1
        )

        grid_ax.set_xticklabels([])
        grid_ax.set_yticklabels([])

        # Draw path
        rows = [p[0] for p in path]
        cols = [p[1] for p in path]

        grid_ax.plot(
            cols,
            rows,
            color="orange",
            linewidth=2,
            marker="o",
            markersize=4
        )

        grid_ax.set_title(
            f"Step: {step + 1} | "
            f"Action: {ACTIONS[action]}"
        )

        # --------------------------
        # DRAW POLICY
        # --------------------------

        policy_ax.clear()

        policy_ax.bar(
            ["UP", "DOWN", "LEFT", "RIGHT"],
            probs,
            color="steelblue"
        )

        policy_ax.set_ylim(0, 1)

        policy_ax.set_ylabel(
            "Action probability"
        )

        policy_ax.set_title(
            f"Policy | Value: {value:.2f}"
        )

        for i, probability in enumerate(probs):

            policy_ax.text(
                i,
                probability + 0.02,
                f"{probability:.2f}",
                ha="center"
            )

        plt.tight_layout()
        plt.pause(0.5)

        if terminated or truncated:
            break

    plt.ioff()

    print("\nEpisode completed")
    print("Total reward:", total_reward)
    print("Steps:", len(path) - 1)
    print("Success:", info["success"])

    plt.show()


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

    checkpoint = torch.load(
        "ppo_model.pth",
        map_location=device,
        weights_only=True
    )

    agent.load_state_dict(checkpoint)

    visualize_episode(
        agent,
        env,
        device
    )

