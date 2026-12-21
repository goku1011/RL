
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GridWorldEnv(gym.Env):

    def __init__(
        self,
        grid_size=5,
        max_steps=100
    ):

        super().__init__()

        self.grid_size = grid_size
        self.max_steps = max_steps

        # Fixed positions
        self.start = (0, 0)
        self.goal = (4, 4)

        self.pits = [
            (1, 1),
            (2, 3),
            (3, 1),
            (0, 3)
        ]

        # Four possible actions
        self.action_space = spaces.Discrete(4)

        # Observation: flattened grid
        self.observation_space = spaces.Box(
            low=0,
            high=3,
            shape=(grid_size * grid_size,),
            dtype=np.float32
        )

        # Action mapping
        self.action_to_direction = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }

        # Rewards
        self.goal_reward = 10.0
        self.pit_reward = -10.0
        self.step_reward = -0.1
        self.wall_reward = -0.5

        self.agent_position = None
        self.steps = 0
        self.episode_over = True

    # --------------------------------
    # RESET
    # --------------------------------

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.agent_position = self.start

        self.steps = 0
        self.episode_over = False

        observation = self._get_observation()

        info = {
            "position": self.agent_position
        }

        return observation, info

    # --------------------------------
    # STEP
    # --------------------------------

    def step(self, action):

        if self.episode_over:
            raise RuntimeError(
                "Episode finished. Call reset() first."
            )

        if not self.action_space.contains(action):
            raise ValueError("Invalid action")

        self.steps += 1

        # Current position
        row, col = self.agent_position

        # Movement direction
        dr, dc = self.action_to_direction[action]

        new_row = row + dr
        new_col = col + dc

        reward = self.step_reward

        # Check grid boundaries
        hit_wall = (
            new_row < 0 or
            new_row >= self.grid_size or
            new_col < 0 or
            new_col >= self.grid_size
        )

        if hit_wall:

            # Stay at current position
            reward = self.wall_reward

        else:

            # Update agent position
            self.agent_position = (
                new_row,
                new_col
            )

        # Check goal
        terminated = False

        if self.agent_position == self.goal:

            reward = self.goal_reward
            terminated = True

        # Check pit
        elif self.agent_position in self.pits:

            reward = self.pit_reward
            terminated = True

        # Check time limit
        truncated = (
            self.steps >= self.max_steps
            and not terminated
        )

        self.episode_over = terminated or truncated

        # Generate observation
        observation = self._get_observation()

        info = {
            "position": self.agent_position,
            "steps": self.steps,
            "hit_wall": hit_wall,
            "success": self.agent_position == self.goal
        }

        return (
            observation,
            reward,
            terminated,
            truncated,
            info
        )

    # --------------------------------
    # OBSERVATION
    # --------------------------------

    def _get_observation(self):

        grid = np.zeros(
            (self.grid_size, self.grid_size),
            dtype=np.float32
        )

        # Pits
        for row, col in self.pits:
            grid[row, col] = 2

        # Goal
        row, col = self.goal
        grid[row, col] = 3

        # Agent (overrides cell marker)
        row, col = self.agent_position
        grid[row, col] = 1

        return grid.flatten()

    # --------------------------------
    # RENDER
    # --------------------------------

    def render(self):

        grid = np.zeros(
            (self.grid_size, self.grid_size),
            dtype=int
        )

        for row, col in self.pits:
            grid[row, col] = 2

        row, col = self.goal
        grid[row, col] = 3

        row, col = self.agent_position
        grid[row, col] = 1

        symbols = {
            0: ".",
            1: "A",
            2: "P",
            3: "G"
        }

        print("\n")

        for row in grid:
            print(
                " ".join(symbols[x] for x in row)
            )

        print()
