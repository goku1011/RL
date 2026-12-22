
import numpy as np
import gymnasium as gym
from gymnasium import spaces

GAMMA = 0.99
SHAPING_FACTOR = 0.3

class GridWorldEnv(gym.Env):

    def __init__(
        self,
        grid_size=5,
        max_steps=256,
        randomize=True,
        pit_count=1
    ):

        super().__init__()

        self.grid_size = grid_size
        self.max_steps = max_steps

        self.randomize = randomize
        self.pit_count = self.np_random.integers(
            0, pit_count+1
        )

        # Fixed positions
        self.start = (0, 0)
        self.goal = (grid_size - 1, grid_size - 1)

        self.pits = []

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(5, self.grid_size, self.grid_size),
            dtype=np.float32
        )

        self.action_to_direction = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1)
        }

        self.goal_reward = 10.0
        self.pit_reward = -10.0
        self.step_reward = -0.1
        self.wall_reward = -0.5

        self.agent_position = None
        self.steps = 0
        self.episode_over = True


    def get_coordinates(self):

        N = self.grid_size

        row, col = self.agent_position
        goal_row, goal_col = self.goal

        denominator = max(N - 1, 1)

        coordinates = np.array([

            row / denominator,
            col / denominator,

            goal_row / denominator,
            goal_col / denominator

        ], dtype=np.float32)

        return coordinates


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if self.randomize:
            self.start = (
                self.np_random.integers(0, self.grid_size),
                self.np_random.integers(0, self.grid_size)
            )

            while True:

                goal = (
                    self.np_random.integers(0, self.grid_size),
                    self.np_random.integers(0, self.grid_size)
                )

                if goal != self.start:
                    self.goal = goal
                    break

            available_cells = [
                (r, c)
                for r in range(self.grid_size)
                for c in range(self.grid_size)
                if (r, c) != self.start
                and (r, c) != self.goal
            ]

            count = min(
                self.pit_count,
                len(available_cells)
            )

            indices = self.np_random.choice(
                len(available_cells),
                size=count,
                replace=False
            )

            self.pits = [
                available_cells[i]
                for i in indices
            ]

        else:

            self.start = (0, 0)
            self.goal = (
                self.grid_size - 1,
                self.grid_size - 1
            )

            self.pits = [
                (1, 1),
                (2, 3),
                (3, 1),
                (0, 3)
            ]
        
        self.agent_position = self.start

        self.steps = 0
        self.episode_over = False

        observation = self._get_observation()

        info = {
            "position": self.agent_position,
            "start": self.start,
            "goal": self.goal,
            "pits": self.pits
        }

        coordinates = self.get_coordinates()

        return observation, coordinates, info


    def distance_to_goal(self, position):

        return (
            abs(position[0] - self.goal[0]) +
            abs(position[1] - self.goal[1])
        )


    def step(self, action):

        if self.episode_over:
            raise RuntimeError(
                "Episode finished. Call reset() first."
            )

        if not self.action_space.contains(action):
            raise ValueError("Invalid action")

        self.steps += 1

        row, col = self.agent_position

        old_distance = self.distance_to_goal((row, col))

        dr, dc = self.action_to_direction[action]

        new_row = row + dr
        new_col = col + dc

        hit_wall = (
            new_row < 0 or
            new_row >= self.grid_size or
            new_col < 0 or
            new_col >= self.grid_size
        )

        if hit_wall:
            self.agent_position = (row, col)
        else:
            self.agent_position = (
                new_row,
                new_col
            )
        
        new_distance = self.distance_to_goal(self.agent_position)
        shaping_reward = SHAPING_FACTOR *(
            GAMMA * (-new_distance) - (-old_distance)
        )

        reward = self.step_reward + shaping_reward

        if hit_wall:
            reward = self.wall_reward

        terminated = False

        if self.agent_position == self.goal:
            reward = self.goal_reward
            terminated = True
        elif self.agent_position in self.pits:
            reward = self.pit_reward
            terminated = True

        truncated = (
            self.steps >= self.max_steps
            and not terminated
        )

        self.episode_over = terminated or truncated

        observation = self._get_observation()
        coordinates = self.get_coordinates()

        info = {
            "position": self.agent_position,
            "steps": self.steps,
            "hit_wall": hit_wall,
            "success": self.agent_position == self.goal
        }

        return (
            observation,
            coordinates,
            reward,
            terminated,
            truncated,
            info
        )


    
    def _get_observation(self):

        N = self.grid_size

        observation = np.zeros(
            (5, N, N),
            dtype=np.float32
        )

        row, col = self.agent_position
        observation[0, row, col] = 1.0

        goal_row, goal_col = self.goal
        observation[1, goal_row, goal_col] = 1.0

        for pit_row, pit_col in self.pits:
            observation[2, pit_row, pit_col] = 1.0

        for r in range(N):
            for c in range(N):

                observation[3, r, c] = r / max(N - 1, 1)

                observation[4, r, c] = c / max(N - 1, 1)

        return observation
