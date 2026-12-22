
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
            0, pit_count
        )

        # Fixed positions
        self.start = (0, 0)
        self.goal = (grid_size - 1, grid_size - 1)

        self.pits = []

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=-1.0,
            high=3.0,
            shape=(2 + 4 + 25 + 4,),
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

        return observation, info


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


    def _get_observation(self):

        row, col = self.agent_position
        goal_row, goal_col = self.goal

        N = self.grid_size

        goal_relative = np.array([
            (goal_row - row) / N,
            (goal_col - col) / N
        ], dtype=np.float32)

        wall_distances = np.array([
            row / N,
            (N - 1 - row) / N,
            col / N,
            (N - 1 - col) / N
        ], dtype=np.float32)

        local = np.zeros((5, 5), dtype=np.float32)

        for i in range(-2, 3):
            for j in range(-2, 3):

                r = row + i
                c = col + j

                if not (0 <= r < N and 0 <= c < N):
                    local[i + 2, j + 2] = 3

                elif (r, c) in self.pits:
                    local[i + 2, j + 2] = 1

                elif (r, c) == self.goal:
                    local[i + 2, j + 2] = 2

        if self.pits:

            nearest_pit = min(
                self.pits,
                key=lambda p: abs(p[0] - row) +
                            abs(p[1] - col)
            )

            pit_relative = np.array([
                (nearest_pit[0] - row) / N,
                (nearest_pit[1] - col) / N,
                (abs(nearest_pit[0] - row) +
                abs(nearest_pit[1] - col)) / (2 * N),
                1.0
            ], dtype=np.float32)

        else:
            pit_relative = np.zeros(4, dtype=np.float32)

        observation = np.concatenate([
            goal_relative,
            wall_distances,
            local.flatten(),
            pit_relative
        ])

        return observation.astype(np.float32)