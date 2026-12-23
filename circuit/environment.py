import gymnasium as gym
import numpy as np

from gymnasium import spaces

class RacingEnv(gym.Env):

    def __init__(self):

        super().__init__()

        self.action_space = spaces.Box(
            low=np.array([-1, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32)
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(7,),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        # Reset track and car

        observation = self._get_observation()

        return observation, {}

    def step(self, action):

        steering = action[0]
        throttle = action[1]
        brake = action[2]

        # 1. Update physics
        # 2. Check collision
        # 3. Calculate progress
        # 4. Calculate reward
        # 5. Generate observation

        observation = self._get_observation()

        reward = 0.0

        terminated = False
        truncated = False

        info = {}

        return (
            observation,
            reward,
            terminated,
            truncated,
            info
        )

    def _get_observation(self):

        # Connect observation generator

        return np.zeros(7, dtype=np.float32)
