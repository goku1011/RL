import gymnasium as gym
import numpy as np
import math

from simulator.track import Track
from simulator.car import RLCar

from config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    TRACK_CENTER,
    TRACK_RADIUS_X,
    TRACK_RADIUS_Y,
    TRACK_WIDTH,
    MAX_SPEED,
    MAX_STEERING_ANGLE
)


from gymnasium import spaces

class RacingEnv(gym.Env):

    def __init__(self):

        super().__init__()

        self.action_space = spaces.Box(
            low=np.array([-1, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32)
        )

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(7,),
            dtype=np.float32
        )

        self.car = RLCar()
        self.rng = np.random.default_rng()

        self.dt = 1.0 / 60.0
        self.current_index = 0
        self.previous_index = 0
        self.total_progress = 0.0
        self.episode_steps = 0
        self.max_episode_steps = 3000
        self.previous_distance = 0.0
        self.lookahead_distance = 100.0
        self.direction = 1

        # Generate circuit only once
        self.generate_new_track()

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.rng = self.np_random
        # self.generate_new_track()

        self.direction = int(
            self.np_random.choice([-1, 1])
        )

        self.start_index = 0

        start_position = self.track.centerline[
            self.start_index
        ]

        start_heading = self.track.get_heading_at(
            self.start_index
        )

        if self.direction == -1:
            start_heading += np.pi

        start_heading = (
            start_heading + np.pi
        ) % (2 * np.pi) - np.pi

        self.car.reset(
            position=start_position,
            heading=start_heading
        )

        # Reset episode variables
        self.current_index = self.start_index
        self.previous_index = self.start_index

        self.total_progress = 0.0
        self.episode_steps = 0
        self.previous_distance = 0.0

        observation = self._get_observation()

        info = {
            "direction": self.direction,
            "track_points": len(self.track.centerline)
        }

        return observation, info

    def _find_nearest_index(self):

        car_position = np.array([
            self.car.x,
            self.car.y
        ])

        centerline = np.asarray(
            self.track.centerline
        )

        distances = np.linalg.norm(
            centerline - car_position,
            axis=1
        )

        return int(np.argmin(distances))

    def step(self, action):

        action = np.asarray(action, dtype=np.float32).reshape(-1)

        assert action.shape == (3,), (
            f"Expected action shape (3,), got {action.shape}"
        )

        self.episode_steps += 1

        # 1. Extract PPO actions
        steering = float(np.clip(action[0], -1, 1))
        throttle = float(np.clip(action[1], 0, 1))
        brake = float(np.clip(action[2], 0, 1))

        # 2. Update vehicle physics
        self.car.update(
            self.dt,
            steering,
            throttle,
            brake
        )

        # 3. Find nearest centerline waypoint
        current_index = self._find_nearest_index()

        n = len(self.track.centerline)

        # 4. Calculate direction-aware progress
        index_difference = current_index - self.previous_index

        # Handle crossing the start/finish point
        if index_difference > n / 2:
            index_difference -= n

        elif index_difference < -n / 2:
            index_difference += n

        progress = (
            index_difference
            * self.direction
            * self.track.point_spacing
        )

        self.total_progress += progress

        self.previous_index = current_index
        self.current_index = current_index

        # 5. Check collision
        on_track = self.track.is_on_track(
            (self.car.x, self.car.y)
        )

        # 6. Calculate reward
        reward = 0.0

        # Reward forward progress
        reward += progress * 0.1

        # Penalize excessive lateral deviation
        observation = self._get_observation()

        lateral_error = abs(observation[2])

        reward -= lateral_error * 0.02

        # Penalize heading error
        heading_error = abs(observation[1])

        reward -= heading_error * 0.02

        # 7. Episode termination
        terminated = False
        truncated = False

        if not on_track:

            reward -= 10.0
            terminated = True

        # Complete one lap
        track_length = (
            len(self.track.centerline)
            * self.track.point_spacing
        )

        if self.total_progress >= track_length:

            reward += 20.0
            terminated = True

        # Maximum episode duration
        if self.episode_steps >= self.max_episode_steps:

            truncated = True

        # 8. Generate observation
        observation = self._get_observation()

        info = {
            "progress": self.total_progress,
            "speed": self.car.speed,
            "on_track": on_track,
            "direction": self.direction,
            "lap_completed": self.total_progress >= track_length,
            "success": self.total_progress >= track_length
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    def _get_observation(self):

        n = len(self.track.centerline)

        index = self.current_index

        # Current centerline point
        current_point = np.array(
            self.track.centerline[index]
        )

        # Track heading in driving direction
        track_heading = self.track.get_heading_at(index)

        if self.direction == -1:
            track_heading += np.pi

        # Heading error
        heading_error = (
            self.car.heading - track_heading + np.pi
        ) % (2 * np.pi) - np.pi

        # Lateral displacement
        dx = self.car.x - current_point[0]
        dy = self.car.y - current_point[1]

        lateral_offset = (
            math.cos(track_heading) * dy
            - math.sin(track_heading) * dx
        )

        lateral_offset /= self.track.half_width

        # Lookahead waypoint
        lookahead_steps = max(
            1,
            int(self.lookahead_distance / self.track.point_spacing)
        )

        lookahead_index = (
            index + self.direction * lookahead_steps
        ) % n

        target = self.track.centerline[lookahead_index]

        # Angle to lookahead waypoint
        target_angle = math.atan2(
            target[1] - self.car.y,
            target[0] - self.car.x
        )

        lookahead_angle = (
            target_angle - self.car.heading + np.pi
        ) % (2 * np.pi) - np.pi

        # Normalize lookahead distance
        distance = math.hypot(
            target[0] - self.car.x,
            target[1] - self.car.y
        )

        normalized_distance = (
            distance / self.lookahead_distance
        )

        # Curvature ahead
        future_index = (
            index + self.direction * 2 * lookahead_steps
        ) % n

        future_heading = self.track.get_heading_at(
            future_index
        )

        if self.direction == -1:
            future_heading += np.pi

        curvature_angle = (
            future_heading - track_heading + np.pi
        ) % (2 * np.pi) - np.pi

        curvature = curvature_angle / np.pi

        # Normalize speed
        normalized_speed = self.car.speed / MAX_SPEED

        # Normalize steering
        normalized_steering = (
            self.car.steering_angle / MAX_STEERING_ANGLE
        )

        observation = np.array([

            normalized_speed,

            heading_error / np.pi,

            np.clip(lateral_offset, -2, 2) / 2,

            lookahead_angle / np.pi,

            np.clip(normalized_distance, 0, 2) / 2,

            curvature,

            normalized_steering

        ], dtype=np.float32)

        return observation

    def generate_waypoints(self, rng, num_points=None):

        if num_points is None:
            num_points = int(rng.integers(7, 11))

        cx, cy = TRACK_CENTER

        # Randomize overall track dimensions
        scale_x = rng.uniform(0.75, 1.05)
        scale_y = rng.uniform(0.75, 1.05)

        radius_x = TRACK_RADIUS_X * scale_x
        radius_y = TRACK_RADIUS_Y * scale_y

        # Generate evenly distributed angles
        angles = np.linspace(
            0,
            2 * math.pi,
            num_points,
            endpoint=False
        )

        # Small angular variation
        angles += rng.uniform(
            -0.08,
            0.08,
            num_points
        )

        angles.sort()

        # Randomize individual waypoint radii
        variations = rng.uniform(
            0.85,
            1.15,
            num_points
        )

        waypoints = []

        margin = 100

        for angle, variation in zip(angles, variations):

            x = cx + radius_x * variation * math.cos(angle)
            y = cy + radius_y * variation * math.sin(angle)

            # Keep inside screen
            x = np.clip(x, margin, SCREEN_WIDTH - margin)
            y = np.clip(y, margin, SCREEN_HEIGHT - margin)

            waypoints.append((float(x), float(y)))

        return waypoints

    def generate_new_track(self):

        waypoints = self.generate_waypoints(self.rng)

        self.track = Track(
            waypoints=waypoints,
            road_width=TRACK_WIDTH
        )