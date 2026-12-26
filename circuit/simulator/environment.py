import gymnasium as gym
import numpy as np
import math

from simulator.track import Track
from simulator.car import RLCar

from config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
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
            shape=(10,),
            dtype=np.float32
        )

        self.car = RLCar()
        self.rng = np.random.default_rng()

        self.dt = 1.0 / 60.0
        self.current_index = 0
        self.previous_index = 0
        self.total_progress = 0.0
        self.previous_track_progress = 0.0
        self.track_progress = 0.0

        self.episode_steps = 0
        self.max_episode_steps = 3000
        self.previous_distance = 0.0
        self.lookahead_distance = 100.0

        # Introduce obstacles
        self.num_obstacles = 0
        self.obstacles = []
        self.obstacle_radius = 15.0
        self.obstacle_min_spacing = 200.0

    def _get_track_heading(self, index):

        heading = self.track.get_heading_at(index)
        return (heading + np.pi) % (2 * np.pi) - np.pi

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.rng = self.np_random
        self.generate_new_track()

        self.num_obstacles = int(
            self.rng.choice([0, 1, 2])
        )
        self.generate_obstacles()

        self.start_index = 0

        start_position = self.track.centerline[
            self.start_index
        ]

        start_heading = self.track.get_heading_at(self.start_index)

        start_heading = (
            start_heading + np.pi
        ) % (2 * np.pi) - np.pi

        self.car.reset(
            position=start_position,
            heading=start_heading
        )

        # Initialize continuous progress tracking
        self.current_index = 0
        self.previous_index = 0

        self.total_progress = 0.0

        self.episode_steps = 0

        self.previous_track_progress = 0.0
        self.track_progress = 0.0

        initial_progress, _, initial_segment, _ = (
            self.track.project_position(
                (self.car.x, self.car.y),
                previous_segment=None
            )
        )

        self.previous_track_progress = initial_progress
        self.track_progress = initial_progress

        self.current_index = initial_segment
        self.previous_index = initial_segment

        observation = self._get_observation()

        info = {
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

        # 3. Project car onto track centerline
        current_progress, lateral_error, current_index, _ = (
            self.track.project_position(
                (self.car.x, self.car.y),
                previous_segment=self.previous_index,
                search_window=15
            )
        )

        progress = (
            current_progress - self.previous_track_progress
        )

        # Reject implausible progress jumps
        max_progress_per_step = MAX_SPEED * self.dt * 2.0

        progress = np.clip(
            progress,
            -max_progress_per_step,
            max_progress_per_step
        )

        # Accumulate progress
        self.total_progress += progress

        # Store ACTUAL projected position, not clipped progress
        self.previous_track_progress = current_progress
        self.track_progress = current_progress

        # Update segment index
        self.previous_index = current_index
        self.current_index = current_index

        # 4. Check collision
        on_track = self.track.is_on_track(
            (self.car.x, self.car.y)
        )
        obstacle_collision = self.check_obstacle_collision()

        # 5. Calculate reward
        reward = 0.0

        # Reward forward progress
        reward += progress * 0.1

        observation = self._get_observation()

        # Penalize excessive lateral deviation, dynamic threshold with obstacle
        lateral_error = abs(observation[2])
        reward -= 0.15 * lateral_error

        # Penalize heading error
        heading_error = abs(observation[1])
        reward -= 0.10 * heading_error

        # Simultaneous throttle and braking
        reward -= 0.05 * min(throttle, brake)

        # Penalize excessive steering
        normalized_steering = abs(observation[6])
        reward -= 0.01 * abs(normalized_steering)

        reward += self.calculate_obstacle_avoidance_reward(
            observation
        )
        reward += self.calculate_obstacle_speed_reward(
            observation
        )

        # 6. Episode termination
        terminated = False
        truncated = False

        if not on_track:
            reward -= 10.0
            terminated = True

        if obstacle_collision:
            reward -= 20.0
            terminated = True

        # Complete one lap
        track_length = self.track.track_length

        if self.total_progress >= track_length:

            reward += 20.0
            terminated = True

        # Maximum episode duration
        if self.episode_steps >= self.max_episode_steps:

            truncated = True

        info = {
            "progress": self.total_progress,
            "speed": self.car.speed,
            "on_track": on_track,
            "obstacle_collision": obstacle_collision,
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
        track_heading = self._get_track_heading(index)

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
            index + lookahead_steps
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
            index + 2 * lookahead_steps
        ) % n

        future_heading = self._get_track_heading(future_index)

        curvature_angle = (
            future_heading - track_heading + np.pi
        ) % (2 * np.pi) - np.pi

        normalized_curvature = curvature_angle / np.pi

        # Normalize speed
        normalized_speed = self.car.speed / MAX_SPEED

        # Normalize steering
        normalized_steering = (
            self.car.steering_angle / MAX_STEERING_ANGLE
        )

        obstacle_distance, obstacle_angle, obstacle_lateral = (
            self.get_nearest_obstacle()
        )

        observation = np.array([

            normalized_speed,

            heading_error / np.pi,

            np.clip(lateral_offset, -2, 2) / 2,

            lookahead_angle / np.pi,

            np.clip(normalized_distance, 0, 2) / 2,

            normalized_curvature,

            normalized_steering,

            obstacle_distance,

            obstacle_angle,

            obstacle_lateral

        ], dtype=np.float32)

        return observation
    
    def generate_waypoints(self, rng, num_points=None):

        if num_points is None:
            num_points = int(rng.integers(25, 40))

        num_points = max(5, num_points)

        margin = 150

        min_segment_length = 80
        max_segment_length = 160

        min_radius = TRACK_WIDTH * 2
        max_radius = TRACK_WIDTH * 4

        x = rng.uniform(margin, SCREEN_WIDTH - margin)
        y = rng.uniform(margin, SCREEN_HEIGHT - margin)

        heading = rng.uniform(-0.3, 0.3)

        waypoints = [(float(x), float(y))]

        segment_types = []

        while len(segment_types) < num_points - 1:
            segment_type = rng.choice([
                "straight",
                "left",
                "left",
                "right",
                "right"
            ])

            segment_types.append(segment_type)

        for segment_type in segment_types:

            distance = rng.uniform(
                min_segment_length,
                max_segment_length
            )

            if segment_type == "straight":

                steps = max(2, int(distance / 30))

                for _ in range(steps):

                    step = distance / steps

                    x += math.cos(heading) * step
                    y += math.sin(heading) * step

                    waypoints.append((float(x), float(y)))

            else:

                radius = rng.uniform(min_radius, max_radius)

                direction = 1 if segment_type == "left" else -1

                turn_angle = rng.uniform(
                    math.radians(30),
                    math.radians(75)
                )

                arc_length = radius * turn_angle

                steps = max(3, int(arc_length / 20))

                step_angle = direction * turn_angle / steps

                for _ in range(steps):

                    next_heading = heading + step_angle

                    x += direction * radius * (
                        math.sin(next_heading) - math.sin(heading)
                    )

                    y += direction * radius * (
                        -math.cos(next_heading) + math.cos(heading)
                    )

                    heading = next_heading

                    waypoints.append((float(x), float(y)))

            # Stop if approaching screen boundaries,
            # but only after generating at least 5 waypoints.
            if (
                len(waypoints) >= 5
                and not (
                    2 * margin <= x <= SCREEN_WIDTH - 2 * margin
                    and 2 * margin <= y <= SCREEN_HEIGHT - 2 * margin
                )
            ):
                break

        return waypoints

    def generate_new_track(self):

        waypoints = self.generate_waypoints(self.rng)

        self.track = Track(
            waypoints=waypoints,
            road_width=TRACK_WIDTH
        )




    # Adding Obstacles
    def generate_obstacles(self):

        self.obstacles = []

        n = len(self.track.centerline)

        selected_indices = []

        attempts = 0
        max_attempts = 5

        while (
            len(selected_indices) < self.num_obstacles
            and attempts < max_attempts
        ):

            attempts += 1

            index = int(
                self.rng.integers(0, n)
            )

            # Avoid placing obstacles near the starting position
            if index < 30:
                continue

            # Check spacing between obstacles
            valid = True

            for previous_index in selected_indices:

                distance = abs(index - previous_index)

                distance = min(distance, n - distance)

                physical_distance = (
                    distance * self.track.point_spacing
                )

                if physical_distance < self.obstacle_min_spacing:

                    valid = False
                    break

            if not valid:
                continue

            selected_indices.append(index)

            # Centerline position
            center = np.array(
                self.track.centerline[index],
                dtype=np.float32
            )

            # Track heading
            heading = self.track.get_heading_at(index)

            # Random lateral displacement
            lateral_offset = self.rng.uniform(
                -self.track.half_width * 0.45,
                self.track.half_width * 0.45
            )

            # Perpendicular direction
            perpendicular = np.array([
                -math.sin(heading),
                math.cos(heading)
            ])

            position = (
                center + perpendicular * lateral_offset
            )

            self.obstacles.append({

                "position": position,
                "radius": self.obstacle_radius,
                "index": index
            })

    def check_obstacle_collision(self):

        car_position = np.array([
            self.car.x,
            self.car.y
        ])

        for obstacle in self.obstacles:

            obstacle_position = obstacle["position"]

            distance = np.linalg.norm(
                car_position - obstacle_position
            )

            collision_distance = (
                obstacle["radius"] + self.car.radius
            )

            if distance < collision_distance:

                return True

        return False

    def calculate_obstacle_avoidance_reward(self, observation):

        obstacle_distance = observation[7]
        obstacle_lateral = observation[9]

        car_lateral = observation[2]

        # Only activate when obstacle is relatively close
        detection_distance = 0.3

        if obstacle_distance > detection_distance:
            return 0.0

        # Distance between car and obstacle laterally
        lateral_separation = abs(
            car_lateral - obstacle_lateral
        )

        # Desired lateral separation
        safe_distance = 0.5

        penalty = max(
            0.0,
            safe_distance - lateral_separation
        )

        # Stronger penalty as obstacle approaches
        proximity = 1.0 - (
            obstacle_distance / detection_distance
        )

        return -5.0 * penalty * proximity


    def calculate_obstacle_speed_reward(self, observation):

        speed = observation[0]  # Normalized speed
        obstacle_distance = observation[7]

        # Only penalize speed when obstacle is approaching
        detection_distance = 0.3

        if obstacle_distance >= detection_distance:
            return 0.0

        # Target speed decreases as obstacle gets closer
        target_speed = 0.35 + (
            0.65 * obstacle_distance / detection_distance
        )

        speed_error = max(
            0.0,
            speed - target_speed
        )

        return -2.0 * speed_error**2

    def get_nearest_obstacle(self):

        car_position = np.array([
            self.car.x,
            self.car.y
        ])

        nearest_distance = float("inf")
        nearest_obstacle = None

        for obstacle in self.obstacles:

            position = obstacle["position"]

            distance = np.linalg.norm(
                position - car_position
            )

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_obstacle = obstacle

        if nearest_obstacle is None:

            return 1.0, 0.0, 0.0

        obstacle_position = nearest_obstacle["position"]

        dx = obstacle_position[0] - self.car.x
        dy = obstacle_position[1] - self.car.y

        # Relative angle
        angle = math.atan2(dy, dx) - self.car.heading

        angle = (
            angle + np.pi
        ) % (2 * np.pi) - np.pi

        # Distance normalization
        normalized_distance = np.clip(
            nearest_distance / 300.0,
            0.0,
            1.0
        )

        # Project obstacle onto the track centerline
        _, _, obstacle_index, _ = self.track.project_position(
            obstacle_position,
            previous_segment=None,
            search_window=None
        )

        # Get track point nearest to obstacle
        obstacle_track_point = np.array(
            self.track.centerline[obstacle_index]
        )

        # Get track heading at obstacle location
        obstacle_track_heading = self._get_track_heading(
            obstacle_index
        )

        # Calculate obstacle displacement from local centerline
        obstacle_dx = (
            obstacle_position[0] - obstacle_track_point[0]
        )

        obstacle_dy = (
            obstacle_position[1] - obstacle_track_point[1]
        )

        # Lateral offset relative to local track heading
        lateral_position = (
            math.cos(obstacle_track_heading) * obstacle_dy
            - math.sin(obstacle_track_heading) * obstacle_dx
        )

        normalized_lateral = np.clip(
            lateral_position / self.track.half_width,
            -1.0,
            1.0
        )

        return (
            normalized_distance,
            angle / np.pi,
            normalized_lateral
        )