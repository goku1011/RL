import pygame
import math

from config import *


class Car:

    def __init__(self):
        self.reset()

    def reset(self, position=None, heading=None):

        if position is None:
            self.x = TRACK_CENTER[0]
            self.y = TRACK_CENTER[1] - TRACK_RADIUS_Y
        else:
            self.x = float(position[0])
            self.y = float(position[1])

        self.heading = (
            0.0 if heading is None else heading
        )

        self.speed = 0.0
        self.steering_angle = 0.0
        self.acceleration = 0.0
        self.radius = WHEELBASE

    def update(self, dt, keys):
        return

    def draw(self, screen):

        car_surface = pygame.Surface(
            (CAR_LENGTH, CAR_WIDTH),
            pygame.SRCALPHA
        )

        pygame.draw.rect(
            car_surface,
            (220, 30, 30),
            (0, 0, CAR_LENGTH, CAR_WIDTH),
            border_radius=4
        )

        pygame.draw.rect(
            car_surface,
            (40, 40, 70),
            (CAR_LENGTH - 11, 2, 7, CAR_WIDTH - 4)
        )

        rotated = pygame.transform.rotate(
            car_surface,
            -math.degrees(self.heading)
        )

        rect = rotated.get_rect(
            center=(self.x, self.y)
        )

        screen.blit(rotated, rect)

    def get_heading_degrees(self):

        return math.degrees(self.heading) % 360


class RLCar(Car):
    def update(self, dt, steering, throttle, brake):

        # Clamp actions
        steering = max(-1.0, min(1.0, steering))
        throttle = max(0.0, min(1.0, throttle))
        brake = max(0.0, min(1.0, brake))

        # Steering
        target_steering = steering * MAX_STEERING_ANGLE

        max_steering_change = STEERING_SPEED * dt

        steering_difference = (
            target_steering - self.steering_angle
        )

        steering_difference = max(
            -max_steering_change,
            min(max_steering_change, steering_difference)
        )

        self.steering_angle += steering_difference

        # Acceleration and braking
        self.speed += (
            throttle * ACCELERATION
            - brake * BRAKING
        ) * dt

        self.speed = max(
            0.0,
            min(MAX_SPEED, self.speed)
        )

        # Vehicle movement
        yaw_rate = (
            self.speed / WHEELBASE
        ) * math.tan(self.steering_angle)

        self.heading += yaw_rate * dt
        self.heading = (
            self.heading + math.pi
        ) % (2 * math.pi) - math.pi

        self.x += (
            self.speed * math.cos(self.heading) * dt
        )

        self.y += (
            self.speed * math.sin(self.heading) * dt
        )


class ManualCar(Car):
    def update(self, dt, keys):
        
        # ACCELERATION
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            self.speed += ACCELERATION * dt

        # BRAKING
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            self.speed -= BRAKING * dt

        self.speed = max(
            0,
            min(MAX_SPEED, self.speed)
        )

        # STEERING
        steering_input = 0

        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            steering_input = -1

        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            steering_input = 1

        self.steering_angle = (
            steering_input * MAX_STEERING_ANGLE
        )

        # VEHICLE MOVEMENT
        yaw_rate = (
            self.speed / WHEELBASE
        ) * math.tan(self.steering_angle)

        self.heading += yaw_rate * dt

        # POSITION
        self.x += (
            self.speed * math.cos(self.heading) * dt
        )

        self.y += (
            self.speed * math.sin(self.heading) * dt
        )
    
