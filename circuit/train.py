import pygame
import math

from config import *
from environment.car import Car
from environment.track import Track


pygame.init()

screen = pygame.display.set_mode(
    (SCREEN_WIDTH, SCREEN_HEIGHT)
)

pygame.display.set_caption(
    "Car Driving Simulator - RL Project"
)

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 22)




# ---------------------------------
# CREATE TRACK
# ---------------------------------

track = Track(
    waypoints,
    road_width=100,
    point_spacing=5,
    samples_per_segment=50
)

print("Track centerline points:", len(track.centerline))
print("Track length:", sum(
    math.hypot(
        track.centerline[(i + 1) % len(track.centerline)][0] - p[0],
        track.centerline[(i + 1) % len(track.centerline)][1] - p[1]
    )
    for i, p in enumerate(track.centerline)
))


# ---------------------------------
# CREATE CAR
# ---------------------------------

car = Car()


def reset_car():

    start_position = track.centerline[0]

    start_heading = track.get_heading_at(0)

    car.reset(
        position=start_position,
        heading=start_heading
    )


reset_car()
