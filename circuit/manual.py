import pygame
import math

from config import *
from simulator import car, track
from simulator.environment import RacingEnv


pygame.init()

screen = pygame.display.set_mode(
    (SCREEN_WIDTH, SCREEN_HEIGHT),
    pygame.RESIZABLE
)

pygame.display.set_caption(
    "Car Driving Simulator - RL Project"
)

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 22)


env = RacingEnv()
waypoints = env.generate_waypoints(np.random.default_rng())

# ---------------------------------
# CREATE TRACK
# ---------------------------------

track = track.Track(
    waypoints,
    road_width=120,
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

car = car.ManualCar()


def reset_car():

    start_position = track.centerline[0]

    start_heading = track.get_heading_at(0)

    car.reset(
        position=start_position,
        heading=start_heading
    )


reset_car()


# ---------------------------------
# GAME LOOP
# ---------------------------------

running = True

while running:

    dt = clock.tick(FPS) / 1000.0

    # EVENTS
    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_r:
                reset_car()

            if event.key == pygame.K_ESCAPE:
                running = False

    # UPDATE
    keys = pygame.key.get_pressed()

    car.update(dt, keys)

    on_track = track.is_on_track(
        (car.x, car.y)
    )

    # DRAW
    track.draw(screen)

    car.draw(screen)

    # INFORMATION DISPLAY
    speed_text = font.render(
        f"Speed: {car.speed:.1f} px/s",
        True,
        (255, 255, 255)
    )

    heading_text = font.render(
        f"Heading: {car.get_heading_degrees():.1f} deg",
        True,
        (255, 255, 255)
    )

    points_text = font.render(
        f"Centerline points: {len(track.centerline)}",
        True,
        (255, 255, 255)
    )

    screen.blit(speed_text, (20, 20))
    screen.blit(heading_text, (20, 50))
    screen.blit(points_text, (20, 110))

    if on_track:
        status = "ON TRACK"
        color = (0, 255, 0)
    else:
        status = "OFF TRACK!"
        color = (255, 0, 0)

    status_text = font.render(
        status,
        True,
        color
    )

    screen.blit(status_text, (20, 80))

    controls = font.render(
        "W/UP: Accelerate | S/DOWN: Brake | A/D: Steer | R: Reset",
        True,
        (255, 255, 255)
    )

    screen.blit(
        controls,
        (20, SCREEN_HEIGHT - 35)
    )

    pygame.display.flip()


pygame.quit()