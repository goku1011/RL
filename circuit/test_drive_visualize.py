import pygame
import torch
import numpy as np
import math
import sys

import gymnasium as gym

from simulator.environment import RacingEnv
from network import Actor, Critic

from config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    MAX_SPEED,
    ACTION_LOW,
    ACTION_HIGH
)


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "ppo_model.pth"

FPS = 60

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_model(state_dim, action_dim):

    # IMPORTANT:
    # Use the same architecture and constructor
    # arguments used during PPO training.

    actor = Actor(state_dim, action_dim).to(DEVICE)
    critic = Critic(state_dim).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    actor.load_state_dict(
        checkpoint["actor_state_dict"]
    )

    critic.load_state_dict(
        checkpoint["critic_state_dict"]
    )

    actor.eval()
    critic.eval()

    print("Model loaded successfully!")
    print("Device:", DEVICE)

    return actor, critic


# ==========================================
# GET DETERMINISTIC ACTION
# ==========================================

def get_action(actor, state):

    state_tensor = torch.tensor(
        state,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    with torch.no_grad():

        # Get Gaussian distribution
        distribution = actor.forward(state_tensor)

        # Use mean instead of sampling
        u = distribution.mean

        # Squash into [-1, 1]
        y = torch.tanh(u)

        # Scale to environment action limits
        action_low = torch.as_tensor(
            ACTION_LOW,
            dtype=torch.float32,
            device=DEVICE
        )

        action_high = torch.as_tensor(
            ACTION_HIGH,
            dtype=torch.float32,
            device=DEVICE
        )

        action = action_low + (
            (y + 1.0) / 2.0
        ) * (action_high - action_low)

    return action.squeeze(0).cpu().numpy()


# ==========================================
# DRAW INFORMATION
# ==========================================

def draw_text(screen, font, text, position, color=(255, 255, 255)):

    surface = font.render(
        str(text),
        True,
        color
    )

    screen.blit(surface, position)


def draw_dashboard(screen, font, env, action, info, episode):

    x = 20
    y = 55

    steering = action[0]
    throttle = action[1]
    brake = action[2]

    speed = env.car.speed

    progress = info.get("progress", 0.0)

    track_length = (
        len(env.track.centerline)
        * env.track.point_spacing
    )

    lap_percentage = (
        progress / track_length * 100
        if track_length > 0 else 0
    )

    pygame.draw.rect(
        screen,
        (25, 25, 25),
        (10, 45, 260, 205),
        border_radius=8
    )

    draw_text(
        screen, font,
        f"Episode: {episode}",
        (x, y)
    )

    y += 30

    draw_text(
        screen, font,
        f"Speed: {speed:.1f} / {MAX_SPEED:.1f}",
        (x, y)
    )

    y += 30

    draw_text(
        screen, font,
        f"Steering: {steering:.2f}",
        (x, y),
        (100, 180, 255)
    )

    y += 30

    draw_text(
        screen, font,
        f"Throttle: {throttle:.2f}",
        (x, y),
        (100, 255, 100)
    )

    y += 30

    draw_text(
        screen, font,
        f"Brake: {brake:.2f}",
        (x, y),
        (255, 100, 100)
    )

    y += 30

    draw_text(
        screen, font,
        f"Lap progress: {lap_percentage:.1f}%",
        (x, y)
    )


# ==========================================
# MAIN VISUALIZATION
# ==========================================

def main():

    pygame.init()

    screen = pygame.display.set_mode(
        (SCREEN_WIDTH, SCREEN_HEIGHT)
    )

    pygame.display.set_caption(
        "PPO Racing Agent Visualization"
    )

    clock = pygame.time.Clock()

    font = pygame.font.SysFont(
        "Arial", 20
    )

    env = RacingEnv()
    action_dim = env.action_space.shape[-1]
    state_dim = env.observation_space.shape[0]

    actor, critic = load_model(state_dim, action_dim)


    state, info = env.reset()

    episode = 1

    action = np.zeros(3, dtype=np.float32)

    running = True
    paused = False

    while running:

        clock.tick(FPS)

        # ==================================
        # EVENTS
        # ==================================

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE:

                    state, info = env.reset()

                    action = np.zeros(
                        3,
                        dtype=np.float32
                    )

                    episode += 1

                elif event.key == pygame.K_p:

                    paused = not paused

        if not paused:

            # ==============================
            # GET AGENT ACTION
            # ==============================

            action = get_action(
                actor,
                state
            )

            # ==============================
            # STEP ENVIRONMENT
            # ==============================

            next_state, reward, terminated, truncated, info = env.step(
                action
            )

            state = next_state

            # ==============================
            # EPISODE FINISHED
            # ==============================

            if terminated or truncated:

                print(
                    f"Episode: {episode} | "
                    f"Progress: {info['progress']:.1f} | "
                    f"Speed: {info['speed']:.1f} | "
                    f"Success: {info['success']}"
                )

                state, info = env.reset()

                episode += 1

        # ==================================
        # DRAW ENVIRONMENT
        # ==================================

        screen.fill((30, 120, 40))

        # Draw track
        env.track.draw(screen)

        # Draw original control waypoints
        for i, point in enumerate(env.track.waypoints):

            pygame.draw.circle(
                screen,
                (0, 150, 255),
                (int(point[0]), int(point[1])),
                6
            )

        # Draw car
        env.car.draw(screen)

        # Draw obstacles
        for obstacle in env.obstacles:

            position = obstacle["position"]

            pygame.draw.circle(
                screen,
                (255, 0, 0),
                (int(position[0]), int(position[1])),
                int(obstacle["radius"])
            )

        # Draw dashboard
        draw_dashboard(
            screen,
            font,
            env,
            action,
            info,
            episode
        )

        # Instructions
        draw_text(
            screen,
            font,
            "SPACE: New track | P: Pause | ESC: Exit",
            (20, SCREEN_HEIGHT - 35)
        )

        pygame.display.flip()

    env.close()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
