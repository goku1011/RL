
import pygame
import torch
import numpy as np
import sys

from config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    MAX_SPEED,
    ACTION_LOW,
    ACTION_HIGH
)

from simulator.environment import RacingEnv
from network import Actor, Critic

from ppo import (
    calculate_gae,
    calculate_ppo_loss
)


# ==========================================
# CONFIGURATION
# ==========================================

TOTAL_ITERATIONS = 100

EPOCHS = 8
BATCH_SIZE = 128

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2

CIRCUITS_PER_ROLLOUT = 4
AVERAGE_POINTS_PER_LAP = 256
AVERAGE_STEPS_PER_POINT = 1.0

ROLLOUT_STEPS = int(
    CIRCUITS_PER_ROLLOUT
    * AVERAGE_POINTS_PER_LAP
    * AVERAGE_STEPS_PER_POINT
)

FPS = 60

MODEL_PATH = "ppo_model.pth"


# ==========================================
# DEVICE
# ==========================================

if torch.cuda.is_available():
    device = torch.device("cuda")

elif torch.backends.mps.is_available():
    device = torch.device("mps")

else:
    device = torch.device("cpu")


print("Training device:", device)


# ==========================================
# PYGAME INITIALIZATION
# ==========================================

pygame.init()

screen = pygame.display.set_mode(
    (SCREEN_WIDTH, SCREEN_HEIGHT),
    pygame.RESIZABLE
)

pygame.display.set_caption(
    "PPO Racing Agent - Training"
)

clock = pygame.time.Clock()

font = pygame.font.SysFont(
    "Arial", 20
)

small_font = pygame.font.SysFont(
    "Arial", 16
)


# ==========================================
# ENVIRONMENT
# ==========================================

env = RacingEnv()

action_dim = env.action_space.shape[-1]
state_dim = env.observation_space.shape[0]


# ==========================================
# NETWORKS
# ==========================================

actor = Actor(
    state_dim=state_dim,
    action_dim=action_dim
).to(device)

critic = Critic(
    state_dim=state_dim
).to(device)


actor_optimizer = torch.optim.Adam(
    actor.parameters(),
    lr=3e-4
)

critic_optimizer = torch.optim.Adam(
    critic.parameters(),
    lr=1e-3
)


# ==========================================
# DASHBOARD
# ==========================================

def draw_text(text, position, color=(255, 255, 255), selected_font=font):

    surface = selected_font.render(
        str(text),
        True,
        color
    )

    screen.blit(surface, position)


def draw_dashboard(
    iteration,
    step,
    reward,
    action,
    episode,
    info
):

    pygame.draw.rect(
        screen,
        (25, 25, 25),
        (10, 10, 290, 265),
        border_radius=8
    )

    x = 20
    y = 20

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

    draw_text(
        f"Iteration: {iteration}/{TOTAL_ITERATIONS}",
        (x, y)
    )

    y += 30

    draw_text(
        f"Episode: {episode}",
        (x, y)
    )

    y += 30

    draw_text(
        f"Training step: {step}",
        (x, y)
    )

    y += 30

    draw_text(
        f"Speed: {speed:.1f}/{MAX_SPEED:.1f}",
        (x, y)
    )

    y += 30

    draw_text(
        f"Progress: {lap_percentage:.1f}%",
        (x, y)
    )

    y += 30

    draw_text(
        f"Reward: {reward:.3f}",
        (x, y)
    )

    y += 30

    draw_text(
        f"Steering: {steering:.2f}",
        (x, y),
        (100, 180, 255)
    )

    y += 30

    draw_text(
        f"Throttle: {throttle:.2f}",
        (x, y),
        (100, 255, 100)
    )

    y += 30

    draw_text(
        f"Brake: {brake:.2f}",
        (x, y),
        (255, 100, 100)
    )


# ==========================================
# HANDLE PYGAME EVENTS
# ==========================================

running = True
paused = False

def handle_events():

    global running, paused

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

            elif event.key == pygame.K_p:
                paused = not paused

    return running


# ==========================================
# RENDER ENVIRONMENT
# ==========================================

def render_environment(
    iteration,
    step,
    reward,
    action,
    episode,
    info
):

    screen.fill((30, 120, 40))

    # Draw track
    env.track.draw(screen)

    # Draw waypoints
    for point in env.track.waypoints:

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

    # Dashboard
    draw_dashboard(
        iteration,
        step,
        reward,
        action,
        episode,
        info
    )

    draw_text(
        "P: Pause | ESC: Exit",
        (20, SCREEN_HEIGHT - 35)
    )

    if paused:

        draw_text(
            "PAUSED",
            (SCREEN_WIDTH // 2 - 55, 30),
            (255, 255, 0)
        )

    pygame.display.flip()

    clock.tick(FPS)


# ==========================================
# COLLECT ROLLOUT WITH VISUALIZATION
# ==========================================

def collect_rollout_visualized(
    steps,
    iteration
):

    buffer = {
        "states": [],
        "u": [],
        "log_probs": [],
        "rewards": [],
        "values": [],
        "next_values": [],
        "terminated": [],
        "truncated": [],
        "success": []
    }

    state, info = env.reset()

    episode = 1

    for step in range(steps):

        # Handle events
        while not handle_events():

            pygame.quit()
            env.close()
            sys.exit()

        while paused:

            handle_events()

            if not running:
                pygame.quit()
                env.close()
                sys.exit()

            clock.tick(30)

        # Get action from current policy
        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        with torch.no_grad():

            distribution = actor(state_tensor)

            u = distribution.sample()
            y = torch.tanh(u)

            log_prob = distribution.log_prob(u).sum(dim=-1)

            value = critic(state_tensor)

            tanh_correction = torch.log(
                1 - y.pow(2) + 1e-6
            ).sum(dim=-1)

            action_low = torch.as_tensor(
                ACTION_LOW,
                dtype=torch.float32,
                device=device
            )

            action_high = torch.as_tensor(
                ACTION_HIGH,
                dtype=torch.float32,
                device=device
            )

            action = action_low + (
                (y + 1.0) / 2.0
            ) * (action_high - action_low)

            scale_correction = torch.log(
                (action_high - action_low) / 2.0
            ).sum(dim=-1)

            log_prob = (
                log_prob
                - tanh_correction
                - scale_correction
            )

        action_np = action.squeeze(0).cpu().numpy()

        # Step environment
        next_state, reward, terminated, truncated, info = env.step(
            action_np
        )

        next_state_tensor = torch.tensor(
            next_state,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        with torch.no_grad():

            next_value = critic(next_state_tensor)

        # Store transition
        buffer["states"].append(state)

        buffer["u"].append(u.squeeze(0).detach().cpu())

        buffer["log_probs"].append(
            log_prob.item()
        )

        buffer["rewards"].append(reward)

        buffer["values"].append(
            value.squeeze().item()
        )

        buffer["next_values"].append(
            next_value.squeeze().item()
        )

        buffer["terminated"].append(terminated)
        buffer["truncated"].append(truncated)

        buffer["success"].append(
            info.get("success", False)
        )

        # Update state
        state = next_state

        # Render
        render_environment(
            iteration,
            step,
            reward,
            action_np,
            episode,
            info
        )

        # Episode finished
        if terminated or truncated:

            print(
                f"Episode {episode} | "
                f"Progress: {info.get('progress', 0):.1f} | "
                f"Speed: {info.get('speed', 0):.1f} | "
                f"Success: {info.get('success', False)}"
            )

            state, info = env.reset()

            episode += 1

    return buffer


# ==========================================
# PPO TRAINING
# ==========================================

reward_history = []
success_history = []

for iteration in range(1, TOTAL_ITERATIONS + 1):

    print("\n================================")
    print(f"TRAINING ITERATION {iteration}")
    print("================================")

    # Collect rollout while watching the car
    buffer = collect_rollout_visualized(
        steps=ROLLOUT_STEPS,
        iteration=iteration
    )

    # Statistics
    success_count = sum(buffer["success"])

    terminated_count = sum(buffer["terminated"])
    truncated_count = sum(buffer["truncated"])

    episode_count = terminated_count + truncated_count

    success_rate = (
        100 * success_count / episode_count
        if episode_count > 0 else 0
    )

    average_reward = np.mean(buffer["rewards"])

    reward_history.append(average_reward)
    success_history.append(success_rate)

    print(
        f"Mean reward: {average_reward:.6f} | "
        f"Min: {np.min(buffer['rewards']):.6f} | "
        f"Max: {np.max(buffer['rewards']):.6f} | "
        f"Std: {np.std(buffer['rewards']):.6f}"
    )

    print(
        f"Success rate: {success_rate:.2f}%"
    )

    # ======================================
    # CALCULATE GAE
    # ======================================

    advantages, returns = calculate_gae(
        buffer["rewards"],
        buffer["values"],
        buffer["next_values"],
        buffer["terminated"],
        buffer["truncated"],
        GAMMA,
        GAE_LAMBDA
    )

    states = torch.tensor(
        np.array(buffer["states"]),
        dtype=torch.float32,
        device=device
    )

    u = torch.stack(
        buffer["u"]
    ).to(device=device, dtype=torch.float32)

    old_log_probs = torch.tensor(
        buffer["log_probs"],
        dtype=torch.float32,
        device=device
    )

    advantages = torch.tensor(
        advantages,
        dtype=torch.float32,
        device=device
    )

    returns = torch.tensor(
        returns,
        dtype=torch.float32,
        device=device
    )

    advantages = (
        advantages - advantages.mean()
    ) / (advantages.std() + 1e-8)

    # ======================================
    # PPO OPTIMIZATION
    # ======================================

    n = len(states)

    for epoch in range(EPOCHS):

        indices = torch.randperm(
            n,
            device=device
        )

        for start in range(0, n, BATCH_SIZE):

            batch_idx = indices[
                start:start + BATCH_SIZE
            ]

            loss, actor_loss, critic_loss = calculate_ppo_loss(
                actor,
                critic,
                states[batch_idx],
                u[batch_idx],
                old_log_probs[batch_idx],
                advantages[batch_idx],
                returns[batch_idx],
                CLIP_EPS
            )

            # Actor update
            actor_optimizer.zero_grad()

            actor_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                actor.parameters(),
                0.5
            )

            actor_optimizer.step()

            # Critic update
            critic_optimizer.zero_grad()

            critic_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                critic.parameters(),
                0.5
            )

            critic_optimizer.step()

    # ======================================
    # SAVE MODEL AFTER EACH ITERATION
    # ======================================

    torch.save(
        {
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
        },
        MODEL_PATH
    )

    print(
        f"Iteration {iteration} completed. "
        f"Model saved."
    )


# ==========================================
# FINISH
# ==========================================

env.close()

pygame.quit()

print("\nTraining completed!")
print("Model saved successfully!")

