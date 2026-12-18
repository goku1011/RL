import numpy as np

# Create a 3x4 map
rows, cols = 3, 11
grid = np.zeros((rows, cols), dtype=object)


start = (2, 0)
goal = (2, 10)
obstacles = [(2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8), (2, 9)]

states = [
    (r, c)
    for r in range(rows)
    for c in range(cols)
    if (r, c) not in obstacles and (r, c) != goal
]

alpha = 0.1
gamma = 0.9
epsilon = 1
epsilon_decay = 0.995
epsilon_min = 0.01

actions = {
    'up': 0,
    'down': 1,
    'left': 2,
    'right': 3
}

Q = np.zeros((rows, cols, 4))


def choose_action(state, Q, epsilon):
    if np.random.random() < epsilon:
        return np.random.choice(list(actions.values()))
    return np.argmax(Q[state[0], state[1]])

def get_reward(state):
    if state in obstacles:
        return -20
    if state == goal:
        return 1
    return -1

def is_valid(state):
    r, c = state
    if r < 0 or r >= rows or c < 0 or c >= cols:
        return False
    return True

slip_probabilities = {
                    'up': [(-1, 0, 0.8), (0, -1, 0.1), (0, 1, 0.1)],
                    'down': [(1, 0, 0.8), (0, 1, 0.1), (0, -1, 0.1)],
                    'left': [(0, -1, 0.8), (1, 0, 0.1), (-1, 0, 0.1)],
                    'right': [(0, 1, 0.8), (-1, 0, 0.1), (1, 0, 0.1)]
                }

def step(state, action):
    r, c = state
    transitions = slip_probabilities[action]
    probabilities = [p for dr,dc,p in transitions]
    idx = np.random.choice(len(transitions), p=probabilities)
    dr, dc, _ = transitions[idx]
    next_state = (r+dr, c+dc)

    if not is_valid(next_state):
        next_state = state

    terminated = next_state == goal or next_state in obstacles
    reward = get_reward(next_state)

    return next_state, reward, terminated


episodes = 50000
episode_rewards = []
max_steps = 50

for episode in range(episodes):
    state = start
    action = choose_action(state, Q, epsilon)
    total_reward = 0
    step_num = 0

    while step_num < max_steps:

        next_state, reward, terminated = step(state, list(actions.keys())[action])

        total_reward += reward

        if terminated:
            target = reward
            Q[state[0], state[1], action] += alpha * (
                target - Q[state[0], state[1], action]
            )
            break

        target = reward + gamma*np.max(Q[next_state[0], next_state[1]])

        Q[state[0], state[1], action] += alpha * \
            (target - Q[state[0], state[1], action])

        state = next_state
        action = choose_action(next_state, Q, epsilon)
        step_num += 1
        
    episode_rewards.append(total_reward)

    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )

for r,c in states:
    grid[r, c] = list(actions.keys())[np.argmax(Q[r, c])]
grid[rows-1, cols-1]='GOAL'

print("Optimal cautious policy:\n")
for row in grid:
    print("  ".join(f"{str(cell):^8}" for cell in row))