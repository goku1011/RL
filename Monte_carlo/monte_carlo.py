import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Create a 7x10 map
grid = np.zeros((3, 4), dtype=object)

rows, cols = 3, 4

start = (0, 0)
goal = (2, 3)
obstacles = [(2, 2)]

states = [
    (r, c)
    for r in range(rows)
    for c in range(cols)
    if (r, c) not in obstacles and (r, c) != goal
]



actions = ['up', 'down', 'left', 'right']

policy = {}

for state in states:
    policy[state] = np.random.choice(actions)
policy[(2, 3)] = 'goal'

print("Policy:")
for r in range(rows):
    for c in range(cols):
        if (r, c) in obstacles:
            print("X", end="\t")
        else:
            print(policy[(r, c)], end="\t")
    print()


def valid_state(state):
    if state[0] < 0 or state[0] >= rows or state[1] < 0 or state[1] >= cols:
        return False
    return True

def episodes_generator(policy=policy, start=start, goal=goal, obstacles=obstacles, epsilon=0.05):
    EPISODES = 1000
    episode_count = 0
    episodes = []

    while (episode_count < EPISODES):
        current_state = start
        episode = []

        while current_state != goal and (current_state not in obstacles):
            if np.random.rand() < epsilon:
                action = np.random.choice(actions)
            else:
                action = policy[current_state]
            transition_prob = np.random.rand()
            next_state = current_state
            reward = -1

            if action == 'up':
                if transition_prob > 0.9:
                    next_state = (current_state[0], current_state[1] - 1)
                    taken_action = 'left'
                elif transition_prob < 0.1:
                    next_state = (current_state[0], current_state[1] + 1)
                    taken_action = 'right'
                else:
                    next_state = (current_state[0] - 1, current_state[1])
                    taken_action = 'up'
            elif action == 'down':
                if transition_prob > 0.9:
                    next_state = (current_state[0], current_state[1] + 1)
                    taken_action = 'right'
                elif transition_prob < 0.1:
                    next_state = (current_state[0], current_state[1] - 1)
                    taken_action = 'left'
                else:
                    next_state = (current_state[0] + 1, current_state[1])
                    taken_action = 'down'
            elif action == 'left':
                if transition_prob > 0.9:
                    next_state = (current_state[0] + 1, current_state[1])
                    taken_action = 'down'
                elif transition_prob < 0.1:
                    next_state = (current_state[0] - 1, current_state[1])
                    taken_action = 'up'
                else:
                    next_state = (current_state[0], current_state[1] - 1)
                    taken_action = 'left'
            elif action == 'right':
                if transition_prob > 0.9:
                    next_state = (current_state[0] - 1, current_state[1])
                    taken_action = 'up'
                elif transition_prob < 0.1:
                    next_state = (current_state[0] + 1, current_state[1])
                    taken_action = 'down'
                else:
                    next_state = (current_state[0], current_state[1] + 1)
                    taken_action = 'right'

            if not valid_state(next_state):
                next_state = current_state
            if next_state in obstacles:
                reward = -100

            episode.append((current_state, taken_action, reward))
            current_state = next_state

        episodes.append(episode)
        episode_count += 1 

    return episodes



def calculate_reward(episodes):
    gamma = 0.9
    for episode in episodes:
        G = 0
        for i in reversed(range(len(episode))):
            state, action, reward = episode[i]
            G = reward + gamma*G
            episode[i] = (state, action, G)
    return episodes



def Q_values(episodes):
    Q = {}
    counts = {}
    for episode in episodes:
        visited = set()

        for state, action, G in episode:
            state_action = (state, action)

            if state_action in visited:
                continue
            visited.add(state_action)

            if state_action not in Q:
                Q[state_action] = G
                counts[state_action] = 1
            else:
                counts[state_action] += 1
                Q[state_action] += (G - Q[state_action]) / counts[state_action]
    return Q





def improve_policy(Q, states, actions):
    policy = {}

    for state in states:

        action_values = {
            action: Q[(state, action)]
            for action in actions
            if (state, action) in Q
        }

        if not action_values:
            policy[state] = np.random.choice(actions)
        else:
            best_value = max(action_values.values())

            best_actions = [
                action
                for action, value in action_values.items()
                if value == best_value
            ]

            policy[state] = np.random.choice(best_actions)

    policy[goal] = 'goal'

    return policy





MAX_ITERATIONS = 40
for iteration in range(MAX_ITERATIONS):
    episodes = episodes_generator(policy, start, goal, obstacles)
    episodes = calculate_reward(episodes)
    Q = Q_values(episodes)
    policy = improve_policy(Q, states, actions)

    print(f"Policy: {iteration+1}")
    for r in range(rows):
        for c in range(cols):
            if (r, c) in obstacles:
                print("X", end="\t")
            else:
                print(policy[(r, c)], end="\t")
        print()

