## State Value Iteration V(s)
import random
import numpy as np


'''
# Create a 7x10 map initialized with walkable cells (0)
V = np.zeros((7, 10), dtype=object)

# Cliff / pit positions
cliffs = [
    (3, 3), (3, 4), (3, 5), (3, 6), (3, 7)
]

# Wall positions
walls = [
    (0, 9),
    (1, 1), (1, 2), (1, 3), (1, 5), (1, 6), (1, 7), (1, 9),
    (2, 1), (2, 9),
    (4, 1), (4, 3), (4, 7), (4, 9),
    (5, 3), (5, 5), (5, 7),
    (6, 1), (6, 9)
]

# Assign cliff rewards
for r, c in cliffs:
    V[r, c] = -100

# Assign walls
for r, c in walls:
    V[r, c] = None

# Start and goal positions
start = (3, 1)
goal = (3, 9)

for row in V:
    print("  ".join(f"{cell:>10.2f}" if isinstance(cell, (int, float)) else f"{str(cell):>10}" for cell in row))


def is_valid(position):
    r, c = position
    if r < 0 or r >= 7 or c < 0 or c >= 10:
        return False
    if V[r, c] is None:
        return False
    return True 

states = [
    (r, c)
    for r in range(7)
    for c in range(10)
    if is_valid((r, c)) and (r, c) != goal and (r, c) not in cliffs
]

direction = ['up', 'down', 'left', 'right']
direction_grid = np.full((7, 10), '', dtype=object)

for r, c in states:
    direction_grid[r, c] = 'null'

for _ in range(20):
    V_new = np.copy(V)
    for r,c in states:

        up_value = 0.8*((V[r-1, c] if is_valid((r-1, c)) else V[r, c]) + -1) + 0.1*((V[r, c-1] if is_valid((r, c-1)) else V[r, c]) + -1) + \
                    0.1*((V[r, c+1] if is_valid((r, c+1)) else V[r, c]) + -1)
        down_value = 0.8*((V[r+1, c] if is_valid((r+1, c)) else V[r, c]) + -1) + 0.1*((V[r, c-1] if is_valid((r, c-1)) else V[r, c]) + -1) + \
                    0.1*((V[r, c+1] if is_valid((r, c+1)) else V[r, c]) + -1)
        left_value = 0.8*((V[r, c-1] if is_valid((r, c-1)) else V[r, c]) + -1) + 0.1*((V[r-1, c] if is_valid((r-1, c)) else V[r, c]) + -1) + \
                    0.1*((V[r+1, c] if is_valid((r+1, c)) else V[r, c]) + -1)
        right_value = 0.8*((V[r, c+1] if is_valid((r, c+1)) else V[r, c]) + -1) + 0.1*((V[r-1, c] if is_valid((r-1, c)) else V[r, c]) + -1) + \
                    0.1*((V[r+1, c] if is_valid((r+1, c)) else V[r, c]) + -1)

        up_value = round(up_value, 2)
        down_value = round(down_value, 2)
        left_value = round(left_value, 2)
        right_value = round(right_value, 2)

        values = {
            'up': up_value,
            'down': down_value,
            'left': left_value,
            'right': right_value
        }

        max_value = max(values.values())

        best_actions = [
            action for action, value in values.items()
            if value == max_value
        ]

        direction_grid[r, c] = '/'.join(best_actions)
        V_new[r, c] = max_value

    V = V_new.copy()

# print("\nUpdated Grid:")
# for row in direction_grid:
#     print("  ".join(f"{cell:>10.2f}" if isinstance(cell, (int, float)) else f"{str(cell):>10}" for cell in row))

'''







## Action Value Iteration Q(s)

# Create a 7x10 map initialized with walkable cells (0)
rows = 7
cols = 10
grid = np.zeros((rows, cols), dtype=object)

# Cliff / pit positions
cliffs = [
    (3, 3), (3, 4), (3, 5), (3, 6), (3, 7)
]

# Wall positions
walls = [
    (0, 9),
    (1, 1), (1, 2), (1, 3), (1, 5), (1, 6), (1, 7), (1, 9),
    (2, 1), (2, 9),
    (4, 1), (4, 3), (4, 7), (4, 9),
    (5, 3), (5, 5), (5, 7),
    (6, 1), (6, 9)
]

# Assign cliff rewards
for r, c in cliffs:
    grid[r, c] = -100

# Assign walls
for r, c in walls:
    grid[r, c] = None

# Start and goal positions
start = (3, 1)
goal = (3, 9)

def is_valid(position):
    r, c = position
    if r < 0 or r >= 7 or c < 0 or c >= 10:
        return False
    if grid[r, c] is None:
        return False
    return True

def get_reward(position):
    if position in cliffs:
        return -100
    if position == goal:
        return 0
    return -1


states = [
    (r, c)
    for r in range(rows)
    for c in range(cols)
    if is_valid((r, c)) and (r, c) != goal and (r, c) not in cliffs
]
direction_grid = np.full((7, 10), '', dtype=object)

# Four Q-values per state
Q = np.zeros((rows, cols, 4))

actions = {
    'up': 0,
    'down': 1,
    'left': 2,
    'right': 3
}

theta = 0.001
gamma = 0.9

while True:
    Q_new = np.copy(Q)
    delta = 0
    for r,c in states:
        moves = {
            'up': [(-1, 0, 0.8), (0, -1, 0.1), (0, 1, 0.1)],
            'down': [(1, 0, 0.8), (0, -1, 0.1), (0, 1, 0.1)],
            'left': [(0, -1, 0.8), (-1, 0, 0.1), (1, 0, 0.1)],
            'right': [(0, 1, 0.8), (-1, 0, 0.1), (1, 0, 0.1)]
        }

        values = {}
        for move, transitions in moves.items():

            q_value = 0
            for dr, dc, p in transitions:

                next_state = (r + dr, c + dc)

                if not is_valid(next_state):
                    next_state = (r, c)

                reward = get_reward(next_state)

                if next_state == goal or next_state in cliffs:
                    future_value = 0
                else:
                    nr, nc = next_state
                    future_value = np.max(Q[nr, nc])

                q_value += p * (
                    reward + gamma * future_value
                )

            values[move] = q_value

        for action, value in values.items():
            idx = actions[action]
            Q_new[r, c, idx] = value
            delta = max(delta, abs(Q[r, c, idx] - value))

    Q = Q_new.copy()

    if delta < theta:
        break

## Extract optimal policy
for r, c in states:
    best_value = max(Q[r, c])
    best_actions = [
        action
        for action, idx in actions.items()
        if np.isclose(Q[r, c, idx], best_value)
    ]

    direction_grid[r, c] = '/'.join(best_actions)

print("\nUpdated Grid:")
for row in direction_grid:
    print("  ".join(f"{cell:>10.2f}" if isinstance(cell, (int, float)) else f"{str(cell):>10}" for cell in row))

    