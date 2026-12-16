import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Create a 7x10 map
grid = np.zeros((7, 10), dtype=object)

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

# Start and goal
start = (3, 1)
goal = (3, 9)

'''
# Create numerical visualization grid
visual_grid = np.zeros((7, 10))

for r in range(7):
    for c in range(10):
        if grid[r, c] is None:
            visual_grid[r, c] = 2       # Wall
        elif grid[r, c] == -100:
            visual_grid[r, c] = 1       # Cliff

# Custom colors
cmap = ListedColormap([
    "lightblue",  # Walkable
    "red",        # Cliff
    "black"       # Wall
])

fig, ax = plt.subplots(figsize=(10, 7))

ax.imshow(visual_grid, cmap=cmap, vmin=0, vmax=2)

# Display cell labels
for i in range(7):
    for j in range(10):
        if (i, j) == start:
            label = "START"
        elif (i, j) == goal:
            label = "GOAL"
        elif grid[i, j] is None:
            label = "WALL"
        elif grid[i, j] == -100:
            label = "-100"
        else:
            label = "0"

        ax.text(j, i, label, ha="center", va="center",
                color="white" if visual_grid[i, j] == 2 else "black")

# Add grid lines
ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
ax.grid(which="minor", color="gray", linewidth=1)

ax.set_xticks([])
ax.set_yticks([])

plt.title("Grid World Environment")
plt.savefig("grid_world.png", dpi=300, bbox_inches="tight")
plt.close()
'''










## Policy Iteration Algorithm
def is_valid(position):
    r, c = position

    if r < 0 or r >= 7 or c < 0 or c >= 10:
        return False

    if grid[r, c] is None:
        return False

    return True 

states = [
    (r, c)
    for r in range(7)
    for c in range(10)
    if is_valid((r, c)) and (r, c) != goal and (r, c) not in cliffs
]

direction = ['up', 'down', 'left', 'right']
policy = np.full((7, 10), '', dtype=object)

for r, c in states:
    policy[r, c] = 'down'

while True:
    # Policy Evaluation 
    value_function = np.zeros((7, 10))
    old_policy = policy.copy()

    for r,c in cliffs:
        value_function[r, c] = -100

    converged = False
    count_to_converge = 0
    while (not converged):

        update_value_function = np.copy(value_function)


        for r, c in states:
            if old_policy[r, c] == 'up':
                update_value_function[r, c] = 0.8* ((value_function[r-1, c] if is_valid((r-1, c)) else value_function[r, c]) -1) + \
                            0.1* ((value_function[r, c-1] if is_valid((r, c-1)) else value_function[r, c]) -1) + \
                            0.1* ((value_function[r, c+1] if is_valid((r, c+1)) else value_function[r, c]) -1)
            elif old_policy[r, c] == 'down':
                update_value_function[r, c] = 0.8* ((value_function[r+1, c] if is_valid((r+1, c)) else value_function[r, c]) -1) + \
                            0.1* ((value_function[r, c-1] if is_valid((r, c-1)) else value_function[r, c]) -1) + \
                            0.1* ((value_function[r, c+1] if is_valid((r, c+1)) else value_function[r, c]) -1)
            elif old_policy[r, c] == 'left':
                update_value_function[r, c] = 0.8* ((value_function[r, c-1] if is_valid((r, c-1)) else value_function[r, c]) -1) + \
                            0.1* ((value_function[r-1, c] if is_valid((r-1, c)) else value_function[r, c]) -1) + \
                            0.1* ((value_function[r+1, c] if is_valid((r+1, c)) else value_function[r, c]) -1)
            elif old_policy[r, c] == 'right':
                update_value_function[r, c] = 0.8* ((value_function[r, c+1] if is_valid((r, c+1)) else value_function[r, c]) -1) + \
                            0.1* ((value_function[r-1, c] if is_valid((r-1, c)) else value_function[r, c]) -1) + \
                            0.1* ((value_function[r+1, c] if is_valid((r+1, c)) else value_function[r, c]) -1)          

        delta = np.max(np.abs(update_value_function - value_function))
        if delta < 1:
            converged = True

        count_to_converge += 1
        value_function = update_value_function

    # Update Policy
    for r, c in states:
        action_values = {}
        for action in direction:
            if action == 'up':
                intended_state = (r-1, c)
                slip_left_state = (r, c-1)
                slip_right_state = (r, c+1)
            elif action == 'down':
                intended_state = (r+1, c)
                slip_left_state = (r, c+1)
                slip_right_state = (r, c-1)
            elif action == 'left':
                intended_state = (r, c-1)
                slip_left_state = (r+1, c)
                slip_right_state = (r-1, c)
            elif action == 'right':
                intended_state = (r, c+1)
                slip_left_state = (r-1, c)
                slip_right_state = (r+1, c)

            intended_value = value_function[intended_state] if is_valid(intended_state) else value_function[r, c]
            slip_left_value = value_function[slip_left_state] if is_valid(slip_left_state) else value_function[r, c]
            slip_right_value = value_function[slip_right_state] if is_valid(slip_right_state) else value_function[r, c]
            action_values[action] = -1 + 0.8 * intended_value + 0.1 * slip_left_value + 0.1 * slip_right_value

        best_value = max(action_values.values())

        best_actions = [
            action for action, value in action_values.items()
            if abs(value - best_value) < 1
        ]

        # Keep the previous action if it is equally good
        best_action = policy[r, c] if policy[r, c] in best_actions else best_actions[0]
        policy[r, c] = best_action

    if np.array_equal(old_policy, policy):
        print("Policy has converged!")
        break









'''
## Plotting the policy on the grid world
# Map policy actions to arrow symbols
arrows = {
    'up': '↑',
    'down': '↓',
    'left': '←',
    'right': '→'
}

fig, ax = plt.subplots(figsize=(12, 7))

rows, cols = grid.shape
# Draw grid
ax.set_xticks(np.arange(cols + 1))
ax.set_yticks(np.arange(rows + 1))
ax.grid(True, color='black', linewidth=1)

for r in range(rows):
    for c in range(cols):

        if grid[r, c] is None:
            ax.add_patch(plt.Rectangle((c, r), 1, 1, color='gray'))

        elif grid[r, c] == -100:
            ax.add_patch(plt.Rectangle((c, r), 1, 1, color='red'))

        else:
            action = policy[r, c]

            if action in arrows:
                ax.text(
                    c + 0.5,
                    r + 0.5,
                    arrows[action],
                    ha='center',
                    va='center',
                    fontsize=20,
                    color='blue'
                )

# Start and goal
ax.text(start[1] + 0.5, start[0] + 0.75, 'S',
        ha='center', va='center', fontsize=16, color='green')

ax.text(goal[1] + 0.5, goal[0] + 0.75, 'G',
        ha='center', va='center', fontsize=16, color='purple')

ax.set_xlim(0, cols)
ax.set_ylim(0, rows)
ax.set_aspect('equal')

# NumPy row 0 at the top
ax.invert_yaxis()

plt.savefig("grid_policy.png", dpi=300, bbox_inches="tight")
plt.close()
'''