import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

# Define the grid world parameters based on the maze image
grid_height = 12
grid_width = 16

# Define start and goal states based on the image
start_state = (6, 4)  # Red circle position in the maze
goal_state = (10, 14)  # END position (bottom right area)

# Define maze walls (obstacles) - reconstructed from the image
# These represent the black walls in the maze
walls = set()

# Left vertical wall
for i in range(1, 11):
    walls.add((i, 2))

# Top horizontal sections
for j in range(4, 7):
    walls.add((1, j))
for j in range(9, 12):
    walls.add((1, j))

# Vertical walls in middle-upper area
for i in range(3, 7):
    walls.add((i, 5))
for i in range(1, 5):
    walls.add((i, 8))

# Horizontal walls in middle area
for j in range(6, 9):
    walls.add((5, j))
for j in range(10, 14):
    walls.add((3, j))

# Lower section walls
for i in range(7, 10):
    walls.add((i, 7))
for j in range(8, 11):
    walls.add((9, j))

# Right side vertical walls
for i in range(5, 9):
    walls.add((i, 11))
for i in range(7, 11):
    walls.add((i, 13))

# Top right area
for j in range(13, 15):
    walls.add((2, j))
for i in range(4, 7):
    walls.add((i, 14))

# Additional complexity
walls.add((7, 3))
walls.add((7, 4))
walls.add((10, 5))
walls.add((10, 6))

# RL Parameters
gamma = 0.9  # Discount factor
epsilon = 0.01  # Convergence threshold

# Define the reward function
def reward_function(state):
    if state == goal_state:
        return 100  # Large positive reward for reaching goal
    elif state in walls:
        return -10  # Penalty for hitting walls
    else:
        return -1  # Small penalty for each step (encourages shorter paths)

# Define possible actions and their effects
actions = {
    "Up": (-1, 0),
    "Down": (1, 0),
    "Left": (0, -1),
    "Right": (0, 1)
}

# Initialize value function and policy
V = np.zeros((grid_height, grid_width))
policy = np.full((grid_height, grid_width), "Right", dtype=object)

def is_valid_state(state):
    """Check if state is within grid boundaries and not a wall"""
    x, y = state
    return 0 <= x < grid_height and 0 <= y < grid_width and state not in walls

def get_next_state(state, action):
    """Get next state after taking an action"""
    action_move = actions[action]
    next_state = (state[0] + action_move[0], state[1] + action_move[1])
    
    # If action leads to invalid state or wall, stay in current state
    if not is_valid_state(next_state):
        return state
    return next_state

# Value Iteration Algorithm
def value_iteration(V, policy):
    iteration = 0
    while True:
        delta = 0
        new_V = np.copy(V)
        
        for i in range(grid_height):
            for j in range(grid_width):
                state = (i, j)
                
                # Skip if goal state or wall
                if state == goal_state or state in walls:
                    continue
                
                # Calculate value for each action
                action_values = []
                for action in actions:
                    next_state = get_next_state(state, action)
                    reward = reward_function(next_state)
                    action_value = reward + gamma * V[next_state]
                    action_values.append(action_value)
                
                # Select best action
                best_action_value = max(action_values)
                new_V[state] = best_action_value
                best_action = list(actions.keys())[np.argmax(action_values)]
                policy[state] = best_action
                
                # Track maximum change for convergence
                delta = max(delta, abs(V[state] - best_action_value))
        
        V = new_V
        iteration += 1
        
        if delta < epsilon:
            print(f"Converged after {iteration} iterations")
            break
    
    return V, policy

# Run value iteration to solve the MDP
print("Running Value Iteration on the maze...")
V, optimal_policy = value_iteration(V, policy)

# Visualization
fig, ax = plt.subplots(figsize=(14, 10))

# Create a grid
ax.set_xticks(np.arange(-0.5, grid_width, 1), minor=True)
ax.set_yticks(np.arange(-0.5, grid_height, 1), minor=True)
ax.grid(which="minor", color="gray", linestyle='-', linewidth=1)

# Draw walls (black obstacles)
for wall in walls:
    ax.add_patch(Rectangle((wall[1] - 0.5, wall[0] - 0.5), 1, 1, 
                           fill=True, color="black", edgecolor="black"))

# Draw goal state (green)
ax.add_patch(Rectangle((goal_state[1] - 0.5, goal_state[0] - 0.5), 1, 1, 
                       fill=True, color="green", alpha=0.7))
ax.text(goal_state[1], goal_state[0], "GOAL", ha='center', va='center', 
        fontsize=8, fontweight='bold', color='white')

# Draw start state (red circle)
ax.add_patch(Circle((start_state[1], start_state[0]), 0.3, 
                    fill=True, color="red", alpha=0.8))
ax.text(start_state[1], start_state[0] - 0.7, "START", ha='center', va='center', 
        fontsize=8, fontweight='bold', color='red')

# Draw policy arrows
arrow_scale = 0.35
for i in range(grid_height):
    for j in range(grid_width):
        state = (i, j)
        if state == goal_state or state in walls:
            continue
        
        action = optimal_policy[state]
        if action == "Up":
            ax.arrow(j, i, 0, -arrow_scale, head_width=0.15, head_length=0.15, 
                    fc='blue', ec='blue', alpha=0.7, linewidth=1.5)
        elif action == "Down":
            ax.arrow(j, i, 0, arrow_scale, head_width=0.15, head_length=0.15, 
                    fc='blue', ec='blue', alpha=0.7, linewidth=1.5)
        elif action == "Left":
            ax.arrow(j, i, -arrow_scale, 0, head_width=0.15, head_length=0.15, 
                    fc='blue', ec='blue', alpha=0.7, linewidth=1.5)
        elif action == "Right":
            ax.arrow(j, i, arrow_scale, 0, head_width=0.15, head_length=0.15, 
                    fc='blue', ec='blue', alpha=0.7, linewidth=1.5)

# Add labels
ax.text(-0.2, grid_height/2, "Maze Course", rotation=90, 
        fontsize=12, fontweight='bold', va='center')
ax.text(grid_width/2, -1, "Value Iteration - Optimal Policy", 
        fontsize=14, fontweight='bold', ha='center')

# Set plot limits and labels
ax.set_xlim([-0.5, grid_width - 0.5])
ax.set_ylim([grid_height - 0.5, -0.5])  # Inverted y-axis to match image
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('maze_optimal_policy.png', dpi=300, bbox_inches='tight')
plt.show()

# Print the results
print("\nOptimal Value Function (sample states):")
print(f"Start state {start_state}: {V[start_state]:.2f}")
print(f"Goal state {goal_state}: {V[goal_state]:.2f}")

# Show some path cells
print("\nOptimal Policy (sample):")
for i in range(min(5, grid_height)):
    row_policy = [optimal_policy[(i, j)] if (i, j) not in walls else "WALL" 
                  for j in range(min(8, grid_width))]
    print(f"Row {i}: {row_policy}")

# Simulate an episode following the optimal policy
def simulate_episode(start, goal, policy, max_steps=100):
    """Simulate following the optimal policy from start to goal"""
    current_state = start
    path = [current_state]
    steps = 0
    
    while current_state != goal and steps < max_steps:
        action = policy[current_state]
        next_state = get_next_state(current_state, action)
        path.append(next_state)
        current_state = next_state
        steps += 1
    
    return path, steps

path, steps = simulate_episode(start_state, goal_state, optimal_policy)
print(f"\n Optimal path from start to goal: {steps} steps")
print(f"Path length: {len(path)} states")
print(f"First few states in path: {path[:10]}")