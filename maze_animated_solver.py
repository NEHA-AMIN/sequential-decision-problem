import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation
import time

# Define the grid world parameters based on the maze image
grid_height = 12
grid_width = 16

# Define start and goal states based on the image
start_state = (6, 4)  # Red circle position in the maze
goal_state = (10, 14)  # END position (bottom right area)

# Define maze walls (obstacles) - reconstructed from the image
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
    print("Running Value Iteration...")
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
            print(f"✓ Converged after {iteration} iterations")
            break
    
    return V, policy

# Run value iteration to solve the MDP
V, optimal_policy = value_iteration(V, policy)

# Generate the optimal path
def generate_optimal_path(start, goal, policy, max_steps=100):
    """Generate the complete optimal path from start to goal"""
    current_state = start
    path = [current_state]
    steps = 0
    
    while current_state != goal and steps < max_steps:
        action = policy[current_state]
        next_state = get_next_state(current_state, action)
        
        # Avoid infinite loops
        if next_state == current_state:
            print(f"Warning: Stuck at {current_state}")
            break
            
        path.append(next_state)
        current_state = next_state
        steps += 1
    
    return path

optimal_path = generate_optimal_path(start_state, goal_state, optimal_policy)
print(f"✓ Optimal path found: {len(optimal_path)} steps from start to goal")
print(f"  Starting animation...\n")

# Create the animation
fig, ax = plt.subplots(figsize=(14, 10))

def setup_maze(ax):
    """Setup the static maze elements"""
    # Clear the axis
    ax.clear()
    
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
            fontsize=10, fontweight='bold', color='white')
    
    # Draw start position marker
    ax.text(start_state[1], start_state[0] + 0.6, "START", ha='center', va='center', 
            fontsize=9, fontweight='bold', color='darkred')
    
    # Draw policy arrows (faded)
    arrow_scale = 0.35
    for i in range(grid_height):
        for j in range(grid_width):
            state = (i, j)
            if state == goal_state or state in walls:
                continue
            
            action = optimal_policy[state]
            if action == "Up":
                ax.arrow(j, i, 0, -arrow_scale, head_width=0.15, head_length=0.15, 
                        fc='lightblue', ec='lightblue', alpha=0.3, linewidth=1)
            elif action == "Down":
                ax.arrow(j, i, 0, arrow_scale, head_width=0.15, head_length=0.15, 
                        fc='lightblue', ec='lightblue', alpha=0.3, linewidth=1)
            elif action == "Left":
                ax.arrow(j, i, -arrow_scale, 0, head_width=0.15, head_length=0.15, 
                        fc='lightblue', ec='lightblue', alpha=0.3, linewidth=1)
            elif action == "Right":
                ax.arrow(j, i, arrow_scale, 0, head_width=0.15, head_length=0.15, 
                        fc='lightblue', ec='lightblue', alpha=0.3, linewidth=1)
    
    # Set plot limits and labels
    ax.set_xlim([-0.5, grid_width - 0.5])
    ax.set_ylim([grid_height - 0.5, -0.5])  # Inverted y-axis
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_aspect('equal')
    
    return ax

# Animation state
current_step = [0]
agent_circle = [None]
path_line = [None]

def init():
    """Initialize animation"""
    setup_maze(ax)
    ax.set_title("Maze Solver - Finding Optimal Path...", fontsize=16, fontweight='bold')
    return []

def animate(frame):
    """Animation update function"""
    # Get current position
    if current_step[0] >= len(optimal_path):
        current_step[0] = len(optimal_path) - 1
    
    current_pos = optimal_path[current_step[0]]
    
    # Remove old agent circle if exists
    if agent_circle[0] is not None:
        agent_circle[0].remove()
    
    # Draw agent at current position
    agent_circle[0] = Circle((current_pos[1], current_pos[0]), 0.35, 
                             fill=True, color="red", alpha=0.9, zorder=10)
    ax.add_patch(agent_circle[0])
    
    # Draw the path taken so far (trail)
    if current_step[0] > 0:
        path_so_far = optimal_path[:current_step[0]+1]
        path_y = [p[0] for p in path_so_far]
        path_x = [p[1] for p in path_so_far]
        
        if path_line[0] is not None:
            path_line[0].remove()
        
        path_line[0], = ax.plot(path_x, path_y, 'r-', linewidth=3, alpha=0.5, zorder=5)
    
    # Update title with progress
    steps_remaining = len(optimal_path) - current_step[0] - 1
    if current_pos == goal_state:
        ax.set_title(f"✓ Goal Reached! Total Steps: {current_step[0]}", 
                    fontsize=16, fontweight='bold', color='green')
    else:
        ax.set_title(f"Step {current_step[0]}/{len(optimal_path)-1} | Position: {current_pos} | Steps to Goal: {steps_remaining}", 
                    fontsize=16, fontweight='bold')
    
    # Move to next step
    current_step[0] += 1
    
    # If reached the end, pause for a moment then loop
    if current_step[0] >= len(optimal_path):
        current_step[0] = 0  # Reset for loop
        if path_line[0] is not None:
            path_line[0].remove()
            path_line[0] = None
    
    return []

# Create animation
# interval is milliseconds between frames (500ms = 0.5 seconds per step)
anim = FuncAnimation(fig, animate, init_func=init, frames=len(optimal_path)+5, 
                    interval=500, repeat=True, blit=False)

print("=" * 60)
print("ANIMATION CONTROLS:")
print("  - Watch the red dot navigate through the maze")
print("  - Red trail shows the path taken")
print("  - Close the window to exit")
print("=" * 60)

plt.tight_layout()
anim.save('maze_solution.gif', writer='pillow', fps=2)
plt.show()

print("\n✓ Animation completed!")