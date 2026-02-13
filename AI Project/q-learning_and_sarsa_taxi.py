import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
from tqdm import tqdm

# Set random seed for reproducibility
np.random.seed(42)

# Create the environment
env = gym.make("Taxi-v3", render_mode="human")

# Get the number of states and actions
n_states = env.observation_space.n
n_actions = env.action_space.n
print(f"Number of states: {n_states}")
print(f"Number of actions: {n_actions}")

"""
According to the Taxi-v3 documentation, the reward structure is:
- -1 per step unless other reward is triggered
- +20 for delivering passenger to correct location
- -10 for illegal pickup and dropoff actions
So the maximum possible reward in an episode is 20 - (steps_to_completion).
In the best scenario, the taxi starts right at the passenger location and just
needs to drop them at the destination, which would be 20 - 1 = 19.
However, this is extremely unlikely. A more realistic maximum reward is around 14-15.
"""

def epsilon_greedy_policy(Q, state, epsilon):
    """
    Epsilon-greedy policy for action selection
    
    Args:
        Q: Q-value table
        state: Current state
        epsilon: Exploration probability
        
    Returns:
        Selected action
    """
    if np.random.random() < epsilon:
        return env.action_space.sample()  # Explore
    else:
        return np.argmax(Q[state])  # Exploit

def q_learning(n_episodes=5000, alpha=0.1, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
    """
    Trains an agent using Q-learning
    
    Args:
        n_episodes: Number of episodes to train
        alpha: Learning rate
        gamma: Discount factor
        epsilon_start: Starting exploration rate
        epsilon_end: Minimum exploration rate
        epsilon_decay: Exponential decay rate for exploration
        
    Returns:
        Trained Q-value table and statistics
    """
    # Initialize Q-table
    Q = np.zeros((n_states, n_actions))
    
    # Statistics
    rewards = []
    episodes_to_print = list(range(0, n_episodes, 100))  # Print every 100 episodes
    
    # Training loop
    epsilon = epsilon_start
    
    for episode in tqdm(range(n_episodes), desc="Q-learning Training"):
        state, _ = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
        while not done:
            # Select action using epsilon-greedy policy
            action = epsilon_greedy_policy(Q, state, epsilon)
            
            # Take action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Q-learning update
            best_next_action = np.argmax(Q[next_state])
            Q[state, action] += alpha * (reward + gamma * Q[next_state, best_next_action] - Q[state, action])
            
            state = next_state
            total_reward += reward
            step_count += 1
        
        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        
        # Store statistics
        rewards.append(total_reward)
        
        # Print progress periodically
        if episode in episodes_to_print or episode == n_episodes - 1:
            avg_reward = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
            print(f"Q-learning Episode {episode}: Avg Reward (last 100): {avg_reward:.2f}, Epsilon: {epsilon:.4f}")
    
    return Q, rewards

def sarsa(n_episodes=5000, alpha=0.1, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
    """
    Trains an agent using SARSA
    
    Args:
        n_episodes: Number of episodes to train
        alpha: Learning rate
        gamma: Discount factor
        epsilon_start: Starting exploration rate
        epsilon_end: Minimum exploration rate
        epsilon_decay: Exponential decay rate for exploration
        
    Returns:
        Trained Q-value table and statistics
    """
    # Initialize Q-table
    Q = np.zeros((n_states, n_actions))
    
    # Statistics
    rewards = []
    episodes_to_print = list(range(0, n_episodes, 100))  # Print every 100 episodes
    
    # Training loop
    epsilon = epsilon_start
    
    for episode in tqdm(range(n_episodes), desc="SARSA Training"):
        state, _ = env.reset()
        
        # Select action using epsilon-greedy policy
        action = epsilon_greedy_policy(Q, state, epsilon)
        
        done = False
        total_reward = 0
        step_count = 0
        
        while not done:
            # Take action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Select next action using epsilon-greedy policy (key difference from Q-learning)
            next_action = epsilon_greedy_policy(Q, next_state, epsilon)
            
            # SARSA update
            Q[state, action] += alpha * (reward + gamma * Q[next_state, next_action] - Q[state, action])
            
            state = next_state
            action = next_action
            total_reward += reward
            step_count += 1
        
        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        
        # Store statistics
        rewards.append(total_reward)
        
        # Print progress periodically
        if episode in episodes_to_print or episode == n_episodes - 1:
            avg_reward = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
            print(f"SARSA Episode {episode}: Avg Reward (last 100): {avg_reward:.2f}, Epsilon: {epsilon:.4f}")
    
    return Q, rewards

def evaluate_policy(Q, num_episodes=100, render_first_n=5):
    """
    Evaluates a policy derived from a Q-value table
    
    Args:
        Q: Q-value table
        num_episodes: Number of episodes to evaluate
        render_first_n: Number of episodes to render
        
    Returns:
        Average reward and statistics
    """
    rewards = []
    steps = []
    
    for i in range(num_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
        # Determine if we should render this episode
        render_this_episode = (i < render_first_n)
        
        while not done:
            # Select best action from Q-table
            action = np.argmax(Q[state])
            
            # Render if needed
            if render_this_episode:
                env.render()
                time.sleep(0.3)  # Slow down rendering for visibility
            
            # Take action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = next_state
            total_reward += reward
            step_count += 1
        
        rewards.append(total_reward)
        steps.append(step_count)
        
        # Print progress every 10 episodes
        if (i + 1) % 10 == 0:
            print(f"Evaluation Episode {i+1}/{num_episodes} - Avg Reward: {np.mean(rewards):.2f}")
    
    avg_reward = np.mean(rewards)
    avg_steps = np.mean(steps)
    
    # Calculate percentage of maximum possible reward (using 15 as an approximate maximum)
    # This is a rough estimate since the true maximum depends on the starting state
    max_possible_reward = 15
    percentage = (avg_reward / max_possible_reward) * 100
    
    print(f"\nEvaluation Results:")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Percentage of Max Reward: {percentage:.2f}%")
    print(f"Average Steps: {avg_steps:.2f}")
    
    return avg_reward, percentage, rewards

def plot_training_results(q_rewards, sarsa_rewards, window=100):
    """
    Plots the training results for both Q-learning and SARSA
    
    Args:
        q_rewards: Rewards from Q-learning
        sarsa_rewards: Rewards from SARSA
        window: Window size for moving average
    """
    # Create moving averages
    q_rewards_ma = pd.Series(q_rewards).rolling(window=window).mean()
    sarsa_rewards_ma = pd.Series(sarsa_rewards).rolling(window=window).mean()
    
    plt.figure(figsize=(12, 6))
    plt.plot(q_rewards_ma, label=f'Q-learning (MA{window})')
    plt.plot(sarsa_rewards_ma, label=f'SARSA (MA{window})')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(f'Moving Average Reward ({window} episodes)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('taxi_training_comparison.png')
    plt.show()

# Main execution
if __name__ == "__main__":
    print("Starting training for Q-Learning and SARSA in parallel...")
    
    # Hyperparameters
    n_episodes = 5000
    alpha = 0.1          # Learning rate
    gamma = 0.99         # Discount factor
    epsilon_start = 1.0  # Starting exploration rate
    epsilon_end = 0.01   # Minimum exploration rate
    epsilon_decay = 0.995  # Decay rate for exploration
    
    # Train agents
    print("\nTraining Q-learning agent...")
    q_table, q_rewards = q_learning(
        n_episodes=n_episodes,
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay
    )
    
    print("\nTraining SARSA agent...")
    sarsa_table, sarsa_rewards = sarsa(
        n_episodes=n_episodes,
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay
    )
    
    # Plot training results
    plot_training_results(q_rewards, sarsa_rewards)
    
    # Evaluate both policies
    print("\nEvaluating Q-learning policy...")
    q_avg_reward, q_percentage, q_eval_rewards = evaluate_policy(q_table)
    
    print("\nEvaluating SARSA policy...")
    sarsa_avg_reward, sarsa_percentage, sarsa_eval_rewards = evaluate_policy(sarsa_table)
    
    # Compare the two approaches
    print("\nComparison:")
    print(f"Q-learning Average Reward: {q_avg_reward:.2f} ({q_percentage:.2f}% of max)")
    print(f"SARSA Average Reward: {sarsa_avg_reward:.2f} ({sarsa_percentage:.2f}% of max)")
    
    if q_avg_reward > sarsa_avg_reward:
        print("Q-learning performed better in this experiment.")
    elif sarsa_avg_reward > q_avg_reward:
        print("SARSA performed better in this experiment.")
    else:
        print("Both algorithms performed equally well.")
    
    # Comparing with previous lab (assuming Q-learning was used previously)
    """
    Comparison with previous Q-learning implementation:
    
    1. Algorithm Comparison:
       - This implementation includes both Q-learning and SARSA for direct comparison.
       - Q-learning is an off-policy method that learns the optimal policy directly by always considering the best next action.
       - SARSA is an on-policy method that learns the policy it's actually following, which can be more conservative.
       
    2. Performance Analysis:
       - Q-learning typically converges to a more optimal policy in the long run but can be riskier during learning.
       - SARSA tends to be more conservative, potentially avoiding risky states that might lead to high rewards but also high penalties.
       - In environments with significant penalties for exploration (like cliff-walking), SARSA often performs better.
       - In the Taxi environment, the difference is usually smaller because the penalty structure is less severe.
       
    3. Learning Efficiency:
       - Both algorithms have similar computational requirements.
       - The convergence rate may differ based on the environment dynamics and hyperparameters.
       
    4. Exploration Strategy:
       - Both implementations use epsilon-greedy exploration.
       - The rate at which epsilon decays affects how quickly the agents transition from exploration to exploitation.
       
    5. Expected Results:
       - In the Taxi-v3 environment, Q-learning often performs slightly better in terms of average reward.
       - SARSA might show more consistent performance with less variance between episodes.
       - The specific results depend on the hyperparameters used and the random seed.
    """
    
    print("\nTraining and evaluation complete.")
    
    env.close()