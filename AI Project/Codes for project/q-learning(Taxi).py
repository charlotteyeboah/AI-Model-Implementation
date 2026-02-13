import gymnasium as gym
import numpy as np
import time
import os
import pickle
from IPython.display import clear_output

# --- PARAMETERS ---
alpha = 0.1  # Learning rate (will be reduced over time)
gamma = 0.99  # Discount factor
epsilon = 1.0  # Initial exploration rate
epsilon_min = 0.05  # Lower minimum exploration rate to allow slight exploration
epsilon_decay = 0.999  # Slower decay rate for better long-term learning
training_episodes = 100000  # Increased training episodes for better convergence
testing_episodes = 100  # Number of testing episodes
model_file = "taxi_qlearning_table.pkl"  # Changed filename
use_existing_model = False  # Change to True to load a pre-trained model

# --- ENVIRONMENT SETUP ---
env = gym.make("Taxi-v3")
n_states = env.observation_space.n
n_actions = env.action_space.n

# Initialize Q-table
q_table = np.zeros((n_states, n_actions))

# Maximum possible reward per episode: 20 (picking up and dropping off passenger optimally)
max_possible_reward = 20

# --- HELPER FUNCTIONS ---
def choose_action(state, epsilon):
    return np.random.choice(n_actions) if np.random.rand() < epsilon else np.argmax(q_table[state])

# --- TRAINING PHASE ---
if use_existing_model and os.path.exists(model_file):
    with open(model_file, "rb") as f:
        q_table = pickle.load(f)
    print("Model loaded from", model_file)
else:
    for episode in range(training_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            # Choose action using epsilon-greedy policy
            action = choose_action(state, epsilon)
            
            # Take action and observe the next state and reward
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Q-Learning update rule: Q(s,a) += α * [r + γ * max_a' Q(s',a') - Q(s,a)]
            q_table[state, action] += alpha * (
                reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
            )
            
            state = next_state
            total_reward += reward

        # Reduce learning rate gradually over time
        alpha = max(0.01, alpha * 0.999)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if (episode + 1) % 100 == 0:
            print(f"Training Episode {episode + 1}, Reward: {total_reward}, Epsilon: {epsilon:.4f}, Alpha: {alpha:.4f}")

    with open(model_file, "wb") as f:
        pickle.dump(q_table, f)
    print("Model saved to", model_file)

env.close()

# --- TESTING PHASE ---
env = gym.make("Taxi-v3", render_mode="human")
total_rewards = []
for episode in range(testing_episodes):
    state, _ = env.reset()
    done = False
    total_reward = 0
    
    while not done:
        if episode < 5:
            clear_output(wait=True)
            env.render()
            time.sleep(0.5)
        
        # Always choose the best action during testing
        action = np.argmax(q_table[state])
        next_state, reward, terminated, truncated, _ = env.step(action)
        state = next_state
        done = terminated or truncated
        total_reward += reward
    
    total_rewards.append(total_reward)
    if (episode + 1) % 10 == 0:
        print(f"Test Episode {episode + 1}, Reward: {total_reward}")

env.close()

# Calculate and print average reward as a percentage of max possible reward
average_test_reward = np.mean(total_rewards)
performance_percentage = (average_test_reward / max_possible_reward) * 100
print(f"Average Test Reward: {average_test_reward:.2f}")
print(f"Performance: {performance_percentage:.2f}% of max possible reward")

# --- COMPARISON WITH SARSA ---
"""
Comparison with SARSA Implementation:
1. **Q-Learning** is off-policy and uses max Q-value for next state, while **SARSA** follows the actual policy during learning.
2. Q-Learning typically converges faster to optimal policies in deterministic environments.
3. Q-Learning can be more aggressive in learning, while SARSA tends to be more conservative.
4. Q-Learning may be less stable in stochastic environments but often finds more optimal policies.
5. With the same hyperparameters, Q-Learning might achieve higher reward but with more variance.
6. The main algorithmic difference is in the update rule:
   - SARSA: Q(s,a) += α * [r + γ * Q(s',a') - Q(s,a)] (where a' is selected by policy)
   - Q-Learning: Q(s,a) += α * [r + γ * max_a' Q(s',a') - Q(s,a)]
"""