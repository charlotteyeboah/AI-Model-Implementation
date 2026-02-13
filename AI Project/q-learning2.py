
import numpy as np
import gym
import random
import pickle
import matplotlib.pyplot as plt

# Initialize Taxi environment
env = gym.make("Taxi-v3")

# Q-table initialization
q_table_qlearning = np.zeros([env.observation_space.n, env.action_space.n])
q_table_sarsa = np.zeros([env.observation_space.n, env.action_space.n])

# Hyperparameters
alpha = 0.1  # Learning rate
gamma = 0.99  # Discount factor
epsilon = 1.0  # Initial exploration rate
epsilon_min = 0.1  # Minimum epsilon
epsilon_decay = 0.999  # Decay rate per episode
num_episodes = 50000  # Total training episodes

# Track performance
q_learning_rewards = []
sarsa_rewards = []

# Training Q-learning & SARSA
for episode in range(num_episodes):
    state = env.reset()[0]  # Reset environment
    done = False
    total_reward_qlearning = 0
    total_reward_sarsa = 0

    # Choose initial action using ε-greedy (for SARSA)
    action_sarsa = np.argmax(q_table_sarsa[state]) if random.uniform(0, 1) > epsilon else env.action_space.sample()

    while not done:
        # Q-learning action selection (ε-greedy)
        action_qlearning = np.argmax(q_table_qlearning[state]) if random.uniform(0, 1) > epsilon else env.action_space.sample()

        # Take action for both Q-learning and SARSA
        next_state, reward, done, _, _ = env.step(action_qlearning)
        
        # Q-learning update
        q_table_qlearning[state, action_qlearning] += alpha * (reward + gamma * np.max(q_table_qlearning[next_state]) - q_table_qlearning[state, action_qlearning])

        # SARSA update
        next_action_sarsa = np.argmax(q_table_sarsa[next_state]) if random.uniform(0, 1) > epsilon else env.action_space.sample()
        q_table_sarsa[state, action_sarsa] += alpha * (reward + gamma * q_table_sarsa[next_state, next_action_sarsa] - q_table_sarsa[state, action_sarsa])
        action_sarsa = next_action_sarsa  # Update SARSA action

        # Accumulate rewards
        total_reward_qlearning += reward
        total_reward_sarsa += reward

        state = next_state

    # Track rewards for plotting
    q_learning_rewards.append(total_reward_qlearning)
    sarsa_rewards.append(total_reward_sarsa)

    # Decay epsilon
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    # Print progress every 1000 episodes
    if episode % 1000 == 0:
        print(f"Episode {episode}: Q-learning Reward = {total_reward_qlearning}, SARSA Reward = {total_reward_sarsa}, Epsilon = {epsilon:.4f}")

# Save Q-tables
with open("taxi_qlearning_table.pkl", "wb") as f:
    pickle.dump(q_table_qlearning, f)

with open("taxi_sarsa_table.pkl", "wb") as f:
    pickle.dump(q_table_sarsa, f)

print("Training complete! Models saved.")

# Plot rewards
plt.figure(figsize=(10, 5))
plt.plot(q_learning_rewards, label="Q-learning", alpha=0.6)
plt.plot(sarsa_rewards, label="SARSA", alpha=0.6)
plt.xlabel("Episodes")
plt.ylabel("Total Reward")
plt.legend()
plt.title("Q-learning vs SARSA Performance")
plt.show()

# Testing trained model
num_test_episodes = 100
test_rewards_qlearning = []
test_rewards_sarsa = []

for _ in range(num_test_episodes):
    state = env.reset()[0]
    done = False
    total_reward_qlearning = 0
    total_reward_sarsa = 0

    while not done:
        action_qlearning = np.argmax(q_table_qlearning[state])
        next_state, reward, done, _, _ = env.step(action_qlearning)
        total_reward_qlearning += reward
        state = next_state

    test_rewards_qlearning.append(total_reward_qlearning)

for _ in range(num_test_episodes):
    state = env.reset()[0]
    done = False
    total_reward_sarsa = 0

    while not done:
        action_sarsa = np.argmax(q_table_sarsa[state])
        next_state, reward, done, _, _ = env.step(action_sarsa)
        total_reward_sarsa += reward
        state = next_state

    test_rewards_sarsa.append(total_reward_sarsa)

# Print results
print(f"Q-learning Average Test Reward: {np.mean(test_rewards_qlearning):.2f}")
print(f"SARSA Average Test Reward: {np.mean(test_rewards_sarsa):.2f}")
