import gymnasium as gym
import numpy as np
import random

# Create Taxi Environment
env = gym.make('Taxi-v3', render_mode=None)

# Environment details
state_space_size = env.observation_space.n
action_space_size = env.action_space.n

# Hyperparameters
alpha = 0.1       # Learning rate
gamma = 0.99      # Discount factor
epsilon = 1.0     # Initial exploration rate
epsilon_decay = 0.995
min_epsilon = 0.01
episodes = 1000
max_steps = 100

# Initialize Q-tables for Q-Learning and SARSA
q_table_q = np.zeros((state_space_size, action_space_size))
q_table_sarsa = np.zeros((state_space_size, action_space_size))

def epsilon_greedy(state, q_table):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(q_table[state, :])

def train_q_learning():
    global epsilon
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_rewards = 0

        for step in range(max_steps):
            action = epsilon_greedy(state, q_table_q)
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_rewards += reward

            q_table_q[state, action] += alpha * (reward + gamma * np.max(q_table_q[next_state, :]) - q_table_q[state, action])

            state = next_state
            if terminated or truncated:
                break

        epsilon = max(min_epsilon, epsilon * epsilon_decay)

        if episode % 100 == 0:
            print(f"Q-Learning Episode: {episode} Reward: {total_rewards}")

def train_sarsa():
    global epsilon
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        action = epsilon_greedy(state, q_table_sarsa)
        total_rewards = 0

        for step in range(max_steps):
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_rewards += reward

            next_action = epsilon_greedy(next_state, q_table_sarsa)

            q_table_sarsa[state, action] += alpha * (reward + gamma * q_table_sarsa[next_state, next_action] - q_table_sarsa[state, action])

            state, action = next_state, next_action

            if terminated or truncated:
                break

        epsilon = max(min_epsilon, epsilon * epsilon_decay)

        if episode % 100 == 0:
            print(f"SARSA Episode: {episode} Reward: {total_rewards}")

def test(q_table, name):
    test_episodes = 100
    total_rewards = []

    for episode in range(1, test_episodes + 1):
        test_env = gym.make('Taxi-v3', render_mode='human') if episode <= 5 else env
        state, _ = test_env.reset()
        rewards = 0

        for step in range(max_steps):
            action = np.argmax(q_table[state, :])
            next_state, reward, terminated, truncated, _ = test_env.step(action)
            rewards += reward
            state = next_state

            if terminated or truncated:
                break

        total_rewards.append(rewards)

        if episode % 10 == 0:
            print(f"{name} Test Episode: {episode} Reward: {rewards}")

    avg_reward = np.mean(total_rewards)
    print(f"\n{name} Average Reward over 100 Test Episodes: {avg_reward}")
    print(f"As Percentage of Maximum Reward: {(avg_reward / 20) * 100}%")

if __name__ == "__main__":
    print("Training Q-Learning...")
    train_q_learning()

    print("\nTraining SARSA...")
    train_sarsa()

    print("\nTesting Q-Learning...")
    test(q_table_q, "Q-Learning")

    print("\nTesting SARSA...")
    test(q_table_sarsa, "SARSA")
