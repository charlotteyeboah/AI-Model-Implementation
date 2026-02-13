import gymnasium as gym
import numpy as np
import random
import time

# Environment Setup
env = gym.make("Taxi-v3")

# Q-Learning Hyperparameters
alpha = 0.1          # Learning rate
gamma = 0.99         # Discount factor
epsilon = 1.0        # Exploration rate
min_epsilon = 0.01
decay_rate = 0.995
episodes = 1000
max_steps = 100  # Max steps per episode

# Initialize Q-Tables
q_table_q = np.zeros((env.observation_space.n, env.action_space.n))
q_table_sarsa = np.zeros((env.observation_space.n, env.action_space.n))


# Epsilon-Greedy Policy
def choose_action(state, q_table):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()
    return np.argmax(q_table[state])


# Training Function
def train(agent_name, q_table, is_sarsa=False):
    global epsilon
    print(f"\nTraining {agent_name}...")

    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        done = False
        total_reward = 0

        action = choose_action(state, q_table)

        for _ in range(max_steps):
            next_state, reward, done, truncated, _ = env.step(action)
            next_action = choose_action(next_state, q_table)

            if is_sarsa:
                # SARSA Update
                q_table[state][action] += alpha * (reward + gamma * q_table[next_state][next_action] - q_table[state][action])
            else:
                # Q-Learning Update
                q_table[state][action] += alpha * (reward + gamma * np.max(q_table[next_state]) - q_table[state][action])

            state = next_state
            action = next_action if is_sarsa else choose_action(state, q_table)
            total_reward += reward

            if done or truncated:
                break

        epsilon = max(min_epsilon, epsilon * decay_rate)

        if episode % 100 == 0:
            print(f"{agent_name} Episode: {episode} Reward: {total_reward}")


# Testing Function (Render Environment)
def test(agent_name, q_table):
    print(f"\nTesting {agent_name}...")
    test_env = gym.make("Taxi-v3", render_mode="human")
    rewards = []

    for episode in range(1, 101):
        state, _ = test_env.reset()
        total_reward = 0
        done = False

        while not done:
            action = np.argmax(q_table[state])
            next_state, reward, done, truncated, _ = test_env.step(action)
            total_reward += reward
            state = next_state
            time.sleep(0.1)  # Slow down rendering for visibility

        rewards.append(total_reward)

        if episode % 10 == 0:
            print(f"{agent_name} Test Episode: {episode} Reward: {total_reward}")

    avg_reward = np.mean(rewards)
    print(f"\n{agent_name} Average Reward over 100 Test Episodes: {avg_reward}")
    print(f"As Percentage of Maximum Reward: {avg_reward / 20 * 100}%")


# Run Program
if __name__ == "__main__":
    # Train both Agents
    train("Q-Learning", q_table_q)
    epsilon = 1.0  # Reset epsilon for fair SARSA training
    train("SARSA", q_table_sarsa, is_sarsa=True)

    # Test both Agents
    test("Q-Learning", q_table_q)
    test("SARSA", q_table_sarsa)
