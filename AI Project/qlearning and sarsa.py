import gymnasium as gym
import numpy as np

# Environment Setup
env_name = "Taxi-v3"
train_env = gym.make(env_name)
test_env = gym.make(env_name, render_mode="human")

# Hyperparameters
alpha = 0.1  # Learning rate
gamma = 0.99  # Discount factor
epsilon = 1.0  # Initial exploration rate
epsilon_decay = 0.995
epsilon_min = 0.01
num_train_episodes = 1000
num_test_episodes = 100

# Initialize Q-tables
q_table_q = np.zeros((train_env.observation_space.n, train_env.action_space.n))
q_table_sarsa = np.zeros_like(q_table_q)

# Epsilon-greedy action selection
def choose_action(state, q_table):
    if np.random.uniform(0, 1) < epsilon:
        return train_env.action_space.sample()
    return np.argmax(q_table[state])

# Training Phase
print("Starting Training Phase...")
for episode in range(1, num_train_episodes + 1):
    state, _ = train_env.reset()
    done = False

    action_q = choose_action(state, q_table_q)
    action_sarsa = choose_action(state, q_table_sarsa)

    while not done:
        # Q-learning
        next_state, reward, terminated, truncated, _ = train_env.step(action_q)
        done = terminated or truncated

        q_table_q[state, action_q] += alpha * (
            reward + gamma * np.max(q_table_q[next_state]) - q_table_q[state, action_q]
        )

        # SARSA
        next_action_sarsa = choose_action(next_state, q_table_sarsa)
        q_table_sarsa[state, action_sarsa] += alpha * (
            reward + gamma * q_table_sarsa[next_state, next_action_sarsa] - q_table_sarsa[state, action_sarsa]
        )

        state = next_state
        action_q = choose_action(state, q_table_q)
        action_sarsa = next_action_sarsa

    global epsilon
    epsilon = max(epsilon * epsilon_decay, epsilon_min)

    if episode % 100 == 0:
        print(f"Episode {episode} completed.")

# Testing Phase
print("\nStarting Testing Phase...")
epsilon = 0  # No exploration during testing

def test_agent(q_table, method_name):
    total_rewards = []

    for episode in range(1, num_test_episodes + 1):
        state, _ = test_env.reset()
        done = False
        total_reward = 0

        while not done:
            action = np.argmax(q_table[state])
            next_state, reward, terminated, truncated, _ = test_env.step(action)
            done = terminated or truncated
            total_reward += reward
            state = next_state

        total_rewards.append(total_reward)

        if episode % 10 == 0:
            print(f"{method_name} Test Episode {episode}: Reward = {total_reward}")

    avg_reward = np.mean(total_rewards)
    max_reward = 20  # Optimal reward per episode
    percentage = (avg_reward / max_reward) * 100

    print(f"\n{method_name} Average Reward over {num_test_episodes} episodes: {avg_reward:.2f} ({percentage:.2f}% of Max Reward)")

# Test both algorithms
test_agent(q_table_q, "Q-Learning")
test_agent(q_table_sarsa, "SARSA")

train_env.close()
test_env.close()
