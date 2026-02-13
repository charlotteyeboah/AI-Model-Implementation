import numpy as np
import gymnasium as gym  # use 'gym' instead if you’re on classic Gym
import matplotlib
matplotlib.use('Agg')  # Avoid GUI and Qt warnings
import matplotlib.pyplot as plt

def train_taxi(env_name="Taxi-v3", episodes=5000, alpha=0.1, gamma=0.99,
               epsilon=1.0, epsilon_decay=0.9995, min_epsilon=0.01,
               method="q_learning"):
    env = gym.make(env_name)
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    rewards = []

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0

        if method == "sarsa":
            action = choose_action(state, q_table, epsilon, env.action_space.n)

        while not done:
            if method == "q_learning":
                action = choose_action(state, q_table, epsilon, env.action_space.n)

            next_state, reward, done, _, _ = env.step(action)
            next_action = choose_action(next_state, q_table, epsilon, env.action_space.n)

            if method == "q_learning":
                td_target = reward + gamma * np.max(q_table[next_state])
            elif method == "sarsa":
                td_target = reward + gamma * q_table[next_state][next_action]

            td_error = td_target - q_table[state][action]
            q_table[state][action] += alpha * td_error

            state = next_state
            if method == "sarsa":
                action = next_action

            total_reward += reward

        rewards.append(total_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)

    env.close()
    return q_table, rewards

def choose_action(state, q_table, epsilon, n_actions):
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    return np.argmax(q_table[state])

def plot_rewards(rewards, method):
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, label='Reward per Episode')
    plt.title(f"{method.upper()} Learning Curve - Taxi-v3")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{method}_rewards.png")  # Save plot to file
    print(f"Plot saved as '{method}_rewards.png'")

# Run for Q-Learning or SARSA
if __name__ == "__main__":
    method = "q_learning"  # Change to "sarsa" as needed
    q_table, rewards = train_taxi(method=method)
    plot_rewards(rewards, method)
