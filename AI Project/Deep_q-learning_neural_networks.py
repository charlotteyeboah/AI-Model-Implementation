import gymnasium as gym
import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

# Hyperparameters
EPISODES = 1000
TEST_EPISODES = 100
GAMMA = 0.99
LR = 0.001
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995
BATCH_SIZE = 64
MEMORY_SIZE = 10000
TARGET_UPDATE = 10  # update target network every 10 episodes

# Initialize environment
env = gym.make("Taxi-v3")
state_space = env.observation_space.n  # 500
action_space = env.action_space.n      # 6

# One-hot encoding function
def preprocess_state(state):
    one_hot = np.zeros(state_space)
    one_hot[state] = 1
    return torch.tensor([one_hot], dtype=torch.float32).to(device)

# Deep Q-Network
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)

# Replay Buffer
class ReplayBuffer:
    def __init__(self, size):
        self.buffer = deque(maxlen=size)

    def push(self, experience):
        self.buffer.append(experience)

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize networks
policy_net = DQN(state_space, action_space).to(device)
target_net = DQN(state_space, action_space).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = ReplayBuffer(MEMORY_SIZE)

epsilon = EPSILON_START

# Training loop
for episode in range(EPISODES):
    state, _ = env.reset()
    total_reward = 0
    done = False

    while not done:
        # ε-greedy action selection
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_vals = policy_net(preprocess_state(state))
                action = torch.argmax(q_vals).item()

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        memory.push((state, action, reward, next_state, done))
        state = next_state
        total_reward += reward

        # Sample and train
        if len(memory) >= BATCH_SIZE:
            batch = memory.sample(BATCH_SIZE)
            states, actions, rewards, next_states, dones = zip(*batch)

            states = torch.cat([preprocess_state(s) for s in states])
            actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1).to(device)
            rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(device)
            next_states = torch.cat([preprocess_state(s) for s in next_states])
            dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(device)

            q_values = policy_net(states).gather(1, actions)
            with torch.no_grad():
                next_q = target_net(next_states).max(1)[0].unsqueeze(1)
                target = rewards + GAMMA * next_q * (1 - dones)

            loss = nn.MSELoss()(q_values, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Decay ε and update target net
    epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
    if (episode + 1) % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())

    if (episode + 1) % 100 == 0:
        print(f"Episode {episode+1}, Total Reward: {total_reward}, Epsilon: {epsilon:.2f}")

# --- TESTING PHASE ---
print("\nTesting agent...")
total_test_reward = 0
max_reward = 20  # Maximum possible reward per episode

for _ in range(TEST_EPISODES):
    state, _ = env.reset()
    done = False
    episode_reward = 0

    while not done:
        with torch.no_grad():
            q_vals = policy_net(preprocess_state(state))
            action = torch.argmax(q_vals).item()

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        state = next_state
        episode_reward += reward

    total_test_reward += episode_reward

average_reward = total_test_reward / TEST_EPISODES
performance = (average_reward / max_reward) * 100

print(f"\nAverage Test Reward: {average_reward:.2f}")
print(f"Performance as % of Max Reward: {performance:.2f}%")

# --- COMMENT FOR REPORT ---
# The maximum reward per episode in Taxi-v3 is +20 (successful drop-off via optimal path).
# This program reports the average reward over 100 test episodes as a % of that maximum.

