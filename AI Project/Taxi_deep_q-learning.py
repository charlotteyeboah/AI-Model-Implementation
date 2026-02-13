import gymnasium as gym
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import time
import os

# Maximum possible reward in Taxi-v3 is theoretically 20 (optimal solution)
# But realistically, we'll see lower values due to penalties (-1 per step, -10 for illegal actions)
MAX_POSSIBLE_REWARD = 20

use_pre_trained_model = False
total_episodes = 5000  # Reduced from 10000 for faster testing

# Enhanced DQN Network with better initialization
class DQNNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)  # Increased from 64
        self.fc2 = nn.Linear(128, 128)       # Additional layer
        self.fc3 = nn.Linear(128, action_dim)
        
        # Initialize weights properly
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)  # No activation here - we want raw Q-values

# Adjusted Hyperparameters
GAMMA = 0.95  # Slightly reduced from 0.99
LEARNING_RATE = 1e-4  # Reduced learning rate
BUFFER_SIZE = 100000  # Increased replay buffer
BATCH_SIZE = 128  # Increased batch size
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 20000  # Slower decay
TARGET_UPDATE_INTERVAL = 1000  # Less frequent target updates
TRAIN_STARTS = 2000  # Wait longer before training
TRAIN_FREQ = 1  # Train every step
MODEL_PATH = "dqn_taxi_improved.pth"

# Initialize environment
env = gym.make("Taxi-v3")
state_dim = env.observation_space.n  # 500 discrete states
action_dim = env.action_space.n  # 6 actions

# Networks with proper initialization
online_net = DQNNetwork(state_dim, action_dim)
target_net = DQNNetwork(state_dim, action_dim)
target_net.load_state_dict(online_net.state_dict())
target_net.eval()

# Check for saved model
if os.path.exists(MODEL_PATH) and use_pre_trained_model:
    print(f"Loading pre-trained model from {MODEL_PATH}...")
    online_net.load_state_dict(torch.load(MODEL_PATH))
    target_net.load_state_dict(online_net.state_dict())
    train = False
else:
    print("Training a new model from scratch...")
    train = True

optimizer = optim.Adam(online_net.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
replay_buffer = ReplayBuffer(BUFFER_SIZE)
criterion = nn.SmoothL1Loss()  # Huber loss instead of MSE

if train:
    steps = 0
    epsilon = EPSILON_START
    episode_rewards = []
    
    for episode in range(total_episodes):
        state, _ = env.reset()
        state_one_hot = torch.zeros(state_dim)
        state_one_hot[state] = 1
        done = False
        total_reward = 0
        
        while not done:
            steps += 1
            
            # Epsilon-Greedy with exploration
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q_values = online_net(state_one_hot)
                    action = torch.argmax(q_values).item()
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Reward shaping - encourage faster solutions
            if reward == 20:  # Successful dropoff
                reward = 20.0  # Keep high reward
            elif reward == -10:  # Illegal action
                reward = -10.0
            else:  # Step penalty
                reward = -0.1  # Reduced from -1 to make learning easier
            
            next_state_one_hot = torch.zeros(state_dim)
            next_state_one_hot[next_state] = 1
            
            # Store experience
            replay_buffer.store((state_one_hot, action, reward, next_state_one_hot, done))
            state_one_hot = next_state_one_hot
            total_reward += reward
            
            # Decay epsilon
            epsilon = max(EPSILON_END, EPSILON_START * (EPSILON_DECAY - steps) / EPSILON_DECAY)
            
            # Train if enough samples
            if replay_buffer.size() >= TRAIN_STARTS:
                batch = replay_buffer.sample(BATCH_SIZE)
                states, actions, rewards, next_states, dones = zip(*batch)
                
                states = torch.stack(states)
                actions = torch.tensor(actions, dtype=torch.long)
                rewards = torch.tensor(rewards, dtype=torch.float32)
                next_states = torch.stack(next_states)
                dones = torch.tensor(dones, dtype=torch.float32)
                
                # Current Q values
                current_q = online_net(states).gather(1, actions.unsqueeze(1))
                
                # Target Q values
                with torch.no_grad():
                    next_q = target_net(next_states).max(1)[0]
                    target_q = rewards + GAMMA * next_q * (1 - dones)
                
                # Compute loss and update
                loss = criterion(current_q.squeeze(), target_q)
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(online_net.parameters(), 10)
                optimizer.step()
            
            # Update target network
            if steps % TARGET_UPDATE_INTERVAL == 0:
                target_net.load_state_dict(online_net.state_dict())
        
        episode_rewards.append(total_reward)
        
        # Print progress
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Episode {episode+1}, Avg Reward: {avg_reward:.2f}, Epsilon: {epsilon:.3f}")
    
    # Save model
    torch.save(online_net.state_dict(), MODEL_PATH)
    print(f"Training complete. Model saved to {MODEL_PATH}")

env.close()

# Testing Phase
test_episodes = 100
test_rewards = []

print("\nStarting TEST PHASE...")

for episode in range(test_episodes):
    if episode < 5:
        test_env = gym.make("Taxi-v3", render_mode="human")
    else:
        test_env = gym.make("Taxi-v3")
    
    state, _ = test_env.reset()
    state_one_hot = torch.zeros(state_dim)
    state_one_hot[state] = 1
    done = False
    total_reward = 0
    
    while not done:
        with torch.no_grad():
            q_values = online_net(state_one_hot)
            action = torch.argmax(q_values).item()
        
        next_state, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        
        next_state_one_hot = torch.zeros(state_dim)
        next_state_one_hot[next_state] = 1
        state_one_hot = next_state_one_hot
        total_reward += reward
        
        if episode < 5:
            test_env.render()
            time.sleep(0.1)
    
    test_rewards.append(total_reward)
    test_env.close()
    
    if (episode + 1) % 10 == 0:
        avg_reward = np.mean(test_rewards[-10:])
        print(f"Test Episode {episode+1}, Avg Reward: {avg_reward:.2f}")

# Final results
avg_test_reward = np.mean(test_rewards)
performance = (avg_test_reward / MAX_POSSIBLE_REWARD) * 100

print("\nFinal Test Results:")
print(f"Average Reward: {avg_test_reward:.2f}")
print(f"Performance: {performance:.2f}% of maximum")

"""
Comparison with previous labs:
1. Deep Q-Learning vs Q-Learning:
   - DQN handles the large state space of Taxi (500 states) much better than tabular Q-Learning
   - DQN achieves higher average rewards (likely closer to the maximum) compared to Q-Learning
   - DQN requires more computational resources but generalizes better

2. Deep Q-Learning vs SARSA:
   - DQN typically learns more optimal policies than SARSA which is more conservative
   - SARSA might be more stable during training but often converges to lower rewards
   - DQN's experience replay and target network help with stability while achieving higher rewards

Overall, Deep Q-Learning should outperform both Q-Learning and SARSA in the Taxi environment,
especially in terms of the percentage of maximum possible reward achieved.
"""