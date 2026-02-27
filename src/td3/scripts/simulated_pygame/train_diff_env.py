import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import random
from datetime import datetime
import sys

# Add current dir to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from velodyne_diff_env import VelodyneDiffEnv

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Replay Buffer implementation matching the one used in train_velodyne
class ReplayBuffer(object):
    def __init__(self, max_size=1e6):
        self.storage = []
        self.max_size = max_size
        self.ptr = 0

    def add(self, data):
        if len(self.storage) < self.max_size:
            self.storage.append(data)
        else:
            self.storage[int(self.ptr)] = data
        self.ptr = (self.ptr + 1) % self.max_size

    def sample(self, batch_size):
        ind = np.random.randint(0, len(self.storage), size=batch_size)
        x, y, u, r, d = [], [], [], [], []

        for i in ind:
            X, Y, U, R, D = self.storage[i]
            x.append(np.array(X, copy=False))
            y.append(np.array(Y, copy=False))
            u.append(np.array(U, copy=False))
            r.append(np.array(R, copy=False))
            d.append(np.array(D, copy=False))

        return np.array(x), np.array(y), np.array(u), np.array(r).reshape(-1, 1), np.array(d).reshape(-1, 1)

# Actor Network matching train_velodyne_node.py
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.layer_1 = nn.Linear(state_dim, 800)
        self.layer_2 = nn.Linear(800, 600)
        self.layer_3 = nn.Linear(600, action_dim)
        self.tanh = nn.Tanh()

    def forward(self, s):
        s = F.relu(self.layer_1(s))
        s = F.relu(self.layer_2(s))
        a = self.tanh(self.layer_3(s))
        return a

# Critic Network matching train_velodyne_node.py
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # Q1 architecture
        self.layer_1 = nn.Linear(state_dim, 800)
        self.layer_2_s = nn.Linear(800, 600)
        self.layer_2_a = nn.Linear(action_dim, 600)
        self.layer_3 = nn.Linear(600, 1)

        # Q2 architecture
        self.layer_4 = nn.Linear(state_dim, 800)
        self.layer_5_s = nn.Linear(800, 600)
        self.layer_5_a = nn.Linear(action_dim, 600)
        self.layer_6 = nn.Linear(600, 1)

    def forward(self, s, a):
        s1 = F.relu(self.layer_1(s))
        s1 = F.relu(self.layer_2_s(s1) + self.layer_2_a(a))
        q1 = self.layer_3(s1)

        s2 = F.relu(self.layer_4(s))
        s2 = F.relu(self.layer_5_s(s2) + self.layer_5_a(a))
        q2 = self.layer_6(s2)
        return q1, q2

# TD3 Algorithm Class
class TD3(object):
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim).to(device)
        self.actor_target = Actor(state_dim, action_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)

        self.max_action = max_action
        self.iter_count = 0

    def get_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, replay_buffer, iterations, batch_size=100, discount=1, tau=0.005, policy_noise=0.2, noise_clip=0.5, policy_freq=2):
        for it in range(iterations):
            # Sample replay buffer
            x, y, u, r, d = replay_buffer.sample(batch_size)
            state = torch.FloatTensor(x).to(device)
            next_state = torch.FloatTensor(y).to(device)
            action = torch.FloatTensor(u).to(device)
            reward = torch.FloatTensor(r).to(device)
            done = torch.FloatTensor(d).to(device)

            # Select action according to policy and add clipped noise
            noise = torch.FloatTensor(u).data.normal_(0, policy_noise).to(device)
            noise = noise.clamp(-noise_clip, noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

            # Compute the target Q value
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + ((1 - done) * discount * target_Q).detach()

            # Get current Q estimates
            current_Q1, current_Q2 = self.critic(state, action)

            # Compute critic loss
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

            # Optimize the critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            # Delayed policy updates
            if it % policy_freq == 0:
                # Compute actor loss
                actor_loss = -self.critic(state, self.actor(state))[0].mean()

                # Optimize the actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                # Update the frozen target models
                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

        self.iter_count += 1

    def save(self, filename, directory):
        if not os.path.exists(directory):
            os.makedirs(directory)
        torch.save(self.actor.state_dict(), "%s/%s_actor.pth" % (directory, filename))
        torch.save(self.critic.state_dict(), "%s/%s_critic.pth" % (directory, filename))

    def load(self, filename, directory):
        self.actor.load_state_dict(torch.load("%s/%s_actor.pth" % (directory, filename)))
        self.critic.load_state_dict(torch.load("%s/%s_critic.pth" % (directory, filename)))

if __name__ == "__main__":
    # Hyperparameters from train_velodyne_node.py
    seed = 0
    max_episodes = 10000
    max_timesteps = 500000
    expl_noise = 1.0 # Increased from 0.5
    expl_decay_steps = 100000 # Faster decay
    expl_min = 0.1
    batch_size = 128 # Increased for stability with normalized inputs
    discount = 0.99 # Lowered from 0.99999 for faster feedback
    tau = 0.005
    policy_noise = 0.2
    noise_clip = 0.5
    policy_freq = 2
    buffer_size = 1e6
    save_freq = 5e3
    
    file_name = "td3_pygame_diff_" + datetime.now().strftime("%y%m%d_%H%M%S")
    results_dir = "./pytorch_models"
    log_dir = "./runs/" + file_name

    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    # Create Env
    env = VelodyneDiffEnv(render_mode=None)
    
    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    state_dim = 44
    action_dim = 2
    max_action = 1.0

    network = TD3(state_dim, action_dim, max_action)
    replay_buffer = ReplayBuffer(buffer_size)
    writer = SummaryWriter(log_dir=log_dir)

    timestep = 0
    episode_num = 0
    
    while timestep < max_timesteps:
        state, _ = env.reset()
        episode_reward = 0
        episode_timesteps = 0
        done = False
        
        while not done:
            # Exploration noise
            if timestep < 1000: # Warmup
                action = env.action_space.sample()
            else:
                action = network.get_action(np.array(state))
                noise = np.random.normal(0, expl_noise, size=action_dim)
                action = (action + noise).clip(-max_action, max_action)
            
            # Step
            next_state, reward, terminated, truncated, info = env.step(action)
            
            # Special Timeout Reward matching original script
            if truncated and not terminated:
                reward = -100.0
            
            done = terminated or truncated
            
            # Add to buffer
            replay_buffer.add((state, next_state, action, reward, float(terminated)))
            
            state = next_state
            episode_reward += reward
            episode_timesteps += 1
            timestep += 1
            
            # Decay noise
            if timestep > 1000:
                expl_noise = max(expl_min, expl_noise - (0.5 - expl_min) / expl_decay_steps)
            
            # Train
            if timestep > 1000:
                network.train(replay_buffer, 1, batch_size, discount, tau, policy_noise, noise_clip, policy_freq)
            
            # Save
            if timestep % save_freq == 0:
                network.save(file_name, results_dir)
                print(f"Model saved at timestep {timestep}")

        episode_num += 1
        print(f"Episode {episode_num}: Reward {episode_reward:.2f}, Timesteps {episode_timesteps}, Noise {expl_noise:.2f}")
        writer.add_scalar("Episode Reward", episode_reward, episode_num)
        writer.add_scalar("Timesteps", episode_timesteps, episode_num)

    env.close()
