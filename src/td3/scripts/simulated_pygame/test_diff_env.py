import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import time

# Add current dir to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from velodyne_diff_env import VelodyneDiffEnv

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Actor Network matching train_diff_env.py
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

def get_latest_model(models_dir):
    pattern = os.path.join(models_dir, "*_actor.pth")
    files = glob.glob(pattern)
    if not files:
        return None
    latest_file = max(files, key=os.path.getmtime)
    # Return base name without suffix
    return os.path.basename(latest_file).replace("_actor.pth", "")

def evaluate(num_trials=50, render=True):
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pytorch_models")
    model_name = get_latest_model(models_dir)
    
    if model_name is None:
        print(f"No models found in {models_dir}")
        return

    print(f"Loading model: {model_name}")
    state_dim = 44
    action_dim = 2
    max_action = 1.0
    
    actor = Actor(state_dim, action_dim).to(device)
    actor.load_state_dict(torch.load(os.path.join(models_dir, f"{model_name}_actor.pth"), map_location=device))
    actor.eval()

    env = VelodyneDiffEnv(render_mode="human" if render else None)
    
    successes = 0
    collisions = 0
    timeouts = 0
    total_rewards = []
    total_steps = []

    print(f"\nEvaluating for {num_trials} trials...")
    
    for i in range(num_trials):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        done = False
        
        while not done:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(device)
                action = actor(state_tensor).cpu().data.numpy().flatten()
            
            state, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            
            if terminated:
                if info.get("reached", False):
                    successes += 1
                    status = "SUCCESS"
                else:
                    collisions += 1
                    status = "COLLISION"
                done = True
            elif truncated:
                timeouts += 1
                status = "TIMEOUT"
                done = True

        total_rewards.append(episode_reward)
        total_steps.append(steps)
        print(f"Trial {i+1:2d}: {status:10s} | Reward: {episode_reward:7.2f} | Steps: {steps:3d}")

    env.close()

    # Final Summary
    avg_reward = np.mean(total_rewards)
    avg_steps = np.mean(total_steps)
    success_rate = (successes / num_trials) * 100
    
    print("\n" + "="*40)
    print(f"EVALUATION SUMMARY ({num_trials} Trials)")
    print("="*40)
    print(f"Success Rate:    {success_rate:6.2f}% ({successes}/{num_trials})")
    print(f"Collisions:      {collisions:6d}")
    print(f"Timeouts:        {timeouts:6d}")
    print(f"Avg. Reward:     {avg_reward:6.2f}")
    print(f"Avg. Steps:      {avg_steps:6.2f}")
    print("="*40)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=50, help="Number of trials to run")
    parser.add_argument("--no_render", action="store_true", help="Disable rendering")
    args = parser.parse_args()
    
    evaluate(num_trials=args.trials, render=not args.no_render)
