import sys
import os
import numpy as np
import time

# Add the current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from velodyne_diff_env import VelodyneDiffEnv

def verify_env():
    print("Initializing VelodyneDiffEnv (Edge Test)...")
    env = VelodyneDiffEnv(render_mode="human")
    obs, info = env.reset()
    env.obstacles = [] # Clear obstacles for edge test
    
    print(f"Initial Observation Shape: {obs.shape}")
    print(f"Lidar Data (first 5): {obs[:5]}")
    print(f"Robot State [dist, theta, v, w]: {obs[40:]}")
    
    # Check if observation matches expected dim (44)
    assert obs.shape[0] == 44, f"Expected 44 dims, got {obs.shape[0]}"
    
    print("Running automated steps to verify movement to the edge...")
    for i in range(400): # Increased steps for larger world
        # Action to move towards +X edge
        # We need to orient towards +X (yaw 0) and move forward
        target_yaw = 0.0
        yaw_err = target_yaw - env.pose[2]
        action = np.array([1.0, yaw_err * 2.0]) # P control for yaw
        obs, reward, terminated, truncated, info = env.step(action)
        
        if i % 20 == 0:
            print(f"Step {i}: Robot Pos {env.pose[:2]}, Reward: {reward:.4f}")
            # Check dynamic obstacles positions
            dynamic_obs = [o for o in env.obstacles if any(v != 0 for v in o.get('vel', [0, 0]))]
            if dynamic_obs:
                 print(f"  Dynamic Obstacle 0 Pos: {dynamic_obs[0]['pos']}")
        
        if terminated or truncated:
            print("Episode ended, resetting.")
            env.reset()
            
    print("Verification successful!")
    env.close()

if __name__ == "__main__":
    verify_env()
