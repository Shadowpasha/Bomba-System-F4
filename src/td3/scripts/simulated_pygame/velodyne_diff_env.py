import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import math
import random

class VelodyneDiffEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        
        # Constants matching train_velodyne_node.py
        self.environment_dim = 40
        self.robot_dim = 4
        self.state_dim = self.environment_dim + self.robot_dim
        
        self.goal_reached_dist = 0.3 # Matching train_velodyne_node.py
        self.collision_dist = 0.4 # Matching train_velodyne_node.py
        self.time_delta = 0.1
        
        # Boundaries (-10 to 10 meters)
        self.upper = 10.0
        self.lower = -10.0
        
        # Robot settings (Box Robot: 0.4x0.4)
        self.robot_size = (0.4, 0.4)
        self.lidar_max_range = 10.0
        self.lidar_fov = 2 * np.pi # 360 degrees
        
        # Pygame settings
        self.window_size = 800
        self.world_size = 20.0 # -10 to 10 meters visibility
        self.scale = self.window_size / self.world_size
        self.window = None
        self.clock = None
        
        # Observation Space: 20 Lidar + 4 Robot State [dist, theta, v, w]
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(self.state_dim,), dtype=np.float64)
        
        # Action Space: [v_linear, w_angular]
        # v in [0, 1] (rescaled in step), w in [-1, 1]
        self.action_space = spaces.Box(np.array([-1,-1]), np.array([1,1]), dtype=np.float64)
        
        # State variables
        self.pose = np.zeros(3) # x, y, theta
        self.goal = np.zeros(2)
        self.obstacles = [] # List of {'pos': [x,y], 'radius': r, 'type': 'circle'/'rect', 'size': [w,h], 'vel': [vx,vy]}
        self.prev_distance = 0.0
        self.last_action = np.zeros(2)
        self.steps = 0
        self.max_steps = 500

    def _get_obs(self):
        # 1. Lidar Raycasting (180 deg FOV, 20 rays)
        lidar_rays = self._raycast()
        
        # 2. Distance and Angle to Goal
        dist = np.linalg.norm(self.goal - self.pose[:2])
        
        # Angle to goal relative to robot heading
        angle_to_goal = math.atan2(self.goal[1] - self.pose[1], self.goal[0] - self.pose[0])
        theta = angle_to_goal - self.pose[2]
        
        # Normalize theta to [-pi, pi]
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
        
        # Robot state [dist, theta, v, w]
        # NORMALIZED: dist/10 (capped), theta/pi, raw_v, raw_w
        robot_state = np.array([
            min(dist / 10.0, 1.0),
            theta / np.pi,
            self.last_action[0],
            self.last_action[1]
        ], dtype=np.float64)
        
        # Normalize lidar_rays: 0-10 -> 0-1
        lidar_rays_norm = lidar_rays / self.lidar_max_range
        
        return np.concatenate([lidar_rays_norm, robot_state])

    def _raycast(self):
        rays = np.ones(self.environment_dim) * self.lidar_max_range
        
        # 180 degrees centered at robot heading
        start_angle = self.pose[2] - self.lidar_fov / 2
        angle_step = self.lidar_fov / (self.environment_dim - 1)
        
        for i in range(self.environment_dim):
            angle = start_angle + i * angle_step
            ray_dir = np.array([math.cos(angle), math.sin(angle)])
            
            min_dist = self.lidar_max_range
            
            for obs in self.obstacles:
                if obs['type'] == 'circle':
                    # Circle intersection
                    oc = self.pose[:2] - obs['pos']
                    b = 2 * np.dot(oc, ray_dir)
                    c = np.dot(oc, oc) - obs['radius']**2
                    delta = b**2 - 4*c
                    if delta >= 0:
                        t1 = (-b - math.sqrt(delta)) / 2
                        if t1 > 0 and t1 < min_dist:
                            min_dist = t1
                elif obs['type'] == 'rect':
                    # Oriented Box (OBB) intersection using Slab Method
                    # 1. Transform ray to box local space
                    rel_p = self.pose[:2] - obs['pos']
                    rot_mat = np.array([
                        [math.cos(-obs['angle']), -math.sin(-obs['angle'])],
                        [math.sin(-obs['angle']),  math.cos(-obs['angle'])]
                    ])
                    # Ray origin in local space
                    local_o = np.dot(rot_mat, rel_p)
                    # Ray direction in local space
                    local_d = np.dot(rot_mat, ray_dir)
                    
                    # 2. Slab test against AABB in local space [-w/2, w/2], [-h/2, h/2]
                    hw, hh = obs['size'][0]/2, obs['size'][1]/2
                    
                    t_min = -float('inf')
                    t_max = float('inf')
                    
                    valid = True
                    half_dims = [hw, hh]
                    for axis in range(2):
                        h_dim = half_dims[axis]
                        if abs(local_d[axis]) < 1e-6:
                            if local_o[axis] < -h_dim or local_o[axis] > h_dim:
                                valid = False; break
                        else:
                            t1 = (-h_dim - local_o[axis]) / local_d[axis]
                            t2 = (h_dim - local_o[axis]) / local_d[axis]
                            t_min = max(t_min, min(t1, t2))
                            t_max = min(t_max, max(t1, t2))
                    
                    if valid and t_max >= t_min and t_max > 0:
                        t = t_min if t_min > 0 else t_max
                        if t < min_dist:
                            min_dist = t
            
            # 3. Intersection with world boundaries (walls)
            # x = lower, x = upper, y = lower, y = upper
            for axis in range(2):
                if abs(ray_dir[axis]) > 1e-6:
                    t_lower = (self.lower - self.pose[axis]) / ray_dir[axis]
                    t_upper = (self.upper - self.pose[axis]) / ray_dir[axis]
                    t_wall = max(t_lower, t_upper) # We want the one in the positive direction
                    # Actually, for a ray, we just check whichever one is positive
                    t_hit = -1
                    if t_lower > 0: t_hit = t_lower
                    if t_upper > 0:
                        if t_hit == -1 or t_upper < t_hit: t_hit = t_upper
                    
                    if t_hit > 0 and t_hit < min_dist:
                        min_dist = t_hit

            rays[i] = min_dist
            
        return rays

    def step(self, action):
        self.steps += 1
        self.last_action = action
        
        # Differential kinematics
        v_raw = action[0]
        w_raw = action[1]
        
        # Scale as per train_velodyne_node logic (Forward-only)
        # action[0] is in [-1, 1], map to [0, 0.5]
        v = (action[0] + 1.0) / 2.0 * 0.5 
        w = action[1] * 1.0 
        
        dt = self.time_delta
        
        # Update orientation
        self.pose[2] += w * dt
        self.pose[2] = (self.pose[2] + np.pi) % (2 * np.pi) - np.pi
        
        # Update position
        dx = v * math.cos(self.pose[2]) * dt
        dy = v * math.sin(self.pose[2]) * dt
        
        new_x = self.pose[0] + dx
        new_y = self.pose[1] + dy
        
        # Boundary check
        new_x = np.clip(new_x, self.lower, self.upper)
        new_y = np.clip(new_y, self.lower, self.upper)
        
        # Move dynamic obstacles - REMOVED as per user request (static layouts)
        # for obs in self.obstacles:
        #     if 'vel' in obs:
        #         obs['pos'][0] += obs['vel'][0] * dt
        #         obs['pos'][1] += obs['vel'][1] * dt
        #         # Bounce off walls
        #         if obs['pos'][0] > self.upper or obs['pos'][0] < self.lower:
        #             obs['vel'][0] *= -1
        #         if obs['pos'][1] > self.upper or obs['pos'][1] < self.lower:
        #             obs['vel'][1] *= -1

        # Check collision using 4 corners of the box robot
        collision = False
        rw, rh = self.robot_size
        # Local corners relative to robot center
        corners = [
            [rw/2, rh/2], [rw/2, -rh/2], [-rw/2, rh/2], [-rw/2, -rh/2]
        ]
        yaw = self.pose[2]
        rot_mat = np.array([
            [math.cos(yaw), -math.sin(yaw)],
            [math.sin(yaw), math.cos(yaw)]
        ])
        
        for corner in corners:
            cp = np.dot(rot_mat, corner) + [new_x, new_y]
            
            # Wall collision
            if cp[0] <= self.lower or cp[0] >= self.upper or cp[1] <= self.lower or cp[1] >= self.upper:
                collision = True
                break
                
            # Obstacle collision
            for obs in self.obstacles:
                if obs['type'] == 'circle':
                    if np.linalg.norm(cp - obs['pos']) < obs['radius']:
                        collision = True
                        break
                elif obs['type'] == 'rect':
                    # Point-in-OBB test
                    rel_p = cp - obs['pos']
                    o_rot = np.array([
                        [math.cos(-obs['angle']), -math.sin(-obs['angle'])],
                        [math.sin(-obs['angle']), math.cos(-obs['angle'])]
                    ])
                    local_p = np.dot(o_rot, rel_p)
                    hw, hh = obs['size'][0]/2, obs['size'][1]/2
                    if -hw <= local_p[0] <= hw and -hh <= local_p[1] <= hh:
                        collision = True
                        break
            if collision: break
            
        if not collision:
            self.pose[0] = new_x
            self.pose[1] = new_y
            
        # Reward Function
        reward = 0.0
        terminated = False
        truncated = False
        
        if self.steps >= self.max_steps:
            truncated = True
            
        dist_to_goal = np.linalg.norm(self.goal - self.pose[:2])
        goal_reached = dist_to_goal < self.goal_reached_dist
        
        obs_data = self._get_obs()
        
        if goal_reached:
            reward = 100.0
            terminated = True
        elif collision:
            reward = -100.0
            terminated = True
        else:
            # Smooth movement bonus
            reward = 10.0 * (self.prev_distance - dist_to_goal)
            
            # Forward bonus (0.5 * v)
            # Turning penalty (higher to stop spinning)
            # If v is low, turning is penalized more
            reward += 0.5 * v
            
            if v < 0.1:
                reward -= 0.5 * abs(w) # Heavier penalty for spinning in place
            else:
                reward -= 0.2 * abs(w)
            
            # Obstacle proximity penalty (Safety cushion)
            # We use normalized lidar data (0-1) for consistency
            min_laser_norm = np.min(obs_data[:self.environment_dim])
            min_laser = min_laser_norm * self.lidar_max_range
            if min_laser < 0.5:
                # Stronger penalty for being very close
                reward -= 2.0 * (0.5 - min_laser)**2
                
        self.prev_distance = dist_to_goal
        
        if self.render_mode == "human":
            self._render_frame()
            
        return obs_data, reward, terminated, truncated, {"reached": goal_reached}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        
        # Randomize Goal
        while True:
            self.goal = np.random.uniform(self.lower + 0.5, self.upper - 0.5, size=2)
            if np.linalg.norm(self.goal) > 1.5: # Far enough from center
                break
        
        # Randomize Robot
        self.pose = np.zeros(3)
        self.pose[0] = np.random.uniform(self.lower + 1.0, self.upper - 1.0)
        self.pose[1] = np.random.uniform(self.lower + 1.0, self.upper - 1.0)
        self.pose[2] = np.random.uniform(-np.pi, np.pi)
        
        # Ensure goal not on start
        if np.linalg.norm(self.pose[:2] - self.goal) < 2.0:
            return self.reset(seed=seed)

        # Randomize Obstacles (Static Furniture-like Layouts)
        self.obstacles = []
        num_obs = 25 # Increased for more complex layouts in bigger arena
        for i in range(num_obs):
            # Focus on boxes for furniture look
            obs_type = 'rect' if random.random() > 0.2 else 'circle'
            
            attempts = 0
            while attempts < 100:
                x = np.random.uniform(self.lower + 0.5, self.upper - 0.5)
                y = np.random.uniform(self.lower + 0.5, self.upper - 0.5)
                
                if obs_type == 'circle':
                    r = random.uniform(0.3, 0.7)
                    size = [r*2, r*2]
                    bbox_r = r
                else:
                    w = random.uniform(0.5, 1.5)
                    h = random.uniform(0.5, 1.5)
                    size = [w, h]
                    bbox_r = math.sqrt(w**2 + h**2) / 2
                
                # Check vs Robot and Goal ONLY (Allowing overlap with other obstacles)
                if np.linalg.norm([x - self.pose[0], y - self.pose[1]]) > (bbox_r + 0.8) and \
                   np.linalg.norm([x - self.goal[0], y - self.goal[1]]) > (bbox_r + 0.8):
                    
                    vel = [0, 0] # All static as per user request
                    angle = random.uniform(0, 2*np.pi) if obs_type == 'rect' else 0
                    
                    self.obstacles.append({
                        'pos': [x, y], 
                        'radius': bbox_r if obs_type == 'circle' else 0,
                        'size': size,
                        'angle': angle,
                        'type': obs_type, 
                        'vel': vel
                    })
                    break
                attempts += 1
                    
        self.prev_distance = np.linalg.norm(self.goal - self.pose[:2])
        self.last_action = np.zeros(2)
        
        if self.render_mode == "human":
            self._render_frame()
            
        return self._get_obs(), {}

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.set_caption("Differential Robot Pygame View")
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()
            
        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((230, 230, 230)) # Light grey background for better contrast
        
        def to_screen(x, y):
            # Map [-10, 10] to [0, 800]
            sx = (x + 10.0) * self.window_size / 20.0
            sy = self.window_size - (y + 10.0) * self.window_size / 20.0
            return int(sx), int(sy)

        def scale_len(l):
            return int(l * self.window_size / 20.0)
            
        # Draw Goal
        gx, gy = to_screen(*self.goal)
        pygame.draw.circle(canvas, (0, 255, 0), (gx, gy), scale_len(0.3))
        
        # Draw Obstacles
        for obs in self.obstacles:
            if obs['type'] == 'circle':
                osx, osy = to_screen(*obs['pos'])
                pygame.draw.circle(canvas, (100, 100, 100), (osx, osy), scale_len(obs['radius']))
            elif obs['type'] == 'rect':
                # Draw oriented box
                w, h = obs['size']
                angle = obs['angle']
                pos = np.array(obs['pos'])
                
                # Local corners
                corners = np.array([
                    [-w/2, -h/2],
                    [w/2, -h/2],
                    [w/2, h/2],
                    [-w/2, h/2]
                ])
                
                # Rotate and translate
                rot_mat = np.array([
                    [math.cos(angle), -math.sin(angle)],
                    [math.sin(angle),  math.cos(angle)]
                ])
                
                world_corners = [np.dot(rot_mat, c) + pos for c in corners]
                screen_corners = [to_screen(*c) for c in world_corners]
                
                pygame.draw.polygon(canvas, (120, 120, 120), screen_corners)
                # Border (Black for clarity)
                pygame.draw.polygon(canvas, (0, 0, 0), screen_corners, 2)
            
        # Draw Lidar
        rx, ry = to_screen(*self.pose[:2])
        lidar = self._raycast() # Use raw values for visualization
        start_angle = self.pose[2] - self.lidar_fov / 2
        angle_step = self.lidar_fov / (self.environment_dim - 1)
        
        for i, dist in enumerate(lidar):
            angle = start_angle + i * angle_step
            ex = self.pose[0] + dist * math.cos(angle)
            ey = self.pose[1] + dist * math.sin(angle)
            ex_s, ey_s = to_screen(ex, ey)
            pygame.draw.line(canvas, (255, 0, 0), (rx, ry), (ex_s, ey_s), 1)
            
        # Draw Robot (Box Robot)
        rw, rh = self.robot_size
        corners = np.array([
            [-rw/2, -rh/2],
            [rw/2, -rh/2],
            [rw/2, rh/2],
            [-rw/2, rh/2]
        ])
        yaw = self.pose[2]
        rot_mat = np.array([
            [math.cos(yaw), -math.sin(yaw)],
            [math.sin(yaw),  math.cos(yaw)]
        ])
        world_corners = [np.dot(rot_mat, c) + self.pose[:2] for c in corners]
        screen_corners = [to_screen(*c) for c in world_corners]
        
        pygame.draw.polygon(canvas, (0, 0, 255), screen_corners)
        # Border
        pygame.draw.polygon(canvas, (0, 0, 0), screen_corners, 2)
        
        # Heading arrow/line
        head_x = self.pose[0] + rw * 0.7 * math.cos(self.pose[2])
        head_y = self.pose[1] + rw * 0.7 * math.sin(self.pose[2])
        hx, hy = to_screen(head_x, head_y)
        pygame.draw.line(canvas, (255, 165, 0), (rx, ry), (hx, hy), 3)
            
        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

if __name__ == "__main__":
    # Test script included
    env = VelodyneDiffEnv(render_mode="human")
    obs, _ = env.reset()
    for _ in range(500):
        # Move forward and rotate slightly
        action = np.array([0.5, 0.2])
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
