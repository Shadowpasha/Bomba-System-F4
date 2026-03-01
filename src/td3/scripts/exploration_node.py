#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory
# Fix for transforms3d/numpy compatibility
if not hasattr(np, 'float'):
    np.float = float

import math
import heapq
import random
import time
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F
import py_trees
from py_trees.blackboard import Blackboard

from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist, Point, PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
# import point_cloud2 as pc2
from tf_transformations import euler_from_quaternion
from std_msgs.msg import Bool

# Constants
GOAL_REACHED_DIST = 0.15 # Reduced for very tight arrival
TIME_DELTA = 0.1
ENVIRONMENT_DIM = 40  # Needed for TD3 observation shape
ROBOT_DIM = 4
LIDAR_RANGE = 10.0 # Max range for TD3 normalization
 
# --- Topic Settings ---
TOPIC_SCAN = '/scan'
TOPIC_ODOM = '/odom'
TOPIC_CMD_VEL = '/cmd_vel'
TOPIC_MAP = '/map'
TOPIC_FRONT_MARKERS = '/exploration_markers'
TOPIC_SUBGOAL = '/sub_goal'
TOPIC_PATH = '/planned_path'
TOPIC_INFLATION = '/inflation_layer'
TOPIC_MANUAL_OVERRIDE = '/manual_override'
TOPIC_EMERGENCY_RETURN = '/emergency_return'
TOPIC_START_EXPLORATION = '/start_exploration'

# TD3 Network Classes (Copied and adapted from test_velodyne_node_boxes.py)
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

class TD3(object):
    def __init__(self, state_dim, action_dim, device):
        self.actor = Actor(state_dim, action_dim).to(device)
        self.device = device

    def get_action(self, state):
        state = torch.Tensor(state.reshape(1, -1)).to(self.device)
        return self.actor(state).cpu().data.numpy().flatten()

    def load(self, filename, directory):
        self.actor.load_state_dict(
            torch.load("%s/%s_actor.pth" % (directory, filename), map_location=self.device)
        )

# Theta* Implementation
class ThetaStarPlanner:
    def __init__(self, robot_radius=0.05, use_theta_star=True):
        self.robot_radius = robot_radius
        self.use_theta_star = use_theta_star

    def plan(self, start, goal, grid_map, resolution, origin_x, origin_y, width, height, clock, logger):
        """
        start: (x, y) in world coordinates
        goal: (x, y) in world coordinates
        grid_map: 1D array of occupancy values (0-100, -1)
        clock: ROS clock object for sim-time aware timeouts
        logger: ROS logger
        """
        # Convert world to grid coords
        start_grid = self._world_to_grid(start, resolution, origin_x, origin_y, width, height)
        goal_grid = self._world_to_grid(goal, resolution, origin_x, origin_y, width, height)
        
        if start_grid is None or goal_grid is None:
            logger.error(f"Start/Goal convert failed: {start}->{start_grid}, {goal}->{goal_grid}")
            return []
            
        if not self._is_valid(start_grid, grid_map, width, height, resolution):
             logger.info(f"Start {start_grid} is OCCUPIED. Finding escape point with radius {self.robot_radius}m...")
             new_start = self._find_nearest_valid(start_grid, grid_map, width, height, resolution)
             if new_start:
                 logger.info(f"Adjusted start from {start_grid} to {new_start}")
                 start_grid = new_start
             else:
                 logger.warn(f"Could not find any valid point near start. Planning anyway to avoid deadlock.")
             
        if not self._is_valid(goal_grid, grid_map, width, height, resolution):
             logger.warn(f"Goal {goal_grid} is OCCUPIED. Finding nearest valid point...")
             goal_grid = self._find_nearest_valid(goal_grid, grid_map, width, height, resolution)
             if goal_grid is None:
                 logger.error("Could not find any valid point near goal. Rejecting.")
                 return []
             logger.info(f"New goal selected: {goal_grid}")

        # Priority queue for open set: (f_score, cell)
        open_set = []
        heapq.heappush(open_set, (0, start_grid))
        
        come_from = {} # parent pointers
        g_score = {start_grid: 0}
        
        start_time_ros = clock.now()
        iterations = 0
        max_iterations = 50000 
        
        while open_set:
            if iterations > max_iterations:
                logger.error("Max iterations reached, aborting planning")
                return []
            
            # Use ROS clock for timeout (sim-time aware)
            elapsed_time_sec = (clock.now() - start_time_ros).nanoseconds / 1e9
            if elapsed_time_sec > 2.0: # 2 second timeout
                logger.error(f"Planning timeout ({elapsed_time_sec:.2f}s), aborting")
                return []
                
            iterations += 1
            _, current = heapq.heappop(open_set)
            
            if current == goal_grid:
                logger.info(f"Path found: {iterations} iterations, {elapsed_time_sec:.4f}s")
                return self._reconstruct_path(come_from, current, resolution, origin_x, origin_y)
            
            # Neighbors (8-connected)
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0: continue
                    
                    neighbor = (current[0] + dx, current[1] + dy)
                    if not self._is_valid(neighbor, grid_map, width, height, resolution):
                        continue
                        
                    inflation_cost = self._get_inflation_cost(neighbor, grid_map, width, height, resolution)

                    # Calculate cost (Euclidean if line of sight, otherwise grid distance)
                    # Theta* logic: check line of sight to parent
                    parent = come_from.get(current)
                    
                    if self.use_theta_star and parent and self._line_of_sight(parent, neighbor, grid_map, width, height, resolution):
                         tentative_g_score = g_score[parent] + self._euclidean_dist(parent, neighbor) + inflation_cost
                         if tentative_g_score < g_score.get(neighbor, float('inf')):
                            come_from[neighbor] = parent
                            g_score[neighbor] = tentative_g_score
                            f_score = tentative_g_score + self._heuristic(neighbor, goal_grid)
                            heapq.heappush(open_set, (f_score, neighbor))
                    else:
                        # Standard A* update
                        dist = math.sqrt(dx*dx + dy*dy)
                        tentative_g_score = g_score[current] + dist + inflation_cost
                        if tentative_g_score < g_score.get(neighbor, float('inf')):
                            come_from[neighbor] = current
                            g_score[neighbor] = tentative_g_score
                            f_score = tentative_g_score + self._heuristic(neighbor, goal_grid)
                            heapq.heappush(open_set, (f_score, neighbor))
                            
        return [] # No path found

    def _world_to_grid(self, pos, res, ox, oy, w, h):
        gx = int((pos[0] - ox) / res)
        gy = int((pos[1] - oy) / res)
        if 0 <= gx < w and 0 <= gy < h:
            return (gx, gy)
        return None
        
    def _grid_to_world(self, grid, res, ox, oy):
        return (grid[0] * res + ox + res/2, grid[1] * res + oy + res/2)

    def _is_valid(self, cell, grid_map, w, h, res):
        # 1. Basic bounds check
        if not (0 <= cell[0] < w and 0 <= cell[1] < h):
            return False
            
        # 2. Check center cell
        idx = cell[1] * w + cell[0]
        # Treat unknown (-1) as traversable per user request
        if grid_map[idx] >= 50:
            return False
            
        # 3. Check footprint (simplified circle/square check)
        cells_radius = int(math.ceil(self.robot_radius / res))
        
        # Check a square of cells around the center
        for dy in range(-cells_radius, cells_radius + 1):
            for dx in range(-cells_radius, cells_radius + 1):
                if dx == 0 and dy == 0: continue
                
                nx, ny = cell[0] + dx, cell[1] + dy
                
                if not (0 <= nx < w and 0 <= ny < h):
                    continue 
                    
                n_idx = ny * w + nx
                val = grid_map[n_idx]
                
                # Only blocked if occupied (>= 50). Unknown (-1) and Free (0) are OK.
                if val >= 50:
                    return False
                    
        return True

    def _find_nearest_valid(self, goal, grid_map, w, h, res):
        """BFS to find the nearest cell that satisfies _is_valid"""
        queue = [goal]
        visited = {goal}
        
        # Search radius of 2 meters
        max_dist_cells = int(2.0 / res)
        
        while queue:
            curr = queue.pop(0)
            
            # Check if valid
            if self._is_valid(curr, grid_map, w, h, res):
                return curr
                
            # If too many cells visited, stop searching this branch
            if len(visited) > 10000: # Increased limit for escape
                logger.warn(f"Escape search for {goal} exceeded 10000 visited cells.")
                return None
                
            # Neighbors
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0: continue
                    neighbor = (curr[0] + dx, curr[1] + dy)
                    if neighbor not in visited and 0 <= neighbor[0] < w and 0 <= neighbor[1] < h:
                        visited.add(neighbor)
                        queue.append(neighbor)
        return None

    def _get_inflation_cost(self, cell, grid_map, w, h, res, inflation_radius=0.37):
        """Returns a cost penalty if cell is within inflation_radius of an obstacle"""
        cells_radius = int(math.ceil(inflation_radius / res))
        penalty = 5.0 # Weight for staying away from walls
        
        for dy in range(-cells_radius, cells_radius + 1):
            for dx in range(-cells_radius, cells_radius + 1):
                nx, ny = cell[0] + dx, cell[1] + dy
                if 0 <= nx < w and 0 <= ny < h:
                    if grid_map[ny * w + nx] >= 50:
                        return penalty
        return 0.0





    def _diagnose(self, cell, grid_map, w, h, res):
        print(f"Diagnosing cell {cell}...")
        # 1. Basic bounds check
        if not (0 <= cell[0] < w and 0 <= cell[1] < h):
            print(f"  -> Out of bounds")
            return
            
        # 2. Check center cell
        idx = cell[1] * w + cell[0]
        val = grid_map[idx]
        print(f"  -> Center value: {val}")
        
        # 3. Check footprint
        cells_radius = int(math.ceil(self.robot_radius / res))
        print(f"  -> Checking radius {cells_radius} cells")
        for dy in range(-cells_radius, cells_radius + 1):
            for dx in range(-cells_radius, cells_radius + 1):
                if dx == 0 and dy == 0: continue
                
                nx, ny = cell[0] + dx, cell[1] + dy
                
                if not (0 <= nx < w and 0 <= ny < h):
                    continue 
                    
                n_idx = ny * w + nx
                val = grid_map[n_idx]
                
                if val >= 50:
                    print(f"  -> Collision at {nx},{ny} (rel {dx},{dy}) val={val}")
                    return

    def _euclidean_dist(self, a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

    def _heuristic(self, a, b):
        return self._euclidean_dist(a, b)

    def _line_of_sight(self, s, e, grid_map, w, h, res):
        x0, y0 = s
        x1, y1 = e
        
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x = x0
        y = y0
        n = 1 + dx + dy
        x_inc = 1 if x1 > x0 else -1
        y_inc = 1 if y1 > y0 else -1
        description = 1 # ? Bresenham-ish
        
        # Standard Bresenham
        # This is a simplified version checking all cells in the line
        # Creating a custom line tracer or using a library would be better, 
        # but for this script I'll implement a basic Bresenham check
        
        dx =  abs(x1-x0) 
        sx = 1 if x0<x1 else -1
        dy = -abs(y1-y0) 
        sy = 1 if y0<y1 else -1
        err = dx+dy 
        
        while True:
            if not self._is_valid((x0, y0), grid_map, w, h, res):
                return False
            if x0 == x1 and y0 == y1: 
                break
            e2 = 2*err
            if e2 >= dy:
                 if x0 == x1: break
                 err += dy
                 x0 += sx
            if e2 <= dx:
                 if y0 == y1: break
                 err += dx
                 y0 += sy
                 
        return True

    def _reconstruct_path(self, come_from, current, res, ox, oy):
        raw_path = [self._grid_to_world(current, res, ox, oy)]
        while current in come_from:
            current = come_from[current]
            raw_path.append(self._grid_to_world(current, res, ox, oy))
        raw_path.reverse()
        
        if not raw_path:
            return []
            
        # Sparsify path (reduce samples)
        # Always keep start and end. Filter intermediates.
        refined_path = [raw_path[0]]
        min_dist = 0.5 # Minimum distance between waypoints (metres)
        
        for p in raw_path[1:-1]:
            dist = math.sqrt((p[0] - refined_path[-1][0])**2 + (p[1] - refined_path[-1][1])**2)
            if dist >= min_dist:
                refined_path.append(p)
                
        # Always add goal
        if len(raw_path) > 1:
            refined_path.append(raw_path[-1])
            
        return refined_path


# --- Behavior Tree Behaviors ---

class BTBehavior(py_trees.behaviour.Behaviour):
    def __init__(self, name, node):
        super(BTBehavior, self).__init__(name)
        self.node = node
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key="current_goal", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="current_path", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="is_manual", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="is_emergency", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="is_started", access=py_trees.common.Access.WRITE)

class IsStarted(BTBehavior):
    def update(self):
        if self.blackboard.is_started:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.FAILURE

class IsManual(BTBehavior):
    def update(self):
        # Yield to emergency return if active
        if self.blackboard.is_emergency:
            return py_trees.common.Status.FAILURE
            
        if self.blackboard.is_manual:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.FAILURE

class CheckEmergency(BTBehavior):
    def update(self):
        if self.blackboard.is_emergency:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.FAILURE

class CollisionRecovery(BTBehavior):
    def update(self):
        if self.node.latest_scan is None:
            return py_trees.common.Status.FAILURE
            
        # Check if anything is too close (0.32m per user edit)
        ranges = self.node.latest_scan
        closest_dist = np.min(ranges)
        
        if closest_dist < 0.32:
            # Find the angle of the closest obstacle
            min_idx = np.argmin(ranges)
            # Map index [0, 39] to [-PI, PI]
            phi = -math.pi + (min_idx / (ENVIRONMENT_DIM - 1)) * (2 * math.pi)
            
            self.node.get_logger().warn(f"COLLISION RISK at {phi:.2f} rad ({closest_dist:.2f}m)! Bouncing away...")
            
            msg = Twist()
            # Push-away logic: Move linearly opposite to the obstacle angle
            # If obstacle is in front (phi=0), move back. If behind (phi=PI), move forward.
            msg.linear.x = -0.15 * math.cos(phi)
            
            # Steer away: If obstacle is on the right, turn left.
            msg.angular.z = -0.8 * math.sin(phi)
            
            self.node.pub_vel.publish(msg)
            return py_trees.common.Status.RUNNING 
            
        return py_trees.common.Status.FAILURE

class StopRobot(BTBehavior):
    def update(self):
        self.node.get_logger().info("BT: Stopping Robot")
        self.node.stop_robot()
        return py_trees.common.Status.SUCCESS

class SetOriginGoal(BTBehavior):
    def update(self):
        if self.blackboard.current_goal == (5.95, -5.0):
            return py_trees.common.Status.SUCCESS
        
        self.node.get_logger().info("BT: Setting Origin Goal (5.95, -5.0)")
        self.blackboard.current_goal = (5.95, -5.0)
        self.blackboard.current_path = [] # Force replan
        return py_trees.common.Status.SUCCESS

        self.node.get_logger().info("BT: Emergency Return Triggered - Setting goal to (0,0)")
        self.blackboard.current_goal = (5.95, -5.0)
        self.blackboard.current_path = [] # Force replan
        return py_trees.common.Status.SUCCESS

class FindFrontier(BTBehavior):
    def update(self):
        if self.blackboard.current_goal is not None:
            return py_trees.common.Status.SUCCESS

        self.node.get_logger().info("BT: FindFrontier - Searching...")
        frontiers = self.node.get_frontiers()
        target = self.node.cluster_frontiers(frontiers)

        if target:
            self.node.get_logger().info(f"BT: FindFrontier - Selected: {target}")
            self.blackboard.current_goal = target
            self.node.publish_frontiers(frontiers, selected_frontier=target)
            return py_trees.common.Status.SUCCESS
        
        self.node.get_logger().warn("BT: FindFrontier - No frontiers found")
        return py_trees.common.Status.FAILURE

class GlobalPlan(BTBehavior):
    def update(self):
        if self.blackboard.current_path:
            return py_trees.common.Status.SUCCESS
            
        goal = self.blackboard.current_goal
        if goal is None:
            return py_trees.common.Status.FAILURE

        self.node.get_logger().info(f"BT: GlobalPlan - Planning to {goal}")
        path = self.node.planner.plan(
            self.node.robot_pose[:2], 
            goal, 
            self.node.latest_map.data, 
            self.node.map_info['res'], 
            self.node.map_info['ox'], 
            self.node.map_info['oy'], 
            self.node.map_info['w'], 
            self.node.map_info['h'],
            self.node.get_clock(),
            self.node.get_logger()
        )

        if path:
            self.node.get_logger().info(f"BT: GlobalPlan - Path found with {len(path)} waypoints")
            self.blackboard.current_path = path
            self.node.publish_path_markers(path, goal)
            return py_trees.common.Status.SUCCESS
        else:
            self.node.get_logger().warn(f"BT: GlobalPlan - Planning failed to {goal}. Blacklisting.")
            self.node.failed_frontiers.append(goal)
            self.blackboard.current_goal = None
            return py_trees.common.Status.FAILURE

class LocalPlanner(BTBehavior):
    def update(self):
        if not self.blackboard.current_path:
            return py_trees.common.Status.FAILURE
            
        goal = self.blackboard.current_goal
        path = self.blackboard.current_path
        
        # Check if reached final goal OR last possible waypoint
        dist_to_goal = math.sqrt((goal[0] - self.node.robot_pose[0])**2 + 
                                 (goal[1] - self.node.robot_pose[1])**2)
        
        # Also check distance to the last waypoint in current_path
        dist_to_last_wp = float('inf')
        if len(path) > 0:
            dist_to_last_wp = math.sqrt((path[-1][0] - self.node.robot_pose[0])**2 + 
                                        (path[-1][1] - self.node.robot_pose[1])**2)

        if dist_to_goal < GOAL_REACHED_DIST or (len(path) <= 1 and dist_to_last_wp < GOAL_REACHED_DIST):
            self.node.get_logger().info("BT: LocalPlanner - Target Territory Reached (Goal or Final Waypoint)")
            self.node.stop_robot()
            self.blackboard.current_goal = None
            self.blackboard.current_path = []
            return py_trees.common.Status.SUCCESS

        # Sample Sub-goal/Waypoint
        sub_goal = path[0]
        while len(path) > 0:
            wp_dist = math.sqrt((path[0][0] - self.node.robot_pose[0])**2 + 
                                (path[0][1] - self.node.robot_pose[1])**2)
            if wp_dist < 0.5 and len(path) > 1:
                 path.pop(0)
                 self.blackboard.current_path = path
            else:
                sub_goal = path[0]
                break
        
        # Execute TD3 Action
        action = self.node.get_td3_action(sub_goal)
        self.node.publish_subgoal(sub_goal)
        
        vel_cmd = Twist()
        vel_cmd.linear.x = float((action[0] + 1.0) / 4.0) 
        vel_cmd.angular.z = float(action[1]*0.75)
        
        # Log occasionally
        if random.random() < 0.1:
            self.node.get_logger().info(f"BT: LocalPlanner - Target: {sub_goal}, Action: v={vel_cmd.linear.x:.2f}, w={vel_cmd.angular.z:.2f}")
            
        self.node.pub_vel.publish(vel_cmd)
        
        return py_trees.common.Status.RUNNING

class ExplorationNode(Node):
    def __init__(self):
        super().__init__('exploration_node')

        # --- Parameters ---
        pkg_share = get_package_share_directory('td3')
        default_model_path = os.path.join(pkg_share, 'scripts', 'simulated_pygame', 'pytorch_models')
        
        self.declare_parameter('td3_model_path', default_model_path)
        self.declare_parameter('td3_model_file', 'td3_pygame_diff_260131_015050')
        self.declare_parameter('use_theta_star', False)
        
        self.model_path = self.get_parameter('td3_model_path').get_parameter_value().string_value
        self.model_file = self.get_parameter('td3_model_file').get_parameter_value().string_value
        self.use_theta_star = self.get_parameter('use_theta_star').get_parameter_value().bool_value
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # --- State ---
        self.latest_map = None
        self.map_info = None # resolution, origin, width, height
        self.robot_pose = None # (x, y, yaw)
        self.latest_scan = None
        self.failed_frontiers = [] # Track unreachable frontiers
        
        # --- TD3 Agent ---
        state_dim = ENVIRONMENT_DIM + ROBOT_DIM
        action_dim = 2
        self.agent = TD3(state_dim, action_dim, self.device)
        try:
            self.agent.load(self.model_file, self.model_path)
            self.get_logger().info("TD3 model loaded successfully.")
        except Exception as e:
            self.get_logger().error(f"Failed to load TD3 model: {e}")

        # Velo/Lidar processing gaps (same as training)
        self.gaps = [[-np.pi - 0.03, -np.pi + 2 * np.pi / ENVIRONMENT_DIM]]
        for m in range(ENVIRONMENT_DIM - 1):
            self.gaps.append(
                [self.gaps[m][1], self.gaps[m][1] + 2 * np.pi / ENVIRONMENT_DIM]
            )
        self.gaps[-1][-1] += 0.03

        # --- Planner ---
        self.planner = ThetaStarPlanner(robot_radius=0.3, use_theta_star=self.use_theta_star) # Reduced from 0.42 to give room for inflation cost

        # --- ROS Communication ---
        self.sub_map = self.create_subscription(OccupancyGrid, TOPIC_MAP, self.map_callback, 10)
        self.sub_odom = self.create_subscription(Odometry, TOPIC_ODOM, self.odom_callback, 10)
        self.sub_lidar = self.create_subscription(LaserScan, TOPIC_SCAN, self.lidar_callback, 10)
        self.sub_manual = self.create_subscription(Bool, TOPIC_MANUAL_OVERRIDE, self.manual_callback, 10)
        self.sub_emergency = self.create_subscription(Bool, TOPIC_EMERGENCY_RETURN, self.emergency_callback, 10)
        self.sub_start = self.create_subscription(Bool, TOPIC_START_EXPLORATION, self.start_callback, 10)
        
        # Publishers
        self.pub_vel = self.create_publisher(Twist, TOPIC_CMD_VEL, 10)
        self.pub_markers = self.create_publisher(MarkerArray, TOPIC_FRONT_MARKERS, 10)
        self.pub_subgoal = self.create_publisher(Marker, TOPIC_SUBGOAL, 10)
        self.pub_planned_path = self.create_publisher(Path, TOPIC_PATH, 10)
        self.pub_inflation_layer = self.create_publisher(OccupancyGrid, TOPIC_INFLATION, 10) # New publisher for inflation layer
        
        # --- Behavior Tree ---
        self.blackboard = py_trees.blackboard.Client(name="ExplorationNode")
        self.blackboard.register_key(key="current_goal", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="current_path", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="is_manual", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="is_emergency", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="is_started", access=py_trees.common.Access.WRITE)
        
        # Initial values
        self.blackboard.current_goal = None
        self.blackboard.current_path = []
        self.blackboard.is_manual = False
        self.blackboard.is_emergency = False
        self.blackboard.is_started = False
        
        self.tree = self.create_tree()
        
        # Timer for control loop
        self.timer = self.create_timer(0.2, self.control_loop) # 5Hz
        
        self.get_logger().info("Exploration Node Initialized with Behavior Tree")

    def create_tree(self):
        # 1. Manual Override (Highest Priority)
        manual_override = IsManual(name="Manual Override active?", node=self)

        # 2. Emergency Return (Highest Priority)
        emergency_return_root = py_trees.composites.Selector(name="Emergency Return Root", memory=False)
        
        # Try to return home
        seq_return = py_trees.composites.Sequence(name="Return Home", memory=True)
        seq_return.add_children([
            CheckEmergency(name="Is Emergency?", node=self),
            SetOriginGoal(name="Set Origin Goal", node=self),
            GlobalPlan(name="Plan to Origin", node=self),
            LocalPlanner(name="Return to Origin", node=self)
        ])
        
        # Fallback: Just stop if in emergency but can't plan
        seq_emergency_stop = py_trees.composites.Sequence(name="Emergency Stop", memory=False)
        seq_emergency_stop.add_children([
            CheckEmergency(name="Is Emergency? (Fallback)", node=self),
            StopRobot(name="Stop Static", node=self)
        ])
        
        emergency_return_root.add_children([seq_return, seq_emergency_stop])

        # 3. Autonomous Exploration (Normal Priority)
        exploration_selector = py_trees.composites.Selector(name="Explore Selector", memory=False)
        
        # Move Sequence
        seq_move = py_trees.composites.Sequence(name="Move Sequence", memory=True)
        seq_move.add_children([
            LocalPlanner(name="Follow Path", node=self)
        ])

        # Plan Sequence
        seq_plan = py_trees.composites.Sequence(name="Plan Sequence", memory=True)
        seq_plan.add_children([
            IsStarted(name="Is Started?", node=self),
            GlobalPlan(name="Global Plan", node=self)
        ])

        exploration_selector.add_children([
            seq_move,
            seq_plan,
            py_trees.composites.Sequence(name="Frontier Hunt", memory=False, children=[
                IsStarted(name="Is Started? (Hunt)", node=self),
                FindFrontier(name="Find Frontier", node=self)
            ])
        ])

        # Root Selector
        root = py_trees.composites.Selector(name="Exploration Root", memory=False)
        root.add_children([
            CollisionRecovery(name="Collision Recovery", node=self),
            emergency_return_root,
            manual_override,
            exploration_selector
        ])

        return py_trees.trees.BehaviourTree(root)

    def manual_callback(self, msg):
        # Stop robot once when switching to manual mode for safety
        if msg.data and not self.blackboard.is_manual:
            self.get_logger().info("Transitioning to MANUAL - Sending safety STOP")
            self.stop_robot()
        self.blackboard.is_manual = msg.data

    def emergency_callback(self, msg):
        self.blackboard.is_emergency = msg.data
        if msg.data:
            self.blackboard.is_started = False

    def start_callback(self, msg):
        if msg.data:
            self.get_logger().info("Exploration Started/Resumed via Dashboard")
            self.blackboard.is_started = True
            self.blackboard.is_emergency = False

    def map_callback(self, msg):
        self.latest_map = msg
        self.map_info = {
            'res': msg.info.resolution,
            'w': msg.info.width,
            'h': msg.info.height,
            'ox': msg.info.origin.position.x,
            'oy': msg.info.origin.position.y
        }

    def odom_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        
        q = msg.pose.pose.orientation
        euler = euler_from_quaternion([q.x, q.y, q.z, q.w])
        yaw = euler[2]
        
        self.robot_pose = (x, y, yaw)

    def lidar_callback(self, msg):
        # Process LaserScan to downsampled 1D scan for TD3 (40 points)
        # Lidar usually has 360 points. We need to map them to ENVIRONMENT_DIM.
        # We can use simple interpolation or nearest neighbor.
        
        num_samples = len(msg.ranges)
        lidar_data = np.ones(ENVIRONMENT_DIM) * 10.0
        
        for j in range(ENVIRONMENT_DIM):
            # Map index in ENVIRONMENT_DIM to index in LaserScan.ranges
            # LaserScan typically starts from min_angle and goes to max_angle.
            # Here we assume it covers 360 degrees or close to it.
            
            # Simple downsampling logic:
            idx = int(j * num_samples / ENVIRONMENT_DIM)
            if idx < num_samples:
                dist = msg.ranges[idx]
                if 0.1 < dist < 10.0:
                    lidar_data[j] = dist
                elif dist >= 10.0:
                    lidar_data[j] = 10.0
                elif dist <= 0.1: # Self-collision/min range
                    lidar_data[j] = 0.1
        
        self.latest_scan = lidar_data

    def get_frontiers(self):
        if not self.latest_map or not self.robot_pose:
            return []
            
        map_data = list(self.latest_map.data)
        w = self.map_info['w']
        h = self.map_info['h']
        res = self.map_info['res']
        ox = self.map_info['ox']
        oy = self.map_info['oy']
        
        frontiers = []
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                idx = y * w + x
                if map_data[idx] == 0: # Free space
                    # Check neighbors for unknown (-1)
                    has_unknown_neighbor = False
                    for dy in [-1, 0, 1]:
                        for dx in [-1, 0, 1]:
                            if dx == 0 and dy == 0: continue
                            n_idx = (y + dy) * w + (x + dx)
                            if map_data[n_idx] == -1:
                                has_unknown_neighbor = True
                                break
                        if has_unknown_neighbor: break
                    
                    if has_unknown_neighbor:
                        wx = x * res + ox + res/2
                        wy = y * res + oy + res/2
                        frontiers.append((wx, wy, x, y)) # Keep grid coords for clustering
        
        if len(frontiers) > 0:
            self.get_logger().info(f"Found {len(frontiers)} raw frontier cells")
        return frontiers

    def cluster_frontiers(self, frontiers):
        if not frontiers:
            return None
            
        # 1. Simple Spatial Clustering
        clusters = []
        visited = set()
        
        map_data = self.latest_map.data
        w = self.map_info['w']
        h = self.map_info['h']

        for i, (wx, wy, gx, gy) in enumerate(frontiers):
            if i in visited: continue
            
            # Start new cluster
            cluster = [(wx, wy, gx, gy)]
            visited.add(i)
            
            # Grow cluster
            queue = [(wx, wy, gx, gy)]
            while queue:
                curr_w_x, curr_w_y, curr_g_x, curr_g_y = queue.pop(0)
                for j, (nw_x, nw_y, ng_x, ng_y) in enumerate(frontiers):
                    if j in visited: continue
                    # Distance check (0.5m)
                    if math.sqrt((curr_w_x - nw_x)**2 + (curr_w_y - nw_y)**2) < 0.5:
                        cluster.append((nw_x, nw_y, ng_x, ng_y))
                        visited.add(j)
                        queue.append((nw_x, nw_y, ng_x, ng_y))
            clusters.append(cluster)

        if not clusters: return None

        # 2. Score Clusters based on Distance and "Unknown Space" neighbors
        scored_clusters = []
        for cluster in clusters:
            # Centroid
            cx = sum(p[0] for p in cluster) / len(cluster)
            cy = sum(p[1] for p in cluster) / len(cluster)
            
            # Distance to robot
            dist = math.sqrt((cx - self.robot_pose[0])**2 + (cy - self.robot_pose[1])**2)
            
            # Expansion Potential: Count unique unknown neighbors around cluster cells
            unknown_neighbors = set()
            for wx, wy, gx, gy in cluster:
                for dy in range(-3, 4): # Check larger window
                    for dx in range(-3, 4):
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < w and 0 <= ny < h:
                            if map_data[ny * w + nx] == -1:
                                unknown_neighbors.add((nx, ny))
            
            score = len(unknown_neighbors) / (dist + 0.1) # Prioritize high unknown, low distance
            
            # Check if centroid is near failed frontier
            is_failed = False
            for failed in self.failed_frontiers:
                if math.sqrt((cx - failed[0])**2 + (cy - failed[1])**2) < 0.4: # Reduced from 0.8
                    is_failed = True
                    break
            
            if not is_failed:
                scored_clusters.append({'pos': (cx, cy), 'score': score, 'dist': dist})
            
        # Filter for valid clusters (at least min distance to prevent oscillation)
        valid_clusters = [c for c in scored_clusters if c['dist'] > 0.25] # Slightly larger than GOAL_REACHED_DIST
        
        if not valid_clusters:
            self.get_logger().warn("No valid frontier clusters found (> 0.1m). Clearing failed list.")
            self.failed_frontiers = [] 
            return None

        # Sort by score (descending)
        valid_clusters.sort(key=lambda c: c['score'], reverse=True)
        
        # Prefer far ones (> 1.0m)
        far_clusters = [c for c in valid_clusters if c['dist'] > 1.0] # Relaxed from 1.5
        if far_clusters:
            return far_clusters[0]['pos']
            
        # Fallback to best available if all are close but valid
        return valid_clusters[0]['pos']
    def control_loop(self):
        if self.robot_pose is None or self.latest_map is None or self.latest_scan is None:
            self.get_logger().info("Waiting for data...")
            return

        if self.robot_pose is not None:
            self.publish_inflation_layer()

        self.tree.tick()

    def get_td3_action(self, target_point):
        # ... (unchanged)
        # Construct Observation
        
        # 1. Normalized Laser
        laser_state_norm = np.array(self.latest_scan) / 10.0
        
        # 2. Relative Goal Info
        dist_to_subgoal = math.sqrt((target_point[0] - self.robot_pose[0])**2 + 
                                    (target_point[1] - self.robot_pose[1])**2)
                                    
        angle_to_subgoal = math.atan2(target_point[1] - self.robot_pose[1], 
                                      target_point[0] - self.robot_pose[0])
        
        yaw = self.robot_pose[2]
        relative_angle = angle_to_subgoal - yaw
         # Normalize angle to [-pi, pi]
        relative_angle = (relative_angle + np.pi) % (2 * np.pi) - np.pi
        
        # Robot State: [dist/10, theta/pi, last_v, last_w] - 
        # WARNING: TD3 expects LAST action in state?
        # The provided `test_velodyne_node_boxes.py` uses `action[0]` and `action[1]` in state.
        # Since we don't strictly track the *executed* action, we might pass 0 or track it.
        # Let's track the last computed action.
        
        if not hasattr(self, 'last_action'):
            self.last_action = [0.0, 0.0]
            
        robot_state_norm = [
            min(dist_to_subgoal / 10.0, 1.0),
            relative_angle / np.pi,
            self.last_action[0],
            self.last_action[1]
        ]
        
        state = np.append(laser_state_norm, robot_state_norm)
        
        # Query Network
        action = self.agent.get_action(state)
        self.last_action = action
        return action

    def stop_robot(self):
        vel = Twist()
        self.pub_vel.publish(vel)
        
    def publish_subgoal(self, goal):
        marker_array = MarkerArray()
        
        subgoal_marker = Marker()
        subgoal_marker.header.frame_id = "map"
        subgoal_marker.type = Marker.SPHERE
        subgoal_marker.action = Marker.ADD
        subgoal_marker.id = 5 # Unique ID
        subgoal_marker.pose.position.x = goal[0]
        subgoal_marker.pose.position.y = goal[1]
        subgoal_marker.pose.position.z = 0.3 # Higher visibility
        
        subgoal_marker.scale.x = 0.2
        subgoal_marker.scale.y = 0.2
        subgoal_marker.scale.z = 0.2
        
        subgoal_marker.color.a = 1.0
        subgoal_marker.color.r = 0.0
        subgoal_marker.color.g = 1.0 # Green
        subgoal_marker.color.b = 0.0
        
        marker_array.markers.append(subgoal_marker)
        self.pub_markers.publish(marker_array)

    def publish_path_markers(self, path, goal):
        marker_array = MarkerArray()
        
        # Path Marker (Line Strip)
        line_marker = Marker()
        line_marker.header.frame_id = "map" # Assuming map frame
        line_marker.type = Marker.LINE_STRIP
        line_marker.action = Marker.ADD
        line_marker.id = 0
        line_marker.scale.x = 0.05
        line_marker.color.a = 1.0
        line_marker.color.b = 1.0
        
        for p in path:
            pt = Point()
            pt.x = p[0]
            pt.y = p[1]
            pt.z = 0.0
            line_marker.points.append(pt)
            
        marker_array.markers.append(line_marker)
        
        # Goal Marker
        goal_marker = Marker()
        goal_marker.header.frame_id = "map"
        goal_marker.type = Marker.SPHERE
        goal_marker.action = Marker.ADD
        goal_marker.id = 1
        goal_marker.pose.position.x = goal[0]
        goal_marker.pose.position.y = goal[1]
        goal_marker.scale.x = 0.3
        goal_marker.scale.y = 0.3
        goal_marker.scale.z = 0.3
        goal_marker.color.a = 1.0
        goal_marker.color.r = 1.0
        
        marker_array.markers.append(goal_marker)
        
        self.pub_markers.publish(marker_array)
        
        # Dashboard Path (nav_msgs/Path)
        gui_path = Path()
        gui_path.header.frame_id = "map"
        gui_path.header.stamp = self.get_clock().now().to_msg()
        
        for p in path:
            pose = PoseStamped()
            pose.header = gui_path.header
            pose.pose.position.x = float(p[0])
            pose.pose.position.y = float(p[1])
            pose.pose.position.z = 0.0
            gui_path.poses.append(pose)
            
        self.pub_planned_path.publish(gui_path)

    def publish_inflation_layer(self):
        if self.latest_map is None:
            return
            
        res = self.map_info['res']
        w = self.map_info['w']
        h = self.map_info['h']
        ox = self.map_info['ox']
        oy = self.map_info['oy']
        map_data = self.latest_map.data
        
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "inflation"
        marker.id = 100 # Different ID from frontiers
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.scale.x = res * 0.8
        marker.scale.y = res * 0.8
        marker.color.a = 0.3 # Transparent
        marker.color.r = 1.0 # Red
        marker.color.g = 0.5
        marker.color.b = 0.0
        
        # Find cells within 0.25m of occupied cells
        infl_radius_cells = int(math.ceil(0.25 / res))
        
        # For performance, only check around the robot
        rx_grid = int((self.robot_pose[0] - ox) / res)
        ry_grid = int((self.robot_pose[1] - oy) / res)
        window = int(3.0 / res) # Look in a 3m window around robot
        
        start_x = max(0, rx_grid - window)
        end_x = min(w, rx_grid + window)
        start_y = max(0, ry_grid - window)
        end_y = min(h, ry_grid + window)

        for gy in range(start_y, end_y):
            for gx in range(start_x, end_x):
                idx = gy * w + gx
                if map_data[idx] >= 50:
                    # Mark neighbors within radius
                    for dy in range(-infl_radius_cells, infl_radius_cells + 1):
                        for dx in range(-infl_radius_cells, infl_radius_cells + 1):
                            nx, ny = gx + dx, gy + dy
                            if 0 <= nx < w and 0 <= ny < h:
                                n_idx = ny * w + nx
                                # If free, add to visualization
                                if map_data[n_idx] < 50:
                                    p = Point()
                                    p.x = nx * res + ox + res/2
                                    p.y = ny * res + oy + res/2
                                    p.z = 0.01
                                    marker.points.append(p)
        
        # Convert to MarkerArray and publish
        array = MarkerArray()
        array.markers.append(marker)
        self.pub_markers.publish(array)

    def publish_frontiers(self, frontiers, selected_frontier=None):
        marker_array = MarkerArray()
        
        # Hide raw frontiers per user request - only show target
        # We can still keep the marker ID 2 active but empty if needed, 
        # or just not add it.
        
        # Highlight selected frontier
        if selected_frontier:
            target_marker = Marker()
            target_marker.header.frame_id = "map"
            target_marker.type = Marker.SPHERE
            target_marker.action = Marker.ADD
            target_marker.id = 10
            target_marker.pose.position.x = selected_frontier[0]
            target_marker.pose.position.y = selected_frontier[1]
            target_marker.pose.position.z = 0.2
            target_marker.scale.x = 0.4
            target_marker.scale.y = 0.4
            target_marker.scale.z = 0.4
            target_marker.color.a = 1.0
            target_marker.color.r = 1.0 # Yellow/Orange for target
            target_marker.color.g = 0.6
            target_marker.color.b = 0.0
            marker_array.markers.append(target_marker)

        self.pub_markers.publish(marker_array)

    def publish_robot_radius(self):
        if self.robot_pose is None: return
        
        marker_array = MarkerArray()
        
        radius_marker = Marker()
        radius_marker.header.frame_id = "map"
        radius_marker.type = Marker.SPHERE
        radius_marker.action = Marker.ADD
        radius_marker.id = 3
        
        # Position at robot center - smaller sphere for position
        radius_marker.pose.position.x = self.robot_pose[0]
        radius_marker.pose.position.y = self.robot_pose[1]
        radius_marker.pose.position.z = 0.1 # Slightly above ground
        
        # Diameter = 0.2 for a compact position marker
        radius_marker.scale.x = 0.15
        radius_marker.scale.y = 0.15
        radius_marker.scale.z = 0.15
        
        radius_marker.color.a = 0.5 # Semi-transparent
        radius_marker.color.r = 1.0 # Red
        radius_marker.color.g = 0.0
        radius_marker.color.b = 0.0
        
        marker_array.markers.append(radius_marker)
        self.pub_markers.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = ExplorationNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
