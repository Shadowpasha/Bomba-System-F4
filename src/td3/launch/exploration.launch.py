#!/usr/bin/env python3

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch.actions import AppendEnvironmentVariable
from launch_ros.actions import Node

def generate_launch_description():
    # --- Configuration ---
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    world_file_name = 'small_house.world'
    
    # Paths
    pkg_td3 = get_package_share_directory('td3')
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')
    pkg_slam_toolbox = get_package_share_directory('slam_toolbox')
    
    world_path = os.path.join(pkg_td3, 'worlds', world_file_name)
    rviz_file = os.path.join(pkg_td3, 'launch', 'pioneer3dx.rviz') # Re-using existing rviz config for now
    
    # --- Environment Configuration ---
    # Ensure GAZEBO_MODEL_PATH includes the 'models' directory of the 'td3' package
    # This allows Gazebo to find 'model://td_robot'
    # We also add the user's local gazebo models path to ensure AWS/other global models are found
    
    model_path = os.path.join(pkg_td3, 'models')
    user_models_path = os.path.expanduser("~/.gazebo/models")
    workspace_install_path = os.path.join(os.path.dirname(os.path.dirname(pkg_td3)), 'lib')
    
    set_model_path = AppendEnvironmentVariable(
        'GAZEBO_MODEL_PATH',
        os.path.join(model_path, '') + os.pathsep + os.path.join(user_models_path, '')
    )
    
    set_plugin_path = AppendEnvironmentVariable(
        'GAZEBO_PLUGIN_PATH',
        workspace_install_path
    )
    
    # --- Gazebo ---
    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gzserver.launch.py')
        ),
        launch_arguments={'world': world_path}.items(),
    )

    gazebo_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gzclient.launch.py')
        ),
    )

    # --- Robot State Publisher ---
    robot_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_td3, 'launch', 'robot_state_publisher.launch.py')
        ),
        launch_arguments={'use_sim_time': use_sim_time}.items(),
    )

    # --- SLAM Toolbox ---
    slam_toolbox = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_slam_toolbox, 'launch', 'online_async_launch.py')
        ),
        launch_arguments={
            'use_sim_time': use_sim_time,
            # 'slam_params_file': slam_params_file # Use default for now
        }.items(),
    )

    # --- Exploration Node ---
    exploration_node = Node(
        package='td3',
        executable='exploration_node.py',
        name='exploration_node',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}]
    )

    # --- Static TF for SLAM ---
    # slam_toolbox defaults to base_frame='base_footprint', but our robot uses 'base_link'
    # Publish static transform base_link -> base_footprint (identity) to satisfy SLAM
    tf_base_footprint = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_footprint_publisher',
        arguments=['0', '0', '0', '0', '0', '0', 'base_link', 'base_footprint'],
        parameters=[{'use_sim_time': use_sim_time}]
    )

    # --- RViz ---
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_file],
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen'
    )

    # --- Dashboard Support ---
    rosbridge_server = Node(
        package='rosbridge_server',
        executable='rosbridge_websocket',
        name='rosbridge_websocket',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}]
    )

    web_video_server = Node(
        package='web_video_server',
        executable='web_video_server',
        name='web_video_server',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}]
    )

    return LaunchDescription([
        set_model_path,
        set_plugin_path,
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation (Gazebo) clock if true'
        ),
        gazebo_server,
        gazebo_client,
        robot_state_publisher,
        slam_toolbox,
        tf_base_footprint,
        rviz,
        exploration_node,
        rosbridge_server,
        web_video_server,
    ])
