cmake_minimum_required(VERSION 3.5)
project(td3)

# Default to C99
if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
endif()

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # uncomment the line when a copyright and license is not present in all source files
  #set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # uncomment the line when this package is not in a git repo
  #set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

install(
  DIRECTORY
    launch
    models
    scripts
    urdf
    worlds
  DESTINATION
    share/${PROJECT_NAME}/
)

ament_python_install_package(${PROJECT_NAME})

install(
  PROGRAMS
    scripts/replay_buffer.py
    scripts/test_velodyne_node.py
    scripts/test_velodyne_node_irl.py
    scripts/test_velodyne_node_irl_transformer.py
    scripts/train_velodyne_node_transformer_pid.py
    scripts/train_velodyne_node_BSRS.py
    scripts/train_velodyne_node_potential_bias.py
    scripts/train_velodyne_node_boxes.py
    scripts/train_velodyne_node.py
    scripts/train_velodyne_node_variable.py
    scripts/train_velodyne_node_pid.py
    scripts/train_velodyne_node_potential.py
    scripts/train_velodyne_node_transformer.py
    scripts/train_velodyne_node_transformer_variable.py
    scripts/test_velodyne_node_boxes.py
    scripts/point_cloud2.py
    scripts/pid.py
    scripts/exploration_node.py
    launch/multi_robot_scenario.launch.py
    launch/robot_state_publisher.launch.py
    launch/training_simulation.launch.py
    launch/training_simulation_potential.launch.py
    launch/training_simulation_transformer.launch.py
    launch/training_simulation_pid.launch.py
    launch/test_simulation.launch.py    
    launch/pioneer3dx.rviz
    launch/exploration.launch.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
