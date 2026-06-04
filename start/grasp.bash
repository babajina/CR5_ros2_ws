#!/bin/bash

export ROS_DOMAIN_ID=128

# 系统 ROS 节点
gnome-terminal -- bash -c "
unset PYTHONPATH
unset PYTHONHOME
export ROS_DOMAIN_ID=128
export PATH=\$(echo \"\$PATH\" | tr ':' '\n' | grep -v 'miniconda3' | paste -sd ':' -)
source /opt/ros/humble/setup.bash
source ~/CR5_ros2_ws/install/setup.bash
ros2 run cr5_control cr5_node
exec bash
"

sleep 1

gnome-terminal -- bash -c "
unset PYTHONPATH
unset PYTHONHOME
export ROS_DOMAIN_ID=128
export PATH=\$(echo \"\$PATH\" | tr ':' '\n' | grep -v 'miniconda3' | paste -sd ':' -)
source /opt/ros/humble/setup.bash
source ~/CR5_ros2_ws/install/setup.bash
ros2 run cr5_control grasp_node
exec bash
"

gnome-terminal -- bash -c "
unset PYTHONPATH
unset PYTHONHOME
export ROS_DOMAIN_ID=128
export PATH=\$(echo \"\$PATH\" | tr ':' '\n' | grep -v 'miniconda3' | paste -sd ':' -)
source /opt/ros/humble/setup.bash
source ~/CR5_ros2_ws/install/setup.bash
ros2 run hand_control hand_node
exec bash
"

sleep 1

# Conda + FastSAM 节点
gnome-terminal -- bash -c "
export ROS_DOMAIN_ID=128
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gsam2
source /opt/ros/humble/setup.bash
source ~/CR5_ros2_ws/install/setup.bash
python src/cam_control/realsense_node.py
exec bash
"
