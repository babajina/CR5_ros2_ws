#!/bin/bash

# 系统 ROS 节点
gnome-terminal -- bash -c "
unset PYTHONPATH
unset PYTHONHOME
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
export PATH=\$(echo \"\$PATH\" | tr ':' '\n' | grep -v 'miniconda3' | paste -sd ':' -)
source /opt/ros/humble/setup.bash
source ~/CR5_ros2_ws/install/setup.bash
ros2 run hand_control hand_node
exec bash
"

sleep 1
gnome-terminal -- bash -c "
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gsam2
source /opt/ros/humble/setup.bash
source ~/CR5_ros2_ws/install/setup.bash
python src/cr5_control/cr5_control/handeye_node.py
exec bash
"

sleep 1
# Conda + FastSAM 节点
gnome-terminal -- bash -c "
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gsam2
source /opt/ros/humble/setup.bash
source ~/CR5_ros2_ws/install/setup.bash
python src/cam_control/aruco_node.py
exec bash
"
