#!/usr/bin/env bash
set -euo pipefail

# Fixed SSH/robot-camera vision program.
# Input topics:
#   /camera/color/image_raw
#   /camera/depth/image_raw
#   /camera/color/camera_info
# Output topic:
#   /foundationpose/ssh/object_pose     geometry_msgs/PoseStamped

set +u
source /opt/ros/humble/setup.bash
set -u

export ROS_DOMAIN_ID=128

echo "[foundationpose-ssh] ROS_DOMAIN_ID=${ROS_DOMAIN_ID}"

/home/zrx/miniconda3/envs/gsam2/bin/python \
  /home/zrx/CR5_ros2_ws/tools/vision/foundationpose_realtime_loop.py \
  --image-topic /camera/color/image_raw \
  --depth-topic /camera/depth/image_raw \
  --camera-info-topic /camera/color/camera_info \
  --pose-topic /foundationpose/ssh/object_pose \
  --xyz-topic "" \
  --body-pose-topic "" \
  --foundationpose-dir /home/zrx/FoundationPose \
  --scene-dir /home/zrx/FoundationPose/demo_data/cup0 \
  --mesh-file /home/zrx/FoundationPose/demo_data/cup0/mesh/cup.obj \
  --debug-dir /home/zrx/FoundationPose/debug \
  --foundationpose-period 2.0 \
  --foundationpose-debug 2 \
  --sam-timeout 120.0 \
  --sam-command /home/zrx/CR5_ros2_ws/tools/vision/run_gsam2_mask.sh \
  --pointcloud-viewer
