#!/usr/bin/env bash
set -euo pipefail

# Compatibility entrypoint. The fixed SSH/robot-camera program is:
#   tools/vision/run_foundationpose_ssh_robot.sh
exec /home/zrx/CR5_ros2_ws/tools/vision/run_foundationpose_ssh_robot.sh
