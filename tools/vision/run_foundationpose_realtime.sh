#!/usr/bin/env bash
set -euo pipefail

# Shared realtime loop:
#   one ROS2 RGB-D topic set -> FoundationPose scene files -> optional SAM -> FoundationPose
#   -> camera-frame PoseStamped topic -> live viewer.
#
# Before running:
#   Prefer using one of the mode-specific wrappers:
#     tools/run_foundationpose_local_realsense.sh
#     tools/run_foundationpose_ssh_robot.sh
#   1. Make sure the selected RGB-D topics are publishing.
#   2. Make sure /home/zrx/FoundationPose conda env "foundationpose" works.
#   3. Make sure /home/zrx/Grounded-SAM-2 conda env "gsam2" works.

ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

WORKSPACE="/home/zrx/CR5_ros2_ws"
FOUNDATIONPOSE_DIR="/home/zrx/FoundationPose"
GSAM2_DIR="${GSAM2_DIR:-/home/zrx/Grounded-SAM-2}"
SCENE_DIR="${FOUNDATIONPOSE_DIR}/demo_data/cup0"
MESH_FILE="${SCENE_DIR}/mesh/cup.obj"
DEBUG_DIR="${FOUNDATIONPOSE_DIR}/debug"
# Default vision output is camera-frame only. Set T_BODY_CAMERA and
# BODY_POSE_TOPIC explicitly if a body-frame pose is needed for debugging.
T_BODY_CAMERA="${T_BODY_CAMERA:-}"

IMAGE_TOPIC="${IMAGE_TOPIC:-/cam/color/image_raw}"
DEPTH_TOPIC="${DEPTH_TOPIC:-/cam/depth/image_raw}"
CAMERA_INFO_TOPIC="${CAMERA_INFO_TOPIC:-/cam/color/camera_info}"
POSE_TOPIC="${POSE_TOPIC:-/foundationpose/object_pose}"
XYZ_TOPIC="${XYZ_TOPIC:-/foundationpose/object_xyz}"
BODY_POSE_TOPIC="${BODY_POSE_TOPIC:-}"
POINTCLOUD_VIEWER="${POINTCLOUD_VIEWER:-0}"

FOUNDATIONPOSE_PERIOD="2.0"
FOUNDATIONPOSE_DEBUG="2"
ROS_PYTHON_ENV="${ROS_PYTHON_ENV:-gsam2}"
ROS_PYTHON="${ROS_PYTHON:-/home/zrx/miniconda3/envs/${ROS_PYTHON_ENV}/bin/python}"
SAM_TIMEOUT="${SAM_TIMEOUT:-120.0}"
TEXT_PROMPT="${TEXT_PROMPT:-white cup.}"
GSAM2_OUTPUT_DIR="${GSAM2_OUTPUT_DIR:-${GSAM2_DIR}/outputs/cup_foundationpose}"

# The command must write:
#   ${SCENE_DIR}/masks/000000.png
# Default adapter runs Grounded-SAM2 on ${SCENE_DIR}/rgb/000000.png.
ENABLE_SAM="${ENABLE_SAM:-1}"
SAM_COMMAND="${SAM_COMMAND:-}"
if [[ -z "${SAM_COMMAND}" && "${ENABLE_SAM}" == "1" ]]; then
  SAM_COMMAND="${WORKSPACE}/tools/vision/run_gsam2_mask.sh"
fi

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID
export WORKSPACE FOUNDATIONPOSE_DIR GSAM2_DIR SCENE_DIR TEXT_PROMPT
export OUTPUT_DIR="${GSAM2_OUTPUT_DIR}"

ARGS=(
  "${WORKSPACE}/tools/vision/foundationpose_realtime_loop.py"
  --image-topic "${IMAGE_TOPIC}"
  --depth-topic "${DEPTH_TOPIC}"
  --camera-info-topic "${CAMERA_INFO_TOPIC}"
  --pose-topic "${POSE_TOPIC}"
  --xyz-topic "${XYZ_TOPIC}"
  --body-pose-topic "${BODY_POSE_TOPIC}"
  --foundationpose-dir "${FOUNDATIONPOSE_DIR}"
  --scene-dir "${SCENE_DIR}"
  --mesh-file "${MESH_FILE}"
  --debug-dir "${DEBUG_DIR}"
  --foundationpose-period "${FOUNDATIONPOSE_PERIOD}"
  --foundationpose-debug "${FOUNDATIONPOSE_DEBUG}"
  --sam-timeout "${SAM_TIMEOUT}"
)

if [[ -n "${T_BODY_CAMERA}" ]]; then
  ARGS+=(--T-body-camera "${T_BODY_CAMERA}")
fi

if [[ "${POINTCLOUD_VIEWER}" == "1" ]]; then
  ARGS+=(--pointcloud-viewer)
fi

if [[ -n "${SAM_COMMAND}" ]]; then
  ARGS+=(--sam-command "${SAM_COMMAND}")
fi

"${ROS_PYTHON}" "${ARGS[@]}"
