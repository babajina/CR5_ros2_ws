#!/usr/bin/env bash
set -euo pipefail

# Serial one-shot pipeline for a safe pick attempt:
#   1. Capture one RGB-D frame from robot ROS2 topics.
#   2. Run Grounded-SAM2 to write FoundationPose mask.
#   3. Run FoundationPose once.
#   4. Convert camera pose to body_link/TCP pose.
#   5. Solve local IK.
#   6. Optionally copy the joint target to the robot and execute it over SSH.
#
# This script does not move the robot unless SEND_TO_ROBOT=1 and the final prompt is confirmed.

WORKSPACE="${WORKSPACE:-/home/zrx/CR5_ros2_ws}"
FOUNDATIONPOSE_DIR="${FOUNDATIONPOSE_DIR:-/home/zrx/FoundationPose}"
GSAM2_DIR="${GSAM2_DIR:-/home/zrx/Grounded-SAM-2}"
SCENE_DIR="${SCENE_DIR:-${FOUNDATIONPOSE_DIR}/demo_data/cup0}"
MESH_FILE="${MESH_FILE:-${SCENE_DIR}/mesh/cup.obj}"
DEBUG_DIR="${DEBUG_DIR:-${FOUNDATIONPOSE_DIR}/debug}"
T_BODY_CAMERA="${T_BODY_CAMERA:-${WORKSPACE}/handeye_result/T_body_camera.txt}"

IMAGE_TOPIC="${IMAGE_TOPIC:-/camera/color/image_raw}"
DEPTH_TOPIC="${DEPTH_TOPIC:-/camera/depth/image_raw}"
CAMERA_INFO_TOPIC="${CAMERA_INFO_TOPIC:-/camera/color/camera_info}"

ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-128}"
RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
ROS_NET_IF="${ROS_NET_IF:-wlo1}"
ROBOT_IP="${ROBOT_IP:-192.168.20.254}"
ROS_PYTHON_ENV="${ROS_PYTHON_ENV:-gsam2}"
ROS_PYTHON="${ROS_PYTHON:-/home/zrx/miniconda3/envs/${ROS_PYTHON_ENV}/bin/python}"

TEXT_PROMPT="${TEXT_PROMPT:-cup.}"
FOUNDATIONPOSE_ENV="${FOUNDATIONPOSE_ENV:-foundationpose}"
FOUNDATIONPOSE_DEBUG="${FOUNDATIONPOSE_DEBUG:-2}"
CAPTURE_TIMEOUT="${CAPTURE_TIMEOUT:-20s}"
FOUNDATIONPOSE_TIMEOUT="${FOUNDATIONPOSE_TIMEOUT:-180s}"

SIDE="${SIDE:-left}"
POSE_JSON="${POSE_JSON:-/tmp/cup_pose_body.json}"
JOINT_JSON="${JOINT_JSON:-/tmp/unix_${SIDE}_arm_joints.json}"
MAX_FK_POSITION_ERROR="${MAX_FK_POSITION_ERROR:-0.03}"
TARGET_TCP_Z_BODY="${TARGET_TCP_Z_BODY:-}"
MAX_TCP_Z_AXIS_ERROR_DEG="${MAX_TCP_Z_AXIS_ERROR_DEG:-10.0}"
IK_PHI_STEP_DEG="${IK_PHI_STEP_DEG:-10.0}"
IK_RANDOM_SEEDS="${IK_RANDOM_SEEDS:-24}"
IK_SEED="${IK_SEED:-}"

GRASP_X="${GRASP_X:-0.0}"
GRASP_Y="${GRASP_Y:-0.0}"
GRASP_Z="${GRASP_Z:-0.0}"
GRASP_ROLL="${GRASP_ROLL:-0.0}"
GRASP_PITCH="${GRASP_PITCH:-0.0}"
GRASP_YAW="${GRASP_YAW:-0.0}"

TCP_ROLL_BODY="${TCP_ROLL_BODY:-}"
TCP_PITCH_BODY="${TCP_PITCH_BODY:-}"
TCP_YAW_BODY="${TCP_YAW_BODY:-}"
TCP_OFFSET_X_BODY="${TCP_OFFSET_X_BODY:-0.0}"
TCP_OFFSET_Y_BODY="${TCP_OFFSET_Y_BODY:-0.0}"
TCP_OFFSET_Z_BODY="${TCP_OFFSET_Z_BODY:-0.0}"
TCP_EXTRA_ROLL="${TCP_EXTRA_ROLL:-0.0}"
TCP_EXTRA_PITCH="${TCP_EXTRA_PITCH:-0.0}"
TCP_EXTRA_YAW="${TCP_EXTRA_YAW:-0.0}"

SEND_TO_ROBOT="${SEND_TO_ROBOT:-0}"
AUTO_CONFIRM="${AUTO_CONFIRM:-0}"

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "${path}" ]]; then
    echo "[pick-once] missing ${label}: ${path}" >&2
    exit 2
  fi
}

require_file "${MESH_FILE}" "mesh"
require_file "${T_BODY_CAMERA}" "T_body_camera"
require_file "${WORKSPACE}/tools/vision/run_gsam2_mask.sh" "GSAM2 adapter"
require_file "${WORKSPACE}/tools/vision/foundationpose_rgbd_capture.py" "RGB-D capture script"
require_file "${WORKSPACE}/tools/vision/foundationpose_pose_to_body.py" "pose conversion script"
require_file "${WORKSPACE}/tools/motion/unix_solve_ik.py" "IK script"

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID RMW_IMPLEMENTATION ROS_LOCALHOST_ONLY
export WORKSPACE FOUNDATIONPOSE_DIR GSAM2_DIR SCENE_DIR TEXT_PROMPT
if [[ -z "${CYCLONEDDS_URI:-}" ]]; then
  export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${ROS_NET_IF}\"/></Interfaces><AllowMulticast>true</AllowMulticast></General><Discovery><Peers><Peer Address=\"${ROBOT_IP}\"/></Peers></Discovery></Domain></CycloneDDS>"
fi

mkdir -p "${SCENE_DIR}/rgb" "${SCENE_DIR}/depth" "${SCENE_DIR}/masks" "${DEBUG_DIR}"

echo
echo "========== Step 1/6: capture RGB-D =========="
timeout "${CAPTURE_TIMEOUT}" "${ROS_PYTHON}" \
  "${WORKSPACE}/tools/vision/foundationpose_rgbd_capture.py" \
  --image-topic "${IMAGE_TOPIC}" \
  --depth-topic "${DEPTH_TOPIC}" \
  --camera-info-topic "${CAMERA_INFO_TOPIC}" \
  --output-dir "${SCENE_DIR}" \
  --frame-id 0 \
  --once

require_file "${SCENE_DIR}/rgb/000000.png" "captured RGB"
require_file "${SCENE_DIR}/depth/000000.png" "captured depth"
require_file "${SCENE_DIR}/cam_K.txt" "captured camera intrinsics"

echo
echo "========== Step 2/6: run Grounded-SAM2 =========="
"${WORKSPACE}/tools/vision/run_gsam2_mask.sh"
require_file "${SCENE_DIR}/masks/000000.png" "SAM mask"

echo
echo "========== Step 3/6: run FoundationPose =========="
(
  cd "${FOUNDATIONPOSE_DIR}"
  timeout "${FOUNDATIONPOSE_TIMEOUT}" conda run -n "${FOUNDATIONPOSE_ENV}" python run_demo.py \
    --mesh_file "${MESH_FILE}" \
    --test_scene_dir "${SCENE_DIR}" \
    --debug "${FOUNDATIONPOSE_DEBUG}" \
    --debug_dir "${DEBUG_DIR}"
)

require_file "${DEBUG_DIR}/ob_in_cam/000000.txt" "FoundationPose pose"

echo
echo "========== Step 4/6: camera pose -> body_link TCP pose =========="
POSE_ARGS=(
  "${WORKSPACE}/tools/vision/foundationpose_pose_to_body.py"
  --T-camera-object "${DEBUG_DIR}/ob_in_cam/000000.txt" \
  --T-body-camera "${T_BODY_CAMERA}" \
  --output-json "${POSE_JSON}" \
  --grasp-xyz "${GRASP_X}" "${GRASP_Y}" "${GRASP_Z}" \
  --grasp-rpy-deg "${GRASP_ROLL}" "${GRASP_PITCH}" "${GRASP_YAW}" \
  --tcp-offset-body "${TCP_OFFSET_X_BODY}" "${TCP_OFFSET_Y_BODY}" "${TCP_OFFSET_Z_BODY}" \
  --tcp-extra-rpy-deg "${TCP_EXTRA_ROLL}" "${TCP_EXTRA_PITCH}" "${TCP_EXTRA_YAW}"
)
if [[ -n "${TCP_ROLL_BODY}" || -n "${TCP_PITCH_BODY}" || -n "${TCP_YAW_BODY}" ]]; then
  if [[ -z "${TCP_ROLL_BODY}" || -z "${TCP_PITCH_BODY}" || -z "${TCP_YAW_BODY}" ]]; then
    echo "[pick-once] TCP_ROLL_BODY/TCP_PITCH_BODY/TCP_YAW_BODY must be set together" >&2
    exit 2
  fi
  POSE_ARGS+=(--tcp-rpy-body-deg "${TCP_ROLL_BODY}" "${TCP_PITCH_BODY}" "${TCP_YAW_BODY}")
fi
"${ROS_PYTHON}" "${POSE_ARGS[@]}"

require_file "${POSE_JSON}" "body pose json"

echo
echo "========== Step 5/6: solve IK locally =========="
if [[ -n "${TARGET_TCP_Z_BODY}" ]]; then
  require_file "${WORKSPACE}/tools/motion/search_tcp_axis_grasp.py" "axis-constrained IK script"
  read -r -a TARGET_TCP_Z_BODY_ARGS <<< "${TARGET_TCP_Z_BODY}"
  if [[ "${#TARGET_TCP_Z_BODY_ARGS[@]}" -ne 3 ]]; then
    echo "[pick-once] TARGET_TCP_Z_BODY must contain 3 values, got ${#TARGET_TCP_Z_BODY_ARGS[@]}: ${TARGET_TCP_Z_BODY}" >&2
    exit 2
  fi
  AXIS_IK_ARGS=(
    "${WORKSPACE}/tools/motion/search_tcp_axis_grasp.py"
    --side "${SIDE}"
    --pose-json "${POSE_JSON}"
    --target-tcp-z-body "${TARGET_TCP_Z_BODY_ARGS[@]}"
    --output-json "${JOINT_JSON}"
    --max-fk-position-error "${MAX_FK_POSITION_ERROR}"
    --max-tcp-z-axis-error-deg "${MAX_TCP_Z_AXIS_ERROR_DEG}"
    --phi-step-deg "${IK_PHI_STEP_DEG}"
    --random-seeds "${IK_RANDOM_SEEDS}"
  )
  if [[ -n "${IK_SEED}" ]]; then
    read -r -a IK_SEED_ARGS <<< "${IK_SEED}"
    if [[ "${#IK_SEED_ARGS[@]}" -ne 8 ]]; then
      echo "[pick-once] IK_SEED must contain 8 joint values, got ${#IK_SEED_ARGS[@]}: ${IK_SEED}" >&2
      exit 2
    fi
    AXIS_IK_ARGS+=(--seed "${IK_SEED_ARGS[@]}")
  fi
  /usr/bin/python3.10 "${AXIS_IK_ARGS[@]}"
else
  /usr/bin/python3.10 "${WORKSPACE}/tools/motion/unix_solve_ik.py" \
    --side "${SIDE}" \
    --pose-json "${POSE_JSON}" \
    --output-json "${JOINT_JSON}" \
    --max-fk-position-error "${MAX_FK_POSITION_ERROR}"
fi

require_file "${JOINT_JSON}" "joint target json"

echo
echo "========== Step 6/6: robot send gate =========="
echo "[pick-once] joint target ready: ${JOINT_JSON}"
echo "[pick-once] SEND_TO_ROBOT=${SEND_TO_ROBOT}"

if [[ "${SEND_TO_ROBOT}" != "1" ]]; then
  echo "[pick-once] stopped before robot motion. Set SEND_TO_ROBOT=1 to enable the final send gate."
  exit 0
fi

if [[ "${AUTO_CONFIRM}" != "1" ]]; then
  read -r -p "Type SEND to execute this joint target on the robot: " confirm
  if [[ "${confirm}" != "SEND" ]]; then
    echo "[pick-once] send cancelled"
    exit 0
  fi
fi

TARGET_JSON="${JOINT_JSON}" SIDE="${SIDE}" "${WORKSPACE}/tools/motion/ssh_send_arm_joints.sh"
