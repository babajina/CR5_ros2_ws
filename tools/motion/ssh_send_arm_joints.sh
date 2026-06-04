#!/usr/bin/env bash
set -euo pipefail

# Copy a solved joint JSON to the robot and execute the FollowJointTrajectory sender there.
#
# Input:
#   /tmp/unix_left_arm_joints.json by default, produced by tools/motion/unix_solve_ik.py
#
# The robot side has control_msgs and the arm controllers, so the final action command
# is deliberately run over SSH on the robot instead of from this local conda setup.

WORKSPACE="${WORKSPACE:-/home/zrx/CR5_ros2_ws}"
ROBOT_HOST="${ROBOT_HOST:-unix_ai@192.168.20.254}"
REMOTE_DIR="${REMOTE_DIR:-/home/unix_ai/unix_debug/cr5_pipeline}"
ROBOT_SDK_ROOT="${ROBOT_SDK_ROOT:-/home/unix_ai/unix_debug}"
TARGET_JSON="${TARGET_JSON:-${1:-/tmp/unix_left_arm_joints.json}}"

SIDE="${SIDE:-left}"
DURATION="${DURATION:-2.0}"
SERVER_TIMEOUT="${SERVER_TIMEOUT:-5.0}"
SEND_BACKEND="${SEND_BACKEND:-action}"
CONTROL_PATH="${CONTROL_PATH:-/tmp/unix_ai_ssh_%r_%h_%p}"
SSH_OPTS=(
  -o ControlMaster=auto
  -o ControlPersist=60
  -o ControlPath="${CONTROL_PATH}"
)

if [[ "${SIDE}" == "left" ]]; then
  ACTION_NAME="${ACTION_NAME:-/left_arm_joint_trajectory_position_controller/follow_joint_trajectory}"
else
  ACTION_NAME="${ACTION_NAME:-/right_arm_joint_trajectory_position_controller/follow_joint_trajectory}"
fi

if [[ ! -f "${TARGET_JSON}" ]]; then
  echo "[ssh-send] missing target json: ${TARGET_JSON}" >&2
  exit 2
fi

echo "[ssh-send] robot=${ROBOT_HOST}"
echo "[ssh-send] target=${TARGET_JSON}"
echo "[ssh-send] action=${ACTION_NAME}"
echo "[ssh-send] backend=${SEND_BACKEND}"

ssh "${SSH_OPTS[@]}" "${ROBOT_HOST}" "mkdir -p '${REMOTE_DIR}/tools' '${REMOTE_DIR}/tmp'"
scp "${SSH_OPTS[@]}" "${WORKSPACE}/tools/motion/unix_send_arm_joints.py" "${ROBOT_HOST}:${REMOTE_DIR}/tools/unix_send_arm_joints.py"
scp "${SSH_OPTS[@]}" "${TARGET_JSON}" "${ROBOT_HOST}:${REMOTE_DIR}/tmp/joints.json"

ssh "${SSH_OPTS[@]}" "${ROBOT_HOST}" \
  REMOTE_DIR="${REMOTE_DIR}" \
  SIDE="${SIDE}" \
  ACTION_NAME="${ACTION_NAME}" \
  DURATION="${DURATION}" \
  SERVER_TIMEOUT="${SERVER_TIMEOUT}" \
  SEND_BACKEND="${SEND_BACKEND}" \
  ROBOT_SDK_ROOT="${ROBOT_SDK_ROOT}" \
  bash -s <<'REMOTE_SCRIPT'
set -euo pipefail
set +u
source /opt/ros/humble/setup.bash
source /home/unix_ai/work/controller/install/setup.bash
set -u
export ROS_DOMAIN_ID=128
export PYTHONPATH="${ROBOT_SDK_ROOT}:${PYTHONPATH:-}"
echo "[ssh-send:remote] CYCLONEDDS_URI=${CYCLONEDDS_URI:-<unset>}"
echo "[ssh-send:remote] ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-<unset>}"
echo "[ssh-send:remote] RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-<unset>}"
echo "[ssh-send:remote] ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-<unset>}"
echo "[ssh-send:remote] actions:"
timeout 8 ros2 action list -t | grep trajectory || true
echo "[ssh-send:remote] action info:"
timeout 8 ros2 action info -t "${ACTION_NAME}" || true
echo "[ssh-send:remote] joint states:"
timeout 8 ros2 topic list | grep /joint_states || true
if [[ "${SEND_BACKEND}" == "cli" ]]; then
  GOAL_JSON="$(python3 - "${REMOTE_DIR}/tmp/joints.json" "${DURATION}" <<'PY'
import json
import sys

target_path = sys.argv[1]
duration = float(sys.argv[2])
with open(target_path) as f:
    target = json.load(f)

sec = int(duration)
nanosec = int((duration - sec) * 1e9)
goal = {
    "trajectory": {
        "joint_names": target["joint_names"],
        "points": [
            {
                "positions": [float(x) for x in target["positions"]],
                "time_from_start": {"sec": sec, "nanosec": nanosec},
            }
        ],
    },
    "goal_time_tolerance": {"sec": 1, "nanosec": 0},
}
print(json.dumps(goal))
PY
  )"
  echo "[ssh-send:remote] ros2 action send_goal"
  ros2 action send_goal \
    "${ACTION_NAME}" \
    control_msgs/action/FollowJointTrajectory \
    "${GOAL_JSON}"
else
  python3 "${REMOTE_DIR}/tools/unix_send_arm_joints.py" \
    --side "${SIDE}" \
    --target-json "${REMOTE_DIR}/tmp/joints.json" \
    --backend "${SEND_BACKEND}" \
    --sdk-root "${ROBOT_SDK_ROOT}" \
    --action-name "${ACTION_NAME}" \
    --duration "${DURATION}" \
    --server-timeout "${SERVER_TIMEOUT}"
fi
REMOTE_SCRIPT
