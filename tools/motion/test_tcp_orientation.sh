#!/usr/bin/env bash
set -euo pipefail

# Test a fixed TCP orientation at a known body_link position.
# Default behavior only solves IK and writes JSON. It does not move the robot.

WORKSPACE="${WORKSPACE:-/home/zrx/CR5_ros2_ws}"
SIDE="${SIDE:-left}"

# Use a safe test target in body_link. Override these with the latest cup xyz + z offset.
TEST_X="${TEST_X:-0.51595}"
TEST_Y="${TEST_Y:-0.16295}"
TEST_Z="${TEST_Z:--0.19821}"

TCP_ROLL_BODY="${TCP_ROLL_BODY:--80}"
TCP_PITCH_BODY="${TCP_PITCH_BODY:--20}"
TCP_YAW_BODY="${TCP_YAW_BODY:-30}"

POSE_JSON="${POSE_JSON:-/tmp/tcp_orientation_test_pose.json}"
JOINT_JSON="${JOINT_JSON:-/tmp/tcp_orientation_test_joints.json}"
MAX_FK_POSITION_ERROR="${MAX_FK_POSITION_ERROR:-0.03}"
IK_SEED="${IK_SEED:-0.025630 -0.201579 0.021561 -0.145502 -1.670416 0.887654 0.088716 0.374026}"
TARGET_TCP_Z_BODY="${TARGET_TCP_Z_BODY:-}"
MAX_TCP_Z_AXIS_ERROR_DEG="${MAX_TCP_Z_AXIS_ERROR_DEG:-10.0}"

SEND_TO_ROBOT="${SEND_TO_ROBOT:-0}"
AUTO_CONFIRM="${AUTO_CONFIRM:-0}"
DURATION="${DURATION:-2.0}"

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "${path}" ]]; then
    echo "[tcp-test] missing ${label}: ${path}" >&2
    exit 2
  fi
}

require_file "${WORKSPACE}/tools/motion/unix_solve_ik.py" "IK script"
require_file "${WORKSPACE}/tools/motion/ssh_send_arm_joints.sh" "robot send script"

echo
echo "========== TCP Orientation Test =========="
echo "[tcp-test] target xyz body_link: ${TEST_X}, ${TEST_Y}, ${TEST_Z}"
echo "[tcp-test] fixed TCP RPY body deg: ${TCP_ROLL_BODY}, ${TCP_PITCH_BODY}, ${TCP_YAW_BODY}"

/usr/bin/python3.10 - "${POSE_JSON}" "${TEST_X}" "${TEST_Y}" "${TEST_Z}" \
  "${TCP_ROLL_BODY}" "${TCP_PITCH_BODY}" "${TCP_YAW_BODY}" <<'PY'
import json
import math
import os
import sys

import numpy as np


def rpy_deg_to_R(roll_deg, pitch_deg, yaw_deg):
    r, p, y = [math.radians(float(v)) for v in (roll_deg, pitch_deg, yaw_deg)]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def R_to_quat_xyzw(R):
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q.tolist()


pose_path = sys.argv[1]
xyz = [float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])]
rpy = [float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])]
R = rpy_deg_to_R(*rpy)
T = np.eye(4, dtype=np.float64)
T[:3, :3] = R
T[:3, 3] = xyz
data = {
    "object_name": "tcp_orientation_test",
    "frame_id": "body_link",
    "T_body_tcp": T.tolist(),
    "tcp_position_xyz_m": xyz,
    "tcp_quat_xyzw": R_to_quat_xyzw(R),
    "tcp_rpy_body_deg": rpy,
}
os.makedirs(os.path.dirname(pose_path) or ".", exist_ok=True)
with open(pose_path, "w") as f:
    json.dump(data, f, indent=2)
print(f"[tcp-test] wrote pose: {pose_path}")
print(f"[tcp-test] quat xyzw: {np.asarray(data['tcp_quat_xyzw'])}")
PY

echo
echo "========== Solve IK =========="
read -r -a IK_SEED_ARGS <<< "${IK_SEED}"
if [[ "${#IK_SEED_ARGS[@]}" -ne 8 ]]; then
  echo "[tcp-test] IK_SEED must contain 8 joint values, got ${#IK_SEED_ARGS[@]}: ${IK_SEED}" >&2
  exit 2
fi
IK_ARGS=(
  "${WORKSPACE}/tools/motion/unix_solve_ik.py"
  --side "${SIDE}"
  --pose-json "${POSE_JSON}"
  --seed "${IK_SEED_ARGS[@]}"
  --output-json "${JOINT_JSON}"
  --max-fk-position-error "${MAX_FK_POSITION_ERROR}"
)
if [[ -n "${TARGET_TCP_Z_BODY}" ]]; then
  read -r -a TARGET_TCP_Z_BODY_ARGS <<< "${TARGET_TCP_Z_BODY}"
  if [[ "${#TARGET_TCP_Z_BODY_ARGS[@]}" -ne 3 ]]; then
    echo "[tcp-test] TARGET_TCP_Z_BODY must contain 3 values, got ${#TARGET_TCP_Z_BODY_ARGS[@]}: ${TARGET_TCP_Z_BODY}" >&2
    exit 2
  fi
  IK_ARGS+=(
    --target-tcp-z-body "${TARGET_TCP_Z_BODY_ARGS[@]}"
    --max-tcp-z-axis-error-deg "${MAX_TCP_Z_AXIS_ERROR_DEG}"
  )
fi
/usr/bin/python3.10 "${IK_ARGS[@]}"

echo
echo "[tcp-test] joint target ready: ${JOINT_JSON}"
echo "[tcp-test] SEND_TO_ROBOT=${SEND_TO_ROBOT}"

if [[ "${SEND_TO_ROBOT}" != "1" ]]; then
  echo "[tcp-test] stopped before robot motion. Set SEND_TO_ROBOT=1 to enable the final send gate."
  exit 0
fi

if [[ "${AUTO_CONFIRM}" != "1" ]]; then
  read -r -p "Type SEND to execute this TCP orientation test on the robot: " confirm
  if [[ "${confirm}" != "SEND" ]]; then
    echo "[tcp-test] send cancelled"
    exit 0
  fi
fi

TARGET_JSON="${JOINT_JSON}" SIDE="${SIDE}" DURATION="${DURATION}" \
  "${WORKSPACE}/tools/motion/ssh_send_arm_joints.sh"
