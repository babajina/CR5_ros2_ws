#!/usr/bin/env python3
"""
Convert FoundationPose object pose from camera frame into robot body frame.

FoundationPose output:
  T_camera_object = camera_color_optical_frame <- object

Hand-eye output:
  T_body_camera = body_link <- camera_color_optical_frame

Result:
  T_body_object = T_body_camera @ T_camera_object
"""

import argparse
import json
import math
import os
from typing import List

import numpy as np


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def rpy_deg_to_R(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = [math.radians(v) for v in (roll_deg, pitch_deg, yaw_deg)]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def R_to_quat_xyzw(R: np.ndarray) -> List[float]:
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


def load_T(path: str, name: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing {name}: {path}")
    T = np.loadtxt(path, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(T)):
        raise ValueError(f"{name} contains non-finite values: {path}")
    return T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert FoundationPose camera pose into body_link pose.")
    parser.add_argument(
        "--T-body-camera",
        default="./handeye_result/T_body_camera.txt",
        help="Hand-eye matrix: body_link <- camera_color_optical_frame.",
    )
    parser.add_argument(
        "--T-camera-object",
        default="/home/zrx/FoundationPose/debug/ob_in_cam/000000.txt",
        help="FoundationPose output matrix: camera_color_optical_frame <- object.",
    )
    parser.add_argument("--object-name", default="cup")
    parser.add_argument("--output-json", default="", help="Optional JSON output path.")
    parser.add_argument(
        "--grasp-xyz",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("X", "Y", "Z"),
        help="TCP offset in object frame, meters.",
    )
    parser.add_argument(
        "--grasp-rpy-deg",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("ROLL", "PITCH", "YAW"),
        help="TCP orientation in object frame, degrees.",
    )
    parser.add_argument(
        "--tcp-rpy-body-deg",
        type=float,
        nargs=3,
        default=None,
        metavar=("ROLL", "PITCH", "YAW"),
        help="Optional fixed TCP orientation in body_link frame, degrees. Position still comes from object pose.",
    )
    parser.add_argument(
        "--tcp-offset-body",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("X", "Y", "Z"),
        help="TCP position offset in body_link frame, meters. Applied after object-frame grasp offset.",
    )
    parser.add_argument(
        "--tcp-extra-rpy-deg",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("ROLL", "PITCH", "YAW"),
        help="Extra TCP-local rotation applied after the base TCP orientation, degrees.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    T_body_camera = load_T(args.T_body_camera, "T_body_camera")
    T_camera_object = load_T(args.T_camera_object, "T_camera_object")
    T_body_object = T_body_camera @ T_camera_object

    T_object_tcp = make_T(rpy_deg_to_R(*args.grasp_rpy_deg), np.asarray(args.grasp_xyz))
    T_body_tcp = T_body_object @ T_object_tcp
    if args.tcp_rpy_body_deg is not None:
        T_body_tcp[:3, :3] = rpy_deg_to_R(*args.tcp_rpy_body_deg)
    T_body_tcp[:3, 3] += np.asarray(args.tcp_offset_body, dtype=np.float64)
    T_body_tcp[:3, :3] = T_body_tcp[:3, :3] @ rpy_deg_to_R(*args.tcp_extra_rpy_deg)

    result = {
        "object_name": args.object_name,
        "frame_id": "body_link",
        "T_body_object": T_body_object.tolist(),
        "T_body_tcp": T_body_tcp.tolist(),
        "tcp_orientation_mode": "fixed_body_rpy_deg" if args.tcp_rpy_body_deg is not None else "object_relative",
        "tcp_rpy_body_deg": args.tcp_rpy_body_deg,
        "tcp_offset_body_m": args.tcp_offset_body,
        "tcp_extra_rpy_deg": args.tcp_extra_rpy_deg,
        "object_position_xyz_m": T_body_object[:3, 3].tolist(),
        "object_quat_xyzw": R_to_quat_xyzw(T_body_object[:3, :3]),
        "tcp_position_xyz_m": T_body_tcp[:3, 3].tolist(),
        "tcp_quat_xyzw": R_to_quat_xyzw(T_body_tcp[:3, :3]),
    }

    print("T_body_object = body_link <- object")
    print(np.array2string(T_body_object, precision=6, suppress_small=False))
    print("\nT_body_tcp = body_link <- tcp_goal")
    print(np.array2string(T_body_tcp, precision=6, suppress_small=False))
    print("\nTCP pose for IK:")
    print("xyz [m]:", np.asarray(result["tcp_position_xyz_m"]))
    print("quat xyzw:", np.asarray(result["tcp_quat_xyzw"]))

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nwrote {os.path.abspath(args.output_json)}")


if __name__ == "__main__":
    main()
