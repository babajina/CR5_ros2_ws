#!/usr/bin/env python3
"""
Solve UnixAI arm IK locally from a body_link TCP pose.

Run with Python 3.10 because the vendor unix_ik extension is CPython 3.10:
  PYTHONPATH=/home/zrx/UniX/UniArm8_R/python_pkgs/unix_ik \\
  /usr/bin/python3.10 tools/motion/unix_solve_ik.py --pose-json /tmp/cup_pose_body.json
"""

import argparse
import json
import os
import sys
from typing import List, Optional

import numpy as np


DEFAULT_UNIARM_ROOT = "/home/zrx/UniX/UniArm8_R"
DEFAULT_LEFT_SEED = [0.209, 0.042, 0.074, -0.292, -1.639, 0.040, 0.023, 0.053]
DEFAULT_RIGHT_SEED = [-0.209, 0.042, -0.074, 0.292, -1.639, -0.040, -0.023, 0.053]


def quat_xyzw_to_wxyz(q: List[float]) -> List[float]:
    x, y, z, w = q
    return [w, x, y, z]


def normalize_quat_wxyz(q: List[float]) -> List[float]:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("zero quaternion")
    return (arr / norm).tolist()


def load_pose_from_json(path: str) -> tuple[List[float], List[float]]:
    with open(path) as f:
        data = json.load(f)

    if "tcp_position_xyz_m" in data and "tcp_quat_xyzw" in data:
        return list(data["tcp_position_xyz_m"]), quat_xyzw_to_wxyz(list(data["tcp_quat_xyzw"]))

    if "T_body_tcp" in data:
        T = np.asarray(data["T_body_tcp"], dtype=np.float64).reshape(4, 4)
        return T[:3, 3].tolist(), R_to_quat_wxyz(T[:3, :3])

    raise KeyError(f"{path} must contain tcp_position_xyz_m/tcp_quat_xyzw or T_body_tcp")


def R_to_quat_wxyz(R: np.ndarray) -> List[float]:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return normalize_quat_wxyz([w, x, y, z])


def quat_wxyz_to_R(q: List[float]) -> np.ndarray:
    w, x, y, z = normalize_quat_wxyz(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def axis_error_deg(actual_axis: np.ndarray, target_axis: List[float]) -> float:
    actual = np.asarray(actual_axis, dtype=np.float64).reshape(3)
    target = np.asarray(target_axis, dtype=np.float64).reshape(3)
    actual_norm = float(np.linalg.norm(actual))
    target_norm = float(np.linalg.norm(target))
    if actual_norm < 1e-12 or target_norm < 1e-12:
        raise ValueError("zero axis")
    dot = float((actual / actual_norm) @ (target / target_norm))
    dot = float(np.clip(dot, -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def import_unix_ik(uniarm_root: str):
    pkg_path = os.path.join(uniarm_root, "python_pkgs", "unix_ik")
    if pkg_path not in sys.path:
        sys.path.insert(0, pkg_path)
    os.environ.setdefault("UNIX_MANIPULATION_PROJECT_PATH", uniarm_root)
    from unix_ik.solver import UnixIK

    return UnixIK


def solve_ik(
    uniarm_root: str,
    side: str,
    xyz: List[float],
    quat_wxyz: List[float],
    seed: Optional[List[float]],
    max_fk_position_error: float,
    target_tcp_z_body: Optional[List[float]],
    max_tcp_z_axis_error_deg: float,
):
    UnixIK = import_unix_ik(uniarm_root)
    config_dir = os.path.join(uniarm_root, "configs", "humanoid_config")
    info_dir = os.path.join(config_dir, "info_files")
    lib_path = os.path.join(config_dir, "libs", "mh2_ik_lib_PC.so")
    info_file = "mh2_l_teleop_info.yaml" if side == "left" else "mh2_r_teleop_info.yaml"

    old_cwd = os.getcwd()
    os.chdir(info_dir)
    try:
        solver = UnixIK(info_file, lib_path, 0.5, False, False)
    finally:
        os.chdir(old_cwd)

    seed_arr = np.asarray(seed if seed is not None else default_seed(side), dtype=np.float64).reshape(8)
    target = np.asarray(list(xyz) + normalize_quat_wxyz(quat_wxyz), dtype=np.float64)
    solver.reset(seed_arr)
    solution = solver.solve(target, seed_arr)
    if solution is None:
        raise RuntimeError("IK solve failed")
    solution = np.asarray(solution, dtype=np.float64).reshape(8)

    ee_pose = np.asarray(solver.get_ee_poses(), dtype=np.float64).reshape(-1)
    if ee_pose.size < 7:
        raise RuntimeError(f"unexpected FK pose shape: {ee_pose.shape}")
    fk_position_error = float(np.linalg.norm(ee_pose[:3] - target[:3]))
    if fk_position_error > max_fk_position_error:
        raise RuntimeError(
            "IK result failed FK check: "
            f"target_xyz={target[:3].tolist()}, "
            f"fk_xyz={ee_pose[:3].tolist()}, "
            f"error={fk_position_error:.4f} m > {max_fk_position_error:.4f} m"
        )

    tcp_z_axis_body = None
    tcp_z_axis_error_deg = None
    if ee_pose.size >= 7:
        R_fk = quat_wxyz_to_R(ee_pose[3:7].tolist())
        tcp_z_axis_body = R_fk[:, 2]
        if target_tcp_z_body is not None:
            tcp_z_axis_error_deg = axis_error_deg(tcp_z_axis_body, target_tcp_z_body)
            if tcp_z_axis_error_deg > max_tcp_z_axis_error_deg:
                raise RuntimeError(
                    "IK result failed TCP Z-axis check: "
                    f"target_axis_body={target_tcp_z_body}, "
                    f"fk_tcp_z_axis_body={tcp_z_axis_body.tolist()}, "
                    f"angle_error={tcp_z_axis_error_deg:.3f} deg > "
                    f"{max_tcp_z_axis_error_deg:.3f} deg"
                )

    return solution, target, ee_pose, fk_position_error, tcp_z_axis_body, tcp_z_axis_error_deg


def default_seed(side: str) -> List[float]:
    return DEFAULT_LEFT_SEED if side == "left" else DEFAULT_RIGHT_SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solve UnixAI IK locally and output joint target JSON.")
    parser.add_argument("--uniarm-root", default=DEFAULT_UNIARM_ROOT)
    parser.add_argument("--side", default="left", choices=["left", "right"])
    parser.add_argument("--pose-json", default="/tmp/cup_pose_body.json")
    parser.add_argument("--xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--quat-wxyz", type=float, nargs=4, default=None, metavar=("W", "X", "Y", "Z"))
    parser.add_argument("--seed", type=float, nargs=8, default=None)
    parser.add_argument("--output-json", default="/tmp/unix_left_arm_joints.json")
    parser.add_argument("--max-fk-position-error", type=float, default=0.08)
    parser.add_argument(
        "--target-tcp-z-body",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Optional body-frame direction that FK TCP local Z axis must match.",
    )
    parser.add_argument("--max-tcp-z-axis-error-deg", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.xyz is not None and args.quat_wxyz is not None:
        xyz = list(args.xyz)
        quat_wxyz = list(args.quat_wxyz)
    else:
        xyz, quat_wxyz = load_pose_from_json(args.pose_json)

    (
        joints,
        target,
        ee_pose,
        fk_position_error,
        tcp_z_axis_body,
        tcp_z_axis_error_deg,
    ) = solve_ik(
        args.uniarm_root,
        args.side,
        xyz,
        quat_wxyz,
        args.seed,
        args.max_fk_position_error,
        args.target_tcp_z_body,
        args.max_tcp_z_axis_error_deg,
    )
    joint_names = [f"joint_{args.side[0]}a{i}" for i in range(8)]
    result = {
        "side": args.side,
        "joint_names": joint_names,
        "positions": joints.tolist(),
        "target_xyz_quat_wxyz": target.tolist(),
        "fk_ee_pose_xyz_quat_wxyz": ee_pose.tolist(),
        "fk_position_error_m": fk_position_error,
        "fk_tcp_z_axis_body": tcp_z_axis_body.tolist() if tcp_z_axis_body is not None else None,
        "tcp_z_axis_error_deg": tcp_z_axis_error_deg,
        "seed": list(args.seed) if args.seed is not None else default_seed(args.side),
    }

    print("IK target xyz + quat_wxyz:")
    print(np.array2string(target, precision=6, suppress_small=False))
    print("\nJoint solution [rad]:")
    for name, value in zip(joint_names, joints):
        print(f"  {name}: {value:.6f}")
    print("\nFK check:")
    print(f"  ee xyz [m]: {ee_pose[:3].tolist()}")
    print(f"  position error [m]: {fk_position_error:.6f}")
    if tcp_z_axis_body is not None:
        print(f"  tcp z axis in body: {tcp_z_axis_body.tolist()}")
    if tcp_z_axis_error_deg is not None:
        print(f"  tcp z axis error [deg]: {tcp_z_axis_error_deg:.6f}")

    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {os.path.abspath(args.output_json)}")


if __name__ == "__main__":
    main()
