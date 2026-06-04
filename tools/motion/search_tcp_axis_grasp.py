#!/usr/bin/env python3
"""
Search a UnixAI IK target whose FK TCP local Z axis matches a body-frame axis.

The normal pick pipeline should use vision for xyz, but choose orientation from
the grasp policy. This script parameterizes all rotations whose TCP Z axis is a
requested body-frame direction, solves IK for each candidate, and rejects any
result whose FK does not really satisfy the axis constraint.
"""

import argparse
import contextlib
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Iterator, List, Optional

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from unix_solve_ik import (  # noqa: E402
    DEFAULT_UNIARM_ROOT,
    axis_error_deg,
    default_seed,
    import_unix_ik,
    normalize_quat_wxyz,
    quat_wxyz_to_R,
    R_to_quat_wxyz,
)


LEFT_LIMITS = np.array(
    [
        [-1.046, 1.0416],
        [-3.14, 0.785],
        [0.0, 1.57],
        [-2.79, 2.79],
        [-2.23, 0.0],
        [-2.79, 2.79],
        [-0.87, 0.87],
        [-1.57, 1.57],
    ],
    dtype=np.float64,
)
RIGHT_LIMITS = np.array(
    [
        [-1.0416, 1.046],
        [-3.14, 0.785],
        [-1.57, 0.0],
        [-2.79, 2.79],
        [-2.23, 0.0],
        [-2.79, 2.79],
        [-0.87, 0.87],
        [-1.57, 1.57],
    ],
    dtype=np.float64,
)


@dataclass
class Candidate:
    positions: np.ndarray
    target: np.ndarray
    ee_pose: np.ndarray
    fk_position_error_m: float
    fk_tcp_z_axis_body: np.ndarray
    tcp_z_axis_error_deg: float
    phi_deg: float
    seed_name: str
    seed: np.ndarray
    joint_delta_norm: float


@contextlib.contextmanager
def suppress_process_output(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return

    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)


def normalize_axis(axis: List[float]) -> np.ndarray:
    arr = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("zero target axis")
    return arr / norm


def rotation_with_z_axis(z_axis: np.ndarray, phi_rad: float) -> np.ndarray:
    z_axis = normalize_axis(z_axis.tolist())
    helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(helper @ z_axis)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    x0 = np.cross(helper, z_axis)
    x0 /= np.linalg.norm(x0)
    y0 = np.cross(z_axis, x0)
    y0 /= np.linalg.norm(y0)

    c = math.cos(phi_rad)
    s = math.sin(phi_rad)
    x_axis = c * x0 + s * y0
    y_axis = -s * x0 + c * y0
    return np.column_stack((x_axis, y_axis, z_axis))


def load_xyz_from_pose_json(path: str) -> List[float]:
    with open(path) as f:
        data = json.load(f)
    if "tcp_position_xyz_m" in data:
        return [float(v) for v in data["tcp_position_xyz_m"]]
    if "T_body_tcp" in data:
        T = np.asarray(data["T_body_tcp"], dtype=np.float64).reshape(4, 4)
        return T[:3, 3].tolist()
    if "T_body_object" in data:
        T = np.asarray(data["T_body_object"], dtype=np.float64).reshape(4, 4)
        return T[:3, 3].tolist()
    raise KeyError(f"{path} has no tcp_position_xyz_m, T_body_tcp, or T_body_object")


def load_seed_from_json(path: str) -> Optional[List[float]]:
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path) as f:
        data = json.load(f)
    positions = data.get("positions")
    if positions is None:
        raise KeyError(f"{path} has no positions")
    if len(positions) != 8:
        raise ValueError(f"{path} positions must have length 8")
    return [float(v) for v in positions]


def joint_limits(side: str) -> np.ndarray:
    return LEFT_LIMITS if side == "left" else RIGHT_LIMITS


def make_seeds(args: argparse.Namespace) -> list[tuple[str, np.ndarray]]:
    limits = joint_limits(args.side)
    seeds: list[tuple[str, np.ndarray]] = []

    base = np.asarray(args.seed if args.seed is not None else default_seed(args.side), dtype=np.float64)
    seeds.append(("base", np.clip(base, limits[:, 0], limits[:, 1])))

    json_seed = load_seed_from_json(args.seed_json)
    if json_seed is not None:
        seeds.append(("json", np.clip(np.asarray(json_seed, dtype=np.float64), limits[:, 0], limits[:, 1])))

    # Useful measured left-arm posture from the current test session.
    if args.side == "left":
        measured = np.asarray(
            [0.025630, -0.201579, 0.021561, -0.145502, -1.670416, 0.887654, 0.088716, 0.374026],
            dtype=np.float64,
        )
        seeds.append(("measured", np.clip(measured, limits[:, 0], limits[:, 1])))

    rng = np.random.default_rng(args.random_seed)
    for index in range(args.random_seeds):
        noise = rng.normal(0.0, args.random_scale, size=8)
        seeds.append((f"random{index:02d}", np.clip(base + noise, limits[:, 0], limits[:, 1])))

    unique: list[tuple[str, np.ndarray]] = []
    for name, seed in seeds:
        if not any(np.allclose(seed, other_seed, atol=1e-6) for _, other_seed in unique):
            unique.append((name, seed))
    return unique


def create_solver(uniarm_root: str, side: str):
    UnixIK = import_unix_ik(uniarm_root)
    config_dir = os.path.join(uniarm_root, "configs", "humanoid_config")
    info_dir = os.path.join(config_dir, "info_files")
    lib_path = os.path.join(config_dir, "libs", "mh2_ik_lib_PC.so")
    info_file = "mh2_l_teleop_info.yaml" if side == "left" else "mh2_r_teleop_info.yaml"

    old_cwd = os.getcwd()
    os.chdir(info_dir)
    try:
        return UnixIK(info_file, lib_path, 0.5, False, False)
    finally:
        os.chdir(old_cwd)


def solve_candidate(
    solver,
    xyz: np.ndarray,
    R_target: np.ndarray,
    target_axis: np.ndarray,
    seed_name: str,
    seed: np.ndarray,
    phi_deg: float,
    suppress_output: bool,
) -> Optional[Candidate]:
    quat_wxyz = R_to_quat_wxyz(R_target)
    target = np.asarray(xyz.tolist() + normalize_quat_wxyz(quat_wxyz), dtype=np.float64)

    try:
        with suppress_process_output(suppress_output):
            solver.reset(seed)
            positions = solver.solve(target, seed)
        if positions is None:
            return None
        positions = np.asarray(positions, dtype=np.float64).reshape(8)
        ee_pose = np.asarray(solver.get_ee_poses(), dtype=np.float64).reshape(-1)
        if ee_pose.size < 7:
            return None
        R_fk = quat_wxyz_to_R(ee_pose[3:7].tolist())
        fk_tcp_z_axis_body = R_fk[:, 2]
        fk_position_error_m = float(np.linalg.norm(ee_pose[:3] - xyz))
        tcp_z_axis_error_deg = axis_error_deg(fk_tcp_z_axis_body, target_axis.tolist())
        joint_delta_norm = float(np.linalg.norm(positions - seed))
        return Candidate(
            positions=positions,
            target=target,
            ee_pose=ee_pose,
            fk_position_error_m=fk_position_error_m,
            fk_tcp_z_axis_body=fk_tcp_z_axis_body,
            tcp_z_axis_error_deg=tcp_z_axis_error_deg,
            phi_deg=float(phi_deg),
            seed_name=seed_name,
            seed=seed,
            joint_delta_norm=joint_delta_norm,
        )
    except Exception:
        return None


def sort_key(candidate: Candidate, args: argparse.Namespace) -> tuple[float, float, float, float]:
    position_over = max(0.0, candidate.fk_position_error_m - args.max_fk_position_error)
    axis_over = max(0.0, candidate.tcp_z_axis_error_deg - args.max_tcp_z_axis_error_deg)
    return (
        position_over,
        axis_over,
        candidate.fk_position_error_m,
        candidate.tcp_z_axis_error_deg,
    )


def write_result(path: str, args: argparse.Namespace, candidate: Candidate, target_axis: np.ndarray) -> None:
    joint_names = [f"joint_{args.side[0]}a{i}" for i in range(8)]
    result = {
        "side": args.side,
        "joint_names": joint_names,
        "positions": candidate.positions.tolist(),
        "target_xyz_quat_wxyz": candidate.target.tolist(),
        "fk_ee_pose_xyz_quat_wxyz": candidate.ee_pose.tolist(),
        "fk_position_error_m": candidate.fk_position_error_m,
        "target_tcp_z_axis_body": target_axis.tolist(),
        "fk_tcp_z_axis_body": candidate.fk_tcp_z_axis_body.tolist(),
        "tcp_z_axis_error_deg": candidate.tcp_z_axis_error_deg,
        "axis_search_phi_deg": candidate.phi_deg,
        "axis_search_seed_name": candidate.seed_name,
        "seed": candidate.seed.tolist(),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def print_candidate(prefix: str, candidate: Candidate) -> None:
    print(
        f"{prefix}: pos_err={candidate.fk_position_error_m:.5f} m, "
        f"tcp_z_err={candidate.tcp_z_axis_error_deg:.2f} deg, "
        f"phi={candidate.phi_deg:.1f} deg, seed={candidate.seed_name}, "
        f"fk_z={np.array2string(candidate.fk_tcp_z_axis_body, precision=4)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search IK over rotations whose target TCP Z axis is fixed in body_link."
    )
    parser.add_argument("--uniarm-root", default=DEFAULT_UNIARM_ROOT)
    parser.add_argument("--side", default="left", choices=["left", "right"])
    parser.add_argument("--pose-json", default="", help="Read xyz from a pose JSON.")
    parser.add_argument("--xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--target-tcp-z-body",
        type=float,
        nargs=3,
        default=[1.0, 0.0, 0.0],
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--seed", type=float, nargs=8, default=None)
    parser.add_argument("--seed-json", default="", help="Optional previous joint JSON to use as a seed.")
    parser.add_argument("--output-json", default="/tmp/unix_left_arm_joints_axis.json")
    parser.add_argument("--max-fk-position-error", type=float, default=0.03)
    parser.add_argument("--max-tcp-z-axis-error-deg", type=float, default=10.0)
    parser.add_argument("--phi-step-deg", type=float, default=10.0)
    parser.add_argument("--random-seeds", type=int, default=24)
    parser.add_argument("--random-scale", type=float, default=0.45)
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--show-solver-output", action="store_true")
    args = parser.parse_args()
    if args.xyz is None and not args.pose_json:
        parser.error("provide --xyz or --pose-json")
    if args.phi_step_deg <= 0.0 or args.phi_step_deg > 180.0:
        parser.error("--phi-step-deg must be in (0, 180]")
    return args


def main() -> None:
    args = parse_args()
    xyz = np.asarray(args.xyz if args.xyz is not None else load_xyz_from_pose_json(args.pose_json), dtype=np.float64)
    target_axis = normalize_axis(args.target_tcp_z_body)
    seeds = make_seeds(args)
    solver = create_solver(args.uniarm_root, args.side)

    candidates: list[Candidate] = []
    phi_values = np.arange(0.0, 360.0, args.phi_step_deg, dtype=np.float64)
    for seed_name, seed in seeds:
        for phi_deg in phi_values:
            R_target = rotation_with_z_axis(target_axis, math.radians(float(phi_deg)))
            candidate = solve_candidate(
                solver,
                xyz,
                R_target,
                target_axis,
                seed_name,
                seed,
                float(phi_deg),
                suppress_output=not args.show_solver_output,
            )
            if candidate is not None:
                candidates.append(candidate)

    if not candidates:
        raise RuntimeError("No IK candidates returned a solution")

    candidates.sort(key=lambda c: sort_key(c, args))
    best = candidates[0]

    print("Axis-constrained IK search")
    print(f"  xyz body_link [m]: {xyz.tolist()}")
    print(f"  target TCP Z axis body: {target_axis.tolist()}")
    print(f"  candidates solved: {len(candidates)}")
    print_candidate("  best", best)
    print("  top candidates:")
    for index, candidate in enumerate(candidates[: max(1, args.top)], start=1):
        print_candidate(f"    {index}", candidate)

    passed = (
        best.fk_position_error_m <= args.max_fk_position_error
        and best.tcp_z_axis_error_deg <= args.max_tcp_z_axis_error_deg
    )
    if not passed:
        raise RuntimeError(
            "No acceptable candidate found: "
            f"best position error {best.fk_position_error_m:.4f} m "
            f"(limit {args.max_fk_position_error:.4f}), "
            f"best TCP Z-axis error {best.tcp_z_axis_error_deg:.2f} deg "
            f"(limit {args.max_tcp_z_axis_error_deg:.2f}). "
            "Do not send this target to the robot."
        )

    write_result(args.output_json, args, best, target_axis)
    print(f"\nwrote {os.path.abspath(args.output_json)}")


if __name__ == "__main__":
    main()
