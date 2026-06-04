#!/usr/bin/env python3
"""
Solve a stable UnixAI arm joint target from only a visual object xyz.

This script is the middle layer between vision and motion:
  visual object xyz -> candidate T_base_tcp -> IK -> FK validation -> joint JSON

It does not send any robot command.
"""

import argparse
import contextlib
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from search_tcp_axis_grasp import LEFT_LIMITS, RIGHT_LIMITS, create_solver  # noqa: E402
from unix_solve_ik import (  # noqa: E402
    DEFAULT_UNIARM_ROOT,
    R_to_quat_wxyz,
    axis_error_deg,
    default_seed,
    normalize_quat_wxyz,
    quat_wxyz_to_R,
)


DEFAULT_LEFT_GRASP_SEED = [
    -0.503975,
    -0.557243,
    0.433154,
    0.295422,
    -1.269762,
    -1.731051,
    0.751505,
    -0.134955,
]

DEFAULT_GRASP_DEPTHS = [0.04, 0.06, 0.08, 0.10, 0.12]
DEFAULT_Y_OFFSETS = [0.0]
DEFAULT_Z_OFFSETS = [-0.02, 0.0, 0.02]


@dataclass
class GraspCandidate:
    T_base_tcp: np.ndarray
    approach_axis: np.ndarray
    approach_name: str
    grasp_depth: float
    y_offset: float
    z_offset: float
    roll_deg: float


@dataclass
class Validation:
    q: np.ndarray
    seed: np.ndarray
    seed_name: str
    candidate: GraspCandidate
    fk_pose_xyz_quat_wxyz: np.ndarray
    position_error_m: float
    tcp_z_axis_error_deg: float
    full_orientation_error_deg: float
    joint_limit_margin_rad: float
    seed_distance_rad: float
    joint_limit_penalty: float
    score: float
    passed: bool
    fail_reason: str


@contextlib.contextmanager
def suppress_process_output(enabled: bool):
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


def joint_names(side: str) -> list[str]:
    prefix = "la" if side == "left" else "ra"
    return [f"joint_{prefix}{i}" for i in range(8)]


def default_ee_link(side: str) -> str:
    return "link_lf" if side == "left" else "link_rf"


def joint_limits(side: str) -> np.ndarray:
    return LEFT_LIMITS.copy() if side == "left" else RIGHT_LIMITS.copy()


def normalize_axis(axis: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        raise ValueError("zero axis")
    return axis / norm


def check_rotation_matrix(R: np.ndarray, name: str = "R") -> None:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    ortho_error = float(np.linalg.norm(R.T @ R - np.eye(3)))
    det = float(np.linalg.det(R))
    if ortho_error > 1e-6 or abs(det - 1.0) > 1e-6:
        raise ValueError(f"{name} is not a valid rotation: ortho_error={ortho_error:.3e}, det={det:.6f}")


def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    check_rotation_matrix(R)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


def rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_err = np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)
    cos_theta = (float(np.trace(R_err)) - 1.0) / 2.0
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def axis_from_name(name: str) -> np.ndarray:
    table = {
        "plus_x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "minus_x": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        "plus_y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "minus_y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
        "plus_z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        "minus_z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    }
    if name not in table:
        raise ValueError(f"unsupported approach axis: {name}")
    return table[name]


def make_tcp_rotation_from_approach_axis(approach_axis_base: np.ndarray, roll_angle_rad: float) -> np.ndarray:
    """
    Build R_base_tcp from a desired TCP local Z axis in base frame.

    The columns of R_base_tcp are TCP x/y/z axes expressed in the base frame.
    The TCP z column is fixed to approach_axis_base; TCP x/y are generated from
    a reference up direction and then rolled around TCP z.
    """
    z_axis = normalize_axis(approach_axis_base)
    reference_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(reference_up @ z_axis)) > 0.95:
        reference_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    x0 = np.cross(reference_up, z_axis)
    x0 = normalize_axis(x0)
    y0 = np.cross(z_axis, x0)
    y0 = normalize_axis(y0)

    c = math.cos(roll_angle_rad)
    s = math.sin(roll_angle_rad)
    x_axis = c * x0 + s * y0
    y_axis = -s * x0 + c * y0
    R = np.column_stack((x_axis, y_axis, z_axis))
    check_rotation_matrix(R, "R_base_tcp")
    return R


def generate_grasp_candidates(p_object: np.ndarray, args: argparse.Namespace) -> list[GraspCandidate]:
    candidates: list[GraspCandidate] = []
    roll_values = np.arange(-180.0, 180.0 + 0.5 * args.roll_step_deg, args.roll_step_deg)
    for approach_name in args.approach_axis:
        approach_axis = axis_from_name(approach_name)
        for grasp_depth in args.grasp_depths:
            for y_offset in args.y_offsets:
                for z_offset in args.z_offsets:
                    p_tcp = (
                        p_object
                        - approach_axis * float(grasp_depth)
                        + np.array([0.0, float(y_offset), float(z_offset)], dtype=np.float64)
                    )
                    for roll_deg in roll_values:
                        R = make_tcp_rotation_from_approach_axis(approach_axis, math.radians(float(roll_deg)))
                        candidates.append(
                            GraspCandidate(
                                T_base_tcp=make_T(R, p_tcp),
                                approach_axis=approach_axis.copy(),
                                approach_name=approach_name,
                                grasp_depth=float(grasp_depth),
                                y_offset=float(y_offset),
                                z_offset=float(z_offset),
                                roll_deg=float(roll_deg),
                            )
                        )
    return candidates


def compute_fk(solver, q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(8)
    solver.reset(q)
    ee_pose = np.asarray(solver.get_ee_poses(), dtype=np.float64).reshape(-1)
    if ee_pose.size < 7:
        raise RuntimeError(f"unexpected FK pose shape: {ee_pose.shape}")
    ee_pose = ee_pose[:7].copy()
    ee_pose[3:7] = normalize_quat_wxyz(ee_pose[3:7].tolist())
    return ee_pose


def compute_ik(solver, T_base_tcp: np.ndarray, seed: np.ndarray, suppress_output: bool) -> Optional[np.ndarray]:
    target = pose_to_xyz_quat_wxyz(T_base_tcp)
    seed = np.asarray(seed, dtype=np.float64).reshape(8)
    with suppress_process_output(suppress_output):
        solver.reset(seed)
        q = solver.solve(target, seed)
    if q is None:
        return None
    return np.asarray(q, dtype=np.float64).reshape(8)


def pose_to_xyz_quat_wxyz(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    check_rotation_matrix(T[:3, :3], "T rotation")
    quat = normalize_quat_wxyz(R_to_quat_wxyz(T[:3, :3]))
    return np.asarray(T[:3, 3].tolist() + quat, dtype=np.float64)


def pose_xyz_quat_wxyz_to_T(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64).reshape(-1)
    R = quat_wxyz_to_R(pose[3:7].tolist())
    return make_T(R, pose[:3])


def joint_limit_margin(q: np.ndarray, limits: np.ndarray) -> tuple[float, float]:
    lower_margin = q - limits[:, 0]
    upper_margin = limits[:, 1] - q
    margins = np.minimum(lower_margin, upper_margin)
    min_margin = float(np.min(margins))
    penalty = float(np.sum(np.maximum(0.0, 0.05 - margins)) * 20.0)
    return min_margin, penalty


def validate_solution(
    solver,
    q: np.ndarray,
    target_T: np.ndarray,
    seed: np.ndarray,
    seed_name: str,
    candidate: GraspCandidate,
    limits: np.ndarray,
    pos_thresh: float,
    axis_thresh_deg: float,
) -> Validation:
    fk_pose = compute_fk(solver, q)
    T_fk = pose_xyz_quat_wxyz_to_T(fk_pose)
    R_target = target_T[:3, :3]
    R_fk = T_fk[:3, :3]

    position_error = float(np.linalg.norm(T_fk[:3, 3] - target_T[:3, 3]))
    tcp_z_axis_error = axis_error_deg(R_fk[:, 2], R_target[:, 2].tolist())
    full_orientation_error = rotation_error_deg(R_target, R_fk)
    min_margin, limit_penalty = joint_limit_margin(q, limits)
    seed_distance = float(np.linalg.norm(q - seed))
    score = position_error * 1000.0 + tcp_z_axis_error + seed_distance * 0.1 + limit_penalty

    fail_parts = []
    if position_error >= pos_thresh:
        fail_parts.append(f"pos {position_error:.4f} >= {pos_thresh:.4f}")
    if tcp_z_axis_error >= axis_thresh_deg:
        fail_parts.append(f"tcp_z {tcp_z_axis_error:.2f} >= {axis_thresh_deg:.2f}")
    if min_margin < -1e-6:
        fail_parts.append(f"joint_limit_margin {min_margin:.4f} < 0")

    return Validation(
        q=np.asarray(q, dtype=np.float64).reshape(8),
        seed=np.asarray(seed, dtype=np.float64).reshape(8),
        seed_name=seed_name,
        candidate=candidate,
        fk_pose_xyz_quat_wxyz=fk_pose,
        position_error_m=position_error,
        tcp_z_axis_error_deg=tcp_z_axis_error,
        full_orientation_error_deg=full_orientation_error,
        joint_limit_margin_rad=min_margin,
        seed_distance_rad=seed_distance,
        joint_limit_penalty=limit_penalty,
        score=score,
        passed=len(fail_parts) == 0,
        fail_reason="; ".join(fail_parts) if fail_parts else "pass",
    )


def load_seed_json(path: str) -> Optional[np.ndarray]:
    if not path:
        return None
    with open(path) as f:
        data = json.load(f)
    if "positions" not in data:
        raise KeyError(f"{path} has no positions")
    return np.asarray(data["positions"], dtype=np.float64).reshape(8)


def read_current_joints(args: argparse.Namespace) -> Optional[np.ndarray]:
    if args.no_current_seed:
        return None
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
    except Exception as exc:
        print(f"[seed] current joint read unavailable: {exc}")
        return None

    class JointReader(Node):
        def __init__(self):
            super().__init__("unix_grasp_seed_reader")
            self.msg = None
            self.sub = self.create_subscription(JointState, args.joint_states_topic, self.cb, 10)

        def cb(self, msg):
            self.msg = msg

    if not rclpy.ok():
        rclpy.init()
        shutdown = True
    else:
        shutdown = False
    node = JointReader()
    try:
        deadline = node.get_clock().now().nanoseconds * 1e-9 + args.current_seed_timeout
        while node.msg is None and node.get_clock().now().nanoseconds * 1e-9 < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.msg is None:
            print(f"[seed] no /joint_states within {args.current_seed_timeout:.1f}s")
            return None
        joint_map = dict(zip(node.msg.name, node.msg.position))
        names = joint_names(args.side)
        missing = [name for name in names if name not in joint_map]
        if missing:
            print(f"[seed] /joint_states missing {missing}")
            return None
        current = np.asarray([joint_map[name] for name in names], dtype=np.float64)
        print("[seed] read current joints from /joint_states")
        return current
    finally:
        node.destroy_node()
        if shutdown and rclpy.ok():
            rclpy.shutdown()


def add_unique_seed(seeds: list[tuple[str, np.ndarray]], name: str, seed: np.ndarray, limits: np.ndarray) -> None:
    seed = np.clip(np.asarray(seed, dtype=np.float64).reshape(8), limits[:, 0], limits[:, 1])
    if not any(np.allclose(seed, old_seed, atol=1e-6) for _, old_seed in seeds):
        seeds.append((name, seed))


def build_seeds(args: argparse.Namespace, limits: np.ndarray) -> list[tuple[str, np.ndarray]]:
    seeds: list[tuple[str, np.ndarray]] = []

    current = read_current_joints(args)
    if current is not None:
        add_unique_seed(seeds, "current", current, limits)

    if args.seed is not None:
        add_unique_seed(seeds, "cli", np.asarray(args.seed, dtype=np.float64), limits)

    json_seed = load_seed_json(args.seed_json) if args.seed_json else None
    if json_seed is not None:
        add_unique_seed(seeds, "json", json_seed, limits)

    add_unique_seed(seeds, "home", np.asarray(default_seed(args.side), dtype=np.float64), limits)
    if args.side == "left":
        add_unique_seed(seeds, "measured_grasp", np.asarray(DEFAULT_LEFT_GRASP_SEED, dtype=np.float64), limits)

    base_for_noise = seeds[0][1] if seeds else np.asarray(default_seed(args.side), dtype=np.float64)
    rng = np.random.default_rng(args.random_seed)
    for index in range(args.random_seeds):
        seed = base_for_noise + rng.normal(0.0, args.random_scale, size=8)
        add_unique_seed(seeds, f"random{index:02d}", seed, limits)

    return seeds


def print_startup_info(args: argparse.Namespace, limits: np.ndarray, seeds: list[tuple[str, np.ndarray]]) -> None:
    names = joint_names(args.side)
    print("========== Unix Grasp IK/FK Config ==========")
    print(f"side: {args.side}")
    print(f"base link name: {args.base_link}")
    print(f"end effector / tcp link name: {args.ee_link}")
    print("input xyz frame:", args.input_frame)
    print("IK joint order:", names)
    print("FK joint order:", names)
    print("IK/FK backend: UnixIK vendor solver, same joint order for IK and FK")
    print("joint limits [rad]:")
    for name, (lo, hi) in zip(names, limits):
        print(f"  {name}: [{lo:.4f}, {hi:.4f}]")
    print("seed joints:")
    for seed_name, seed in seeds:
        print(f"  {seed_name}: {np.array2string(seed, precision=6, suppress_small=False)}")
    print("============================================")


def print_validation(label: str, validation: Validation) -> None:
    c = validation.candidate
    target_pose = pose_to_xyz_quat_wxyz(c.T_base_tcp)
    print(f"{label}: score={validation.score:.3f}, passed={validation.passed}, reason={validation.fail_reason}")
    print(f"  approach={c.approach_name}, depth={c.grasp_depth:.3f}, y_offset={c.y_offset:.3f}, "
          f"z_offset={c.z_offset:.3f}, roll={c.roll_deg:.1f} deg, seed={validation.seed_name}")
    print(f"  target xyz: {np.array2string(target_pose[:3], precision=6)}")
    print(f"  target quat wxyz: {np.array2string(target_pose[3:7], precision=6)}")
    print(f"  FK xyz: {np.array2string(validation.fk_pose_xyz_quat_wxyz[:3], precision=6)}")
    print(f"  FK quat wxyz: {np.array2string(validation.fk_pose_xyz_quat_wxyz[3:7], precision=6)}")
    print(f"  position error [m]: {validation.position_error_m:.6f}")
    print(f"  TCP z-axis error [deg]: {validation.tcp_z_axis_error_deg:.3f}")
    print(f"  full orientation error [deg]: {validation.full_orientation_error_deg:.3f}")
    print(f"  joint limit margin [rad]: {validation.joint_limit_margin_rad:.6f}")
    print(f"  seed distance [rad]: {validation.seed_distance_rad:.6f}")


def axis_direction_text(axis: np.ndarray) -> str:
    axis = normalize_axis(axis)
    labels = [
        ("body +X", np.array([1.0, 0.0, 0.0])),
        ("body -X", np.array([-1.0, 0.0, 0.0])),
        ("body +Y", np.array([0.0, 1.0, 0.0])),
        ("body -Y", np.array([0.0, -1.0, 0.0])),
        ("body +Z", np.array([0.0, 0.0, 1.0])),
        ("body -Z", np.array([0.0, 0.0, -1.0])),
    ]
    best_name, best_vec = max(labels, key=lambda item: float(axis @ item[1]))
    angle = axis_error_deg(axis, best_vec.tolist())
    return f"{best_name} ({angle:.1f} deg away)"


def print_pose_axes(label: str, pose_xyz_quat_wxyz: np.ndarray) -> None:
    T = pose_xyz_quat_wxyz_to_T(pose_xyz_quat_wxyz)
    R = T[:3, :3]
    print(label)
    print(f"  xyz [m]: {np.array2string(T[:3, 3], precision=6)}")
    print(f"  quat wxyz: {np.array2string(pose_xyz_quat_wxyz[3:7], precision=6)}")
    print("  R columns are link_lf local axes expressed in body_link:")
    for axis_name, axis in zip(("x", "y", "z"), (R[:, 0], R[:, 1], R[:, 2])):
        print(f"    link_lf {axis_name}: {np.array2string(axis, precision=6)} -> {axis_direction_text(axis)}")


def run_search(args: argparse.Namespace, solver, limits: np.ndarray, seeds: list[tuple[str, np.ndarray]]) -> Validation:
    p_object = np.asarray(args.xyz, dtype=np.float64).reshape(3)
    candidates = generate_grasp_candidates(p_object, args)

    validations: list[Validation] = []
    failed_ik: list[tuple[GraspCandidate, str]] = []
    ik_success_count = 0

    for candidate in candidates:
        for seed_name, seed in seeds:
            try:
                q = compute_ik(solver, candidate.T_base_tcp, seed, suppress_output=not args.show_solver_output)
                if q is None:
                    failed_ik.append((candidate, "IK returned None"))
                    continue
                ik_success_count += 1
                validation = validate_solution(
                    solver,
                    q,
                    candidate.T_base_tcp,
                    seed,
                    seed_name,
                    candidate,
                    limits,
                    args.pos_thresh,
                    args.axis_thresh_deg,
                )
                validations.append(validation)
            except Exception as exc:
                failed_ik.append((candidate, str(exc)))

    passed = [v for v in validations if v.passed]
    validations.sort(key=lambda v: v.score)
    passed.sort(key=lambda v: v.score)

    print("========== Grasp Search Summary ==========")
    print(f"object xyz [{args.input_frame}] [m]: {p_object.tolist()}")
    print(f"candidate poses generated: {len(candidates)}")
    print(f"IK attempts: {len(candidates) * len(seeds)}")
    print(f"IK success count: {ik_success_count}")
    print(f"FK validation pass count: {len(passed)}")

    if passed:
        best = passed[0]
        print_validation("Best solution", best)
        print("\nTop passed solutions:")
        for index, validation in enumerate(passed[: args.print_top_k], start=1):
            c = validation.candidate
            print(
                f"  {index}: score={validation.score:.3f}, pos={validation.position_error_m:.5f} m, "
                f"z_axis={validation.tcp_z_axis_error_deg:.2f} deg, orient={validation.full_orientation_error_deg:.2f} deg, "
                f"approach={c.approach_name}, depth={c.grasp_depth:.3f}, "
                f"y={c.y_offset:.3f}, z={c.z_offset:.3f}, roll={c.roll_deg:.1f}, seed={validation.seed_name}"
            )
        return best

    print("No candidate passed validation.")
    print("\nClosest FK-validated candidates:")
    for index, validation in enumerate(validations[: args.print_top_k], start=1):
        c = validation.candidate
        print(
            f"  {index}: IK success, score={validation.score:.3f}, pos={validation.position_error_m:.5f} m, "
            f"z_axis={validation.tcp_z_axis_error_deg:.2f} deg, orient={validation.full_orientation_error_deg:.2f} deg, "
            f"approach={c.approach_name}, depth={c.grasp_depth:.3f}, y={c.y_offset:.3f}, "
            f"z={c.z_offset:.3f}, roll={c.roll_deg:.1f}, seed={validation.seed_name}, "
            f"reason={validation.fail_reason}"
        )
    if failed_ik:
        print("\nExample IK failures:")
        for index, (candidate, reason) in enumerate(failed_ik[: args.print_top_k], start=1):
            print(
                f"  {index}: IK failed, approach={candidate.approach_name}, depth={candidate.grasp_depth:.3f}, "
                f"y={candidate.y_offset:.3f}, z={candidate.z_offset:.3f}, roll={candidate.roll_deg:.1f}, reason={reason}"
            )
    raise RuntimeError("No acceptable grasp solution found")


def write_joint_json(path: str, args: argparse.Namespace, q: np.ndarray, target_T: np.ndarray, validation: Validation) -> None:
    result = {
        "side": args.side,
        "base_link": args.base_link,
        "ee_link": args.ee_link,
        "joint_names": joint_names(args.side),
        "positions": np.asarray(q, dtype=np.float64).reshape(8).tolist(),
        "target_tcp_pose_xyz_quat_wxyz": pose_to_xyz_quat_wxyz(target_T).tolist(),
        "target_T_base_tcp": target_T.tolist(),
        "fk_tcp_pose_xyz_quat_wxyz": validation.fk_pose_xyz_quat_wxyz.tolist(),
        "position_error_m": validation.position_error_m,
        "tcp_z_axis_error_deg": validation.tcp_z_axis_error_deg,
        "full_orientation_error_deg": validation.full_orientation_error_deg,
        "joint_limit_margin_rad": validation.joint_limit_margin_rad,
        "seed_distance_rad": validation.seed_distance_rad,
        "score": validation.score,
        "seed_name": validation.seed_name,
        "seed": validation.seed.tolist(),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def write_result(path: str, args: argparse.Namespace, validation: Validation) -> None:
    c = validation.candidate
    result = {
        "side": args.side,
        "base_link": args.base_link,
        "ee_link": args.ee_link,
        "input_frame": args.input_frame,
        "joint_names": joint_names(args.side),
        "positions": validation.q.tolist(),
        "target_tcp_pose_xyz_quat_wxyz": pose_to_xyz_quat_wxyz(c.T_base_tcp).tolist(),
        "target_T_base_tcp": c.T_base_tcp.tolist(),
        "fk_tcp_pose_xyz_quat_wxyz": validation.fk_pose_xyz_quat_wxyz.tolist(),
        "position_error_m": validation.position_error_m,
        "tcp_z_axis_error_deg": validation.tcp_z_axis_error_deg,
        "full_orientation_error_deg": validation.full_orientation_error_deg,
        "joint_limit_margin_rad": validation.joint_limit_margin_rad,
        "seed_distance_rad": validation.seed_distance_rad,
        "score": validation.score,
        "approach_axis": validation.candidate.approach_name,
        "approach_axis_vector_base": validation.candidate.approach_axis.tolist(),
        "grasp_depth_m": validation.candidate.grasp_depth,
        "y_offset_m": validation.candidate.y_offset,
        "z_offset_m": validation.candidate.z_offset,
        "roll_angle_deg": validation.candidate.roll_deg,
        "seed_name": validation.seed_name,
        "seed": validation.seed.tolist(),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def current_joint_from_seeds_or_read(args: argparse.Namespace, seeds: list[tuple[str, np.ndarray]]) -> np.ndarray:
    current = find_seed(seeds, "current")
    if current is None:
        current = read_current_joints(args)
    if current is None:
        raise RuntimeError("Current joints were not read")
    return current


def run_print_current_axes(args: argparse.Namespace, solver, seeds: list[tuple[str, np.ndarray]]) -> None:
    current = current_joint_from_seeds_or_read(args, seeds)
    fk_pose = compute_fk(solver, current)
    print("========== Current link_lf Axes ==========")
    print("current q:")
    for name, value in zip(joint_names(args.side), current):
        print(f"  {name}: {value:.6f}")
    print_pose_axes("FK body_link <- link_lf", fk_pose)


def run_make_axis_probes(
    args: argparse.Namespace,
    solver,
    limits: np.ndarray,
    seeds: list[tuple[str, np.ndarray]],
) -> None:
    current = current_joint_from_seeds_or_read(args, seeds)
    current_pose = compute_fk(solver, current)
    current_T = pose_xyz_quat_wxyz_to_T(current_pose)
    R = current_T[:3, :3]

    os.makedirs(args.axis_probe_dir, exist_ok=True)
    print("========== link_lf Local Axis Probe Targets ==========")
    print_pose_axes("current FK body_link <- link_lf", current_pose)
    print(f"probe distance [m]: {args.axis_probe_distance:.4f}")
    print(f"output dir: {os.path.abspath(args.axis_probe_dir)}")

    axes = [
        ("plus_x", R[:, 0]),
        ("minus_x", -R[:, 0]),
        ("plus_y", R[:, 1]),
        ("minus_y", -R[:, 1]),
        ("plus_z", R[:, 2]),
        ("minus_z", -R[:, 2]),
    ]
    dummy_candidate = GraspCandidate(current_T, current_T[:3, 2].copy(), "axis_probe", 0.0, 0.0, 0.0, 0.0)
    for name, direction in axes:
        target_T = current_T.copy()
        target_T[:3, 3] = current_T[:3, 3] + normalize_axis(direction) * args.axis_probe_distance
        q = compute_ik(solver, target_T, current, suppress_output=not args.show_solver_output)
        if q is None:
            print(f"  {name}: IK failed")
            continue
        validation = validate_solution(
            solver,
            q,
            target_T,
            current,
            "current",
            dummy_candidate,
            limits,
            args.pos_thresh,
            args.axis_thresh_deg,
        )
        path = os.path.join(args.axis_probe_dir, f"probe_link_lf_{name}.json")
        write_joint_json(path, args, q, target_T, validation)
        print(
            f"  {name}: wrote {path}, "
            f"body direction={np.array2string(normalize_axis(direction), precision=4)}, "
            f"pos_err={validation.position_error_m:.5f} m, "
            f"axis_err={validation.tcp_z_axis_error_deg:.2f} deg"
        )


def run_fk_ik_fk_test(args: argparse.Namespace, solver, limits: np.ndarray, seeds: list[tuple[str, np.ndarray]]) -> None:
    if args.q_known is not None:
        q_known = np.asarray(args.q_known, dtype=np.float64).reshape(8)
        seed_name = "q_known"
    elif seeds:
        seed_name, q_known = seeds[0]
    else:
        seed_name = "home"
        q_known = np.asarray(default_seed(args.side), dtype=np.float64)

    fk_pose = compute_fk(solver, q_known)
    target_T = pose_xyz_quat_wxyz_to_T(fk_pose)
    candidate = GraspCandidate(target_T, target_T[:3, 2].copy(), "fk_pose", 0.0, 0.0, 0.0, 0.0)
    q_ik = compute_ik(solver, target_T, q_known, suppress_output=not args.show_solver_output)
    if q_ik is None:
        raise RuntimeError("FK-IK-FK test failed: IK returned None")
    validation = validate_solution(
        solver,
        q_ik,
        target_T,
        q_known,
        seed_name,
        candidate,
        limits,
        args.pos_thresh,
        args.axis_thresh_deg,
    )

    print("========== FK-IK-FK Test ==========")
    print("q_known:")
    for name, value in zip(joint_names(args.side), q_known):
        print(f"  {name}: {value:.6f}")
    print_validation("FK-IK-FK result", validation)
    print("IK q:")
    for name, value in zip(joint_names(args.side), validation.q):
        print(f"  {name}: {value:.6f}")
    if not validation.passed:
        raise RuntimeError("FK-IK-FK test did not pass validation")


def find_seed(seeds: list[tuple[str, np.ndarray]], seed_name: str) -> Optional[np.ndarray]:
    for name, seed in seeds:
        if name == seed_name:
            return seed.copy()
    return None


def run_current_pose_test(
    args: argparse.Namespace,
    solver,
    limits: np.ndarray,
    seeds: list[tuple[str, np.ndarray]],
) -> None:
    current = find_seed(seeds, "current")
    if current is None:
        current = read_current_joints(args)
    if current is None:
        raise RuntimeError("Cannot run --test-current-pose because current joints were not read")

    fk_pose = compute_fk(solver, current)
    target_T = pose_xyz_quat_wxyz_to_T(fk_pose)
    candidate = GraspCandidate(target_T, target_T[:3, 2].copy(), "current_pose", 0.0, 0.0, 0.0, 0.0)
    q_ik = compute_ik(solver, target_T, current, suppress_output=not args.show_solver_output)
    if q_ik is None:
        raise RuntimeError("Current-pose test failed: IK returned None")
    validation = validate_solution(
        solver,
        q_ik,
        target_T,
        current,
        "current",
        candidate,
        limits,
        args.pos_thresh,
        args.axis_thresh_deg,
    )

    print("========== Current Pose IK/FK Test ==========")
    print("current q:")
    for name, value in zip(joint_names(args.side), current):
        print(f"  {name}: {value:.6f}")
    print_validation("Current-pose result", validation)
    print("IK q:")
    for name, value in zip(joint_names(args.side), validation.q):
        print(f"  {name}: {value:.6f}")
    if not validation.passed:
        raise RuntimeError("Current-pose test did not pass validation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search stable IK joint solutions from visual object xyz only."
    )
    parser.add_argument("--uniarm-root", default=DEFAULT_UNIARM_ROOT)
    parser.add_argument("--side", default="left", choices=["left", "right"])
    parser.add_argument("--base-link", default="body_link")
    parser.add_argument("--ee-link", default=None)
    parser.add_argument("--input-frame", default="body_link")
    parser.add_argument("--xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--approach-axis",
        nargs="+",
        default=["plus_x", "minus_x"],
        choices=["plus_x", "minus_x", "plus_y", "minus_y", "plus_z", "minus_z"],
    )
    parser.add_argument("--grasp-depths", type=float, nargs="+", default=DEFAULT_GRASP_DEPTHS)
    parser.add_argument("--y-offsets", type=float, nargs="+", default=DEFAULT_Y_OFFSETS)
    parser.add_argument("--z-offsets", type=float, nargs="+", default=DEFAULT_Z_OFFSETS)
    parser.add_argument("--roll-step-deg", type=float, default=10.0)
    parser.add_argument("--pos-thresh", type=float, default=0.01)
    parser.add_argument("--axis-thresh-deg", type=float, default=5.0)
    parser.add_argument("--seed", type=float, nargs=8, default=None)
    parser.add_argument("--seed-json", default="")
    parser.add_argument("--q-known", type=float, nargs=8, default=None)
    parser.add_argument("--random-seeds", type=int, default=20)
    parser.add_argument("--random-scale", type=float, default=0.35)
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--joint-states-topic", default="/joint_states")
    parser.add_argument("--current-seed-timeout", type=float, default=1.0)
    parser.add_argument("--no-current-seed", action="store_true")
    parser.add_argument("--output-json", default="/tmp/unix_grasp_from_xyz_joints.json")
    parser.add_argument("--print-top-k", type=int, default=10)
    parser.add_argument("--show-solver-output", action="store_true")
    parser.add_argument("--test-fk-ik-fk", action="store_true")
    parser.add_argument("--test-current-pose", action="store_true")
    parser.add_argument("--print-current-axes", action="store_true")
    parser.add_argument("--make-axis-probes", action="store_true")
    parser.add_argument("--axis-probe-distance", type=float, default=0.03)
    parser.add_argument("--axis-probe-dir", default="/tmp/link_lf_axis_probes")
    args = parser.parse_args()

    if args.ee_link is None:
        args.ee_link = default_ee_link(args.side)
    if args.roll_step_deg <= 0.0 or args.roll_step_deg > 180.0:
        parser.error("--roll-step-deg must be in (0, 180]")
    mode_selected = (
        args.test_fk_ik_fk
        or args.test_current_pose
        or args.print_current_axes
        or args.make_axis_probes
    )
    if not mode_selected and args.xyz is None:
        parser.error("provide --xyz unless using --test-fk-ik-fk or --test-current-pose")
    return args


def main() -> None:
    args = parse_args()
    limits = joint_limits(args.side)
    seeds = build_seeds(args, limits)
    print_startup_info(args, limits, seeds)

    solver = create_solver(args.uniarm_root, args.side)

    if args.test_fk_ik_fk:
        run_fk_ik_fk_test(args, solver, limits, seeds)
        return

    if args.test_current_pose:
        run_current_pose_test(args, solver, limits, seeds)
        return

    if args.print_current_axes:
        run_print_current_axes(args, solver, seeds)
        return

    if args.make_axis_probes:
        run_make_axis_probes(args, solver, limits, seeds)
        return

    best = run_search(args, solver, limits, seeds)
    write_result(args.output_json, args, best)

    print("\nJoint solution [rad]:")
    for name, value in zip(joint_names(args.side), best.q):
        print(f"  {name}: {value:.6f}")
    print(f"\nwrote {os.path.abspath(args.output_json)}")


if __name__ == "__main__":
    main()
