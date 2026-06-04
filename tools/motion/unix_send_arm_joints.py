#!/usr/bin/env python3
"""
Send a UnixAI arm joint target.

The JSON input is produced by tools/motion/unix_solve_ik.py.
"""

import argparse
import json
import math
import os
import sys
import time
from typing import List

import rclpy
from rclpy.action import get_action_names_and_types
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint


class UnixArmJointSender(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("unix_arm_joint_sender")
        self.args = args
        self.joint_names, self.positions = self.load_target(args)
        self.joint_state = None
        self.joint_sub = self.create_subscription(
            JointState,
            args.joint_states_topic,
            self.joint_state_callback,
            10,
        )
        self.client = ActionClient(self, FollowJointTrajectory, args.action_name)

    def load_target(self, args: argparse.Namespace) -> tuple[List[str], List[float]]:
        if args.target_json:
            with open(args.target_json) as f:
                data = json.load(f)
            side = data.get("side", args.side)
            joint_names = data.get("joint_names") or [f"joint_{side[0]}a{i}" for i in range(8)]
            positions = data["positions"]
        else:
            side = args.side
            joint_names = [f"joint_{side[0]}a{i}" for i in range(8)]
            positions = args.positions

        if len(joint_names) != 8 or len(positions) != 8:
            raise ValueError("joint_names and positions must both have length 8")
        if any(not math.isfinite(float(value)) for value in positions):
            raise ValueError(f"invalid joint target: {positions}")
        return list(joint_names), [float(value) for value in positions]

    def joint_state_callback(self, msg: JointState) -> None:
        self.joint_state = msg

    def send(self) -> None:
        if self.args.backend == "sdk":
            self.send_with_sdk()
            return
        self.send_with_action()

    def send_with_sdk(self) -> None:
        try:
            from unix_robot_sdk import UnixArm
        except ImportError as exc:
            raise RuntimeError(
                "unix_robot_sdk is not available. Run this on the robot after sourcing "
                "/home/unix_ai/work/controller/install/setup.bash"
            ) from exc

        arm = UnixArm(self, side=self.args.side)
        self.get_logger().info("Waiting for UnixArm SDK readiness")
        arm.wait_ready()

        self.get_logger().info("Sending joint target through UnixArm.move_to_joints:")
        for name, value in zip(self.joint_names, self.positions):
            self.get_logger().info(f"  {name}: {value:.6f}")

        success = arm.move_to_joints(self.positions, duration=float(self.args.duration))
        self.get_logger().info(f"UnixArm.move_to_joints success={success}")
        if not success:
            raise RuntimeError("UnixArm.move_to_joints returned False")

        time.sleep(0.2)
        try:
            self.get_logger().info("Current joints after command:")
            arm.print_current_joints()
        except Exception as exc:
            self.get_logger().warn(f"Failed to print current joints: {exc}")

    def send_with_action(self) -> None:
        self.get_logger().info(
            "ROS env: "
            f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '')}, "
            f"RMW_IMPLEMENTATION={os.environ.get('RMW_IMPLEMENTATION', '')}, "
            f"ROS_LOCALHOST_ONLY={os.environ.get('ROS_LOCALHOST_ONLY', '')}"
        )
        self.log_discovered_actions("initial")
        self.wait_for_joint_states()
        current = self.get_current_joints()
        self.get_logger().info("Current joints before command:")
        for name, value in zip(self.joint_names, current):
            self.get_logger().info(f"  {name}: {value:.6f}")

        self.get_logger().info(f"Waiting for action server: {self.args.action_name}")
        if not self.wait_for_server_with_diagnostics():
            self.log_discovered_actions("final")
            raise RuntimeError(f"Action server is not ready: {self.args.action_name}")

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self.joint_names
        point = JointTrajectoryPoint()
        point.positions = self.positions
        duration = float(self.args.duration)
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        goal.trajectory.points.append(point)
        goal.goal_time_tolerance.sec = 1

        self.get_logger().info("Sending joint target:")
        for name, value in zip(self.joint_names, self.positions):
            self.get_logger().info(f"  {name}: {value:.6f}")

        future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=float(self.args.server_timeout))
        if not future.done():
            raise TimeoutError("Timeout waiting for goal response")
        goal_handle = future.result()
        if goal_handle is None:
            raise RuntimeError("No response from action server")
        if not goal_handle.accepted:
            raise RuntimeError("Goal rejected")

        self.get_logger().info("Goal accepted. Waiting for result...")

        result_future = goal_handle.get_result_async()
        result_timeout = max(float(self.args.server_timeout), float(self.args.duration) + 5.0)
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=result_timeout)
        if not result_future.done():
            raise TimeoutError("Timeout waiting for goal result")
        result = result_future.result().result
        self.get_logger().info(
            f"Goal result: error_code={result.error_code}, error_string={result.error_string}"
        )
        if result.error_code != 0:
            raise RuntimeError(
                f"Goal failed: error_code={result.error_code}, error_string={result.error_string}"
            )

    def wait_for_joint_states(self) -> None:
        self.get_logger().info(f"Waiting for {self.args.joint_states_topic}")
        deadline = time.monotonic() + float(self.args.server_timeout)
        while rclpy.ok() and self.joint_state is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.joint_state is None:
            raise TimeoutError(f"Timeout waiting for {self.args.joint_states_topic}")

    def get_current_joints(self) -> List[float]:
        self.wait_for_joint_states()
        joint_map = dict(zip(self.joint_state.name, self.joint_state.position))
        missing = [name for name in self.joint_names if name not in joint_map]
        if missing:
            raise RuntimeError(f"Missing joints in /joint_states: {missing}")
        return [float(joint_map[name]) for name in self.joint_names]

    def wait_for_server_with_diagnostics(self) -> bool:
        deadline = time.monotonic() + float(self.args.server_timeout)
        attempt = 0
        while rclpy.ok() and time.monotonic() < deadline:
            attempt += 1
            remaining = max(0.1, min(1.0, deadline - time.monotonic()))
            if self.client.wait_for_server(timeout_sec=remaining):
                return True
            if attempt == 1 or attempt % 5 == 0:
                self.log_discovered_actions(f"wait attempt {attempt}")
        return False

    def log_discovered_actions(self, label: str) -> None:
        actions = get_action_names_and_types(self)
        if not actions:
            self.get_logger().warn(f"{label}: no actions discovered by rclpy")
            return
        self.get_logger().info(f"{label}: actions discovered by rclpy:")
        for name, types in actions:
            self.get_logger().info(f"  {name}: {types}")


def default_action(side: str) -> str:
    return f"/{side}_arm_joint_trajectory_position_controller/follow_joint_trajectory"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send UnixAI arm joint target.")
    parser.add_argument("--side", default="left", choices=["left", "right"])
    parser.add_argument("--target-json", default="/tmp/unix_left_arm_joints.json")
    parser.add_argument("--positions", type=float, nargs=8, default=None)
    parser.add_argument("--backend", default="action", choices=["sdk", "action"])
    parser.add_argument("--action-name", default="")
    parser.add_argument("--joint-states-topic", default="/joint_states")
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--server-timeout", type=float, default=5.0)
    parser.add_argument(
        "--sdk-root",
        default="/home/unix_ai/unix_debug",
        help="Directory containing unix_robot_sdk on the robot.",
    )
    args = parser.parse_args()
    if not args.target_json and args.positions is None:
        parser.error("provide --target-json or --positions")
    if args.target_json and not os.path.exists(args.target_json):
        parser.error(f"missing --target-json: {args.target_json}")
    args.action_name = args.action_name or default_action(args.side)
    return args


def main() -> None:
    args = parse_args()
    if args.sdk_root and args.sdk_root not in sys.path:
        sys.path.insert(0, args.sdk_root)
    rclpy.init()
    node = UnixArmJointSender(args)
    try:
        node.send()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
