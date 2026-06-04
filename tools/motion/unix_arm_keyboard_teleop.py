#!/usr/bin/env python3
"""
Keyboard teleop for one 8-DOF UnixAI arm using unix_robot_sdk.UnixArm.

Run after sourcing the robot ROS2 environment:
  python3 unix_arm_keyboard_teleop.py --side left

Keys:
  1-8 : move the corresponding joint by the signed step
  +   : positive direction
  -   : negative direction
  [   : halve step
  ]   : double step
  p   : print current joints
  0   : hold current position
  q   : quit
"""

import argparse
import math
import select
import sys
import termios
import time
import tty
from typing import Optional

import rclpy
from rclpy.node import Node
from unix_robot_sdk import UnixArm


def joint_names(side: str) -> list[str]:
    prefix = "la" if side == "left" else "ra"
    return [f"joint_{prefix}{i}" for i in range(8)]


class UnixArmKeyboardTeleop:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.running = True
        self.goal_active = False
        self.direction = 1.0
        self.step_rad = math.radians(args.step_deg)
        self.joint_names = joint_names(args.side)
        self.node = Node(f"unix_{args.side}_arm_keyboard_teleop")
        self.arm = UnixArm(self.node, side=args.side)
        self.old_terminal_settings: Optional[list] = None

        self.print_help()
        self.node.get_logger().info(f"side={args.side}")
        self.node.get_logger().info("backend=unix_robot_sdk.UnixArm")
        self.node.get_logger().info("Waiting for UnixArm SDK readiness...")
        self.arm.wait_ready()
        self.node.get_logger().info("UnixArm SDK is ready")

    def print_help(self) -> None:
        print("")
        print("================ Unix Arm Keyboard Teleop ================")
        print("1-8 : move joint 1..8 by signed step")
        print("+   : set positive direction")
        print("-   : set negative direction")
        print("[   : halve step")
        print("]   : double step")
        print("p   : print current joints")
        print("0   : hold current position")
        print("q   : quit")
        print("==========================================================")
        print("")

    def setup_terminal(self) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError("stdin is not a TTY; run this in an interactive SSH terminal")
        self.old_terminal_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    def restore_terminal(self) -> None:
        if self.old_terminal_settings is None:
            return
        try:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_terminal_settings)
        except Exception:
            pass

    def keyboard_loop(self) -> None:
        self.setup_terminal()
        try:
            while rclpy.ok() and self.running:
                readable, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not readable:
                    continue
                key = sys.stdin.read(1)
                if key:
                    self.handle_key(key)
        finally:
            self.restore_terminal()

    def handle_key(self, key: str) -> None:
        if key in "12345678":
            self.move_joint_delta(int(key) - 1, self.direction * self.step_rad)
        elif key in ("+", "="):
            self.direction = 1.0
            self.node.get_logger().info(f"direction=+, step={self.step_rad:.6f} rad")
        elif key == "-":
            self.direction = -1.0
            self.node.get_logger().info(f"direction=-, step={self.step_rad:.6f} rad")
        elif key == "[":
            self.step_rad = max(math.radians(0.1), self.step_rad * 0.5)
            self.node.get_logger().info(f"step={self.step_rad:.6f} rad")
        elif key == "]":
            self.step_rad = min(math.radians(30.0), self.step_rad * 2.0)
            self.node.get_logger().info(f"step={self.step_rad:.6f} rad")
        elif key == "p":
            self.print_current_joints()
        elif key == "0":
            self.hold_current_position()
        elif key == "q":
            self.running = False

    def get_current_joints(self) -> Optional[list[float]]:
        try:
            return [float(value) for value in self.arm.get_current_joints()]
        except Exception as exc:
            self.node.get_logger().warn(f"UnixArm.get_current_joints failed: {exc}")
            return None

    def print_current_joints(self) -> None:
        try:
            self.arm.print_current_joints()
        except Exception as exc:
            self.node.get_logger().warn(f"UnixArm.print_current_joints failed: {exc}")

    def hold_current_position(self) -> None:
        positions = self.get_current_joints()
        if positions is not None:
            self.move_to_joints(positions)

    def move_joint_delta(self, joint_index: int, delta_rad: float) -> None:
        positions = self.get_current_joints()
        if positions is None:
            return
        target = list(positions)
        target[joint_index] += float(delta_rad)
        self.node.get_logger().info(
            f"joint {joint_index + 1}: {positions[joint_index]:.6f} -> "
            f"{target[joint_index]:.6f} rad"
        )
        self.move_to_joints(target)

    def move_to_joints(self, positions: list[float]) -> None:
        if self.goal_active:
            self.node.get_logger().warn("Previous goal still active; wait before sending another key")
            return
        if len(positions) != 8:
            self.node.get_logger().warn(f"Expected 8 joints, got {len(positions)}")
            return
        if any(not math.isfinite(value) for value in positions):
            self.node.get_logger().warn(f"Invalid joint target: {positions}")
            return

        self.goal_active = True
        try:
            self.node.get_logger().info("Sending joint goal through UnixArm.move_to_joints")
            ok = self.arm.move_to_joints([float(value) for value in positions], duration=float(self.args.duration))
            self.node.get_logger().info(f"UnixArm.move_to_joints success={ok}")
            if not ok:
                self.node.get_logger().warn("UnixArm.move_to_joints returned False")
            time.sleep(0.05)
        except Exception as exc:
            self.node.get_logger().error(f"UnixArm.move_to_joints failed: {exc}")
        finally:
            self.goal_active = False

    def destroy(self) -> None:
        self.running = False
        self.restore_terminal()
        self.node.destroy_node()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keyboard teleop for one UnixAI 8-DOF arm through UnixArm SDK.")
    parser.add_argument("--side", default="left", choices=["left", "right"], help="Arm side.")
    parser.add_argument("--step-deg", type=float, default=5.0, help="Initial joint step in degrees.")
    parser.add_argument("--duration", type=float, default=1.0, help="Trajectory duration in seconds.")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    rclpy.init()
    teleop = UnixArmKeyboardTeleop(parse_args())
    try:
        teleop.keyboard_loop()
    finally:
        teleop.destroy()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
