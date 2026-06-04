#!/usr/bin/env python3
"""
Capture one synchronized RGB-D frame from ROS2 into a FoundationPose scene folder.

Expected FoundationPose layout:
  demo_data/cup0/
    rgb/000000.png        RGB image
    depth/000000.png      uint16 depth in millimeters, aligned to RGB
    masks/000000.png      object mask, managed separately by SAM/manual tools
    cam_K.txt             3x3 camera intrinsics
"""

import argparse
import os
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image


def msg_stamp_sec(msg) -> float:
    return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9


def image_msg_to_rgb(msg: Image) -> np.ndarray:
    encoding = msg.encoding.lower()
    data = np.frombuffer(msg.data, dtype=np.uint8)

    if encoding in ("rgb8", "bgr8"):
        row = data.reshape((msg.height, msg.step))[:, : msg.width * 3]
        image = row.reshape((msg.height, msg.width, 3))
        if encoding == "bgr8":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image.copy()

    if encoding in ("rgba8", "bgra8"):
        row = data.reshape((msg.height, msg.step))[:, : msg.width * 4]
        image = row.reshape((msg.height, msg.width, 4))
        code = cv2.COLOR_RGBA2RGB if encoding == "rgba8" else cv2.COLOR_BGRA2RGB
        return cv2.cvtColor(image, code)

    if encoding in ("mono8", "8uc1"):
        row = data.reshape((msg.height, msg.step))[:, : msg.width]
        return cv2.cvtColor(row, cv2.COLOR_GRAY2RGB)

    if encoding in ("jpeg", "jpg", "mjpeg"):
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"failed to decode {msg.encoding} image")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    raise ValueError(f"unsupported color encoding: {msg.encoding}")


def depth_msg_to_uint16_mm(msg: Image) -> np.ndarray:
    encoding = msg.encoding.lower()

    if encoding in ("16uc1", "mono16"):
        data = np.frombuffer(msg.data, dtype=np.uint16)
        row = data.reshape((msg.height, msg.step // 2))[:, : msg.width]
        return row.copy()

    if encoding == "32fc1":
        data = np.frombuffer(msg.data, dtype=np.float32)
        row = data.reshape((msg.height, msg.step // 4))[:, : msg.width]
        depth_mm = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0
        return np.clip(depth_mm, 0, np.iinfo(np.uint16).max).astype(np.uint16)

    raise ValueError(f"unsupported depth encoding: {msg.encoding}")


class FoundationPoseRgbdCapture(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("foundationpose_rgbd_capture")
        self.args = args
        self.latest_color: Optional[Tuple[Image, np.ndarray]] = None
        self.latest_depth: Optional[Tuple[Image, np.ndarray]] = None
        self.camera_matrix: Optional[np.ndarray] = None
        self.saved = False
        self.done = False

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.create_subscription(Image, args.image_topic, self.color_callback, qos)
        self.create_subscription(Image, args.depth_topic, self.depth_callback, qos)
        self.create_subscription(CameraInfo, args.camera_info_topic, self.camera_info_callback, 10)
        self.create_timer(1.0 / max(args.rate, 0.1), self.timer_callback)

        self.get_logger().info(f"image_topic={args.image_topic}")
        self.get_logger().info(f"depth_topic={args.depth_topic}")
        self.get_logger().info(f"camera_info_topic={args.camera_info_topic}")
        self.get_logger().info(f"output_dir={os.path.abspath(args.output_dir)}")

    def color_callback(self, msg: Image) -> None:
        try:
            self.latest_color = (msg, image_msg_to_rgb(msg))
        except ValueError as exc:
            self.get_logger().warn(str(exc))

    def depth_callback(self, msg: Image) -> None:
        try:
            self.latest_depth = (msg, depth_msg_to_uint16_mm(msg))
        except ValueError as exc:
            self.get_logger().warn(str(exc))

    def camera_info_callback(self, msg: CameraInfo) -> None:
        self.camera_matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def timer_callback(self) -> None:
        if self.args.once and self.saved:
            self.done = True
            return
        if self.latest_color is None or self.latest_depth is None or self.camera_matrix is None:
            return

        color_msg, rgb = self.latest_color
        depth_msg, depth_mm = self.latest_depth
        dt = abs(msg_stamp_sec(color_msg) - msg_stamp_sec(depth_msg))
        if dt > self.args.max_sync_dt:
            self.get_logger().warn(
                f"RGB/depth timestamps differ by {dt:.3f}s; waiting for closer pair"
            )
            return

        self.save_frame(rgb, depth_mm)
        self.saved = True
        self.get_logger().info(
            f"saved frame {self.args.frame_id}: rgb={rgb.shape}, depth={depth_mm.shape}, sync_dt={dt:.3f}s"
        )
        if self.args.once:
            self.done = True

    def save_frame(self, rgb: np.ndarray, depth_mm: np.ndarray) -> None:
        rgb_dir = os.path.join(self.args.output_dir, "rgb")
        depth_dir = os.path.join(self.args.output_dir, "depth")
        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)

        stem = f"{int(self.args.frame_id):06d}"
        rgb_path = os.path.join(rgb_dir, f"{stem}.png")
        depth_path = os.path.join(depth_dir, f"{stem}.png")
        k_path = os.path.join(self.args.output_dir, "cam_K.txt")

        cv2.imwrite(rgb_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(depth_path, depth_mm)
        np.savetxt(k_path, self.camera_matrix, fmt="%.10f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save ROS2 RGB-D messages into FoundationPose demo_data format."
    )
    parser.add_argument("--image-topic", default="/camera/color/image_raw")
    parser.add_argument("--depth-topic", default="/camera/depth/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    parser.add_argument("--output-dir", default="/home/zrx/FoundationPose/demo_data/cup0")
    parser.add_argument("--frame-id", type=int, default=0)
    parser.add_argument("--max-sync-dt", type=float, default=0.05)
    parser.add_argument("--rate", type=float, default=5.0)
    parser.add_argument("--once", action="store_true", help="Save one frame and exit.")
    return parser.parse_args()


def main() -> None:
    rclpy.init()
    args = parse_args()
    node = FoundationPoseRgbdCapture(args)
    try:
        if args.once:
            while rclpy.ok() and not node.done:
                try:
                    rclpy.spin_once(node, timeout_sec=0.1)
                except ExternalShutdownException:
                    break
        else:
            try:
                rclpy.spin(node)
            except ExternalShutdownException:
                pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
