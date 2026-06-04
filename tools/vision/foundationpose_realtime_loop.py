#!/usr/bin/env python3
"""
Realtime-ish RGB-D to FoundationPose loop.

This node runs outside the FoundationPose conda env:
  - subscribes ROS2 RGB-D + camera_info
  - writes demo_data/cup0/rgb/depth/cam_K
  - optionally runs a SAM command to update masks/000000.png
  - runs FoundationPose in a subprocess
  - displays live RGB/depth/mask and FoundationPose official visualization
  - publishes/prints T_camera_object by default
  - can optionally publish/print T_body_object when T_body_camera is provided
"""

import argparse
import os
import shlex
import subprocess
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

try:
    import open3d as o3d
except ModuleNotFoundError:
    o3d = None


def image_msg_to_rgb(msg: Image) -> np.ndarray:
    encoding = msg.encoding.lower()
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if encoding in ("rgb8", "bgr8"):
        row = data.reshape((msg.height, msg.step))[:, : msg.width * 3]
        image = row.reshape((msg.height, msg.width, 3))
        if encoding == "bgr8":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image.copy()
    raise ValueError(f"unsupported color encoding: {msg.encoding}")


def depth_msg_to_uint16_mm(msg: Image) -> np.ndarray:
    encoding = msg.encoding.lower()
    if encoding in ("16uc1", "mono16"):
        data = np.frombuffer(msg.data, dtype=np.uint16)
        return data.reshape((msg.height, msg.step // 2))[:, : msg.width].copy()
    if encoding == "32fc1":
        data = np.frombuffer(msg.data, dtype=np.float32)
        depth_m = data.reshape((msg.height, msg.step // 4))[:, : msg.width]
        return np.clip(np.nan_to_num(depth_m) * 1000.0, 0, 65535).astype(np.uint16)
    raise ValueError(f"unsupported depth encoding: {msg.encoding}")


def inv_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rotation_matrix_to_quaternion(R: np.ndarray) -> Tuple[float, float, float, float]:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = np.trace(R)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


class FoundationPoseRealtimeLoop(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("Unixvisual")
        self.args = args
        self.lock = threading.Lock()
        self.latest_rgb: Optional[np.ndarray] = None
        self.latest_depth_mm: Optional[np.ndarray] = None
        self.camera_matrix: Optional[np.ndarray] = None
        self.latest_pose_camera_object: Optional[np.ndarray] = None
        self.latest_pose_body_object: Optional[np.ndarray] = None
        self.latest_frame_id = "camera_color_optical_frame"
        self.latest_status = "waiting for RGB-D"
        self.running_foundationpose = False
        self.stop_requested = False
        self.last_run_time = 0.0
        self.last_wait_log_time = 0.0
        self.last_pointcloud_update_time = 0.0
        self.last_camera_model_warn_time = 0.0
        self.ready_frame_sequence = 0
        self.last_started_frame_sequence = 0
        self.pose_sequence = 0
        self.pending_cleanup_after_viewer = False
        self.input_subscriptions_open = False
        self.color_sub = None
        self.depth_sub = None
        self.camera_info_sub = None
        self.pointcloud_vis = None
        self.pointcloud_geom = None

        self.T_body_camera = self.load_optional_T(args.T_body_camera)
        if args.pointcloud_viewer and o3d is None:
            self.get_logger().warn("Open3D is not available; cup point cloud viewer disabled")
            args.pointcloud_viewer = False

        self.sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.open_input_subscriptions()
        self.pose_pub = self.create_publisher(PoseStamped, args.pose_topic, 10) if args.pose_topic else None
        self.xyz_pub = self.create_publisher(PointStamped, args.xyz_topic, 10) if args.xyz_topic else None
        self.body_pose_pub = (
            self.create_publisher(PoseStamped, args.body_pose_topic, 10)
            if args.body_pose_topic
            else None
        )
        self.create_timer(1.0 / max(args.viewer_rate, 0.5), self.viewer_tick)
        self.create_timer(0.2, self.worker_tick)

        self.get_logger().info(f"scene_dir={args.scene_dir}")
        self.get_logger().info(f"mesh_file={args.mesh_file}")
        self.get_logger().info(f"foundationpose_dir={args.foundationpose_dir}")
        self.get_logger().info(f"image_topic={args.image_topic}")
        self.get_logger().info(f"depth_topic={args.depth_topic}")
        self.get_logger().info(f"camera_info_topic={args.camera_info_topic}")
        self.get_logger().info("pose topics publish only fresh FoundationPose results; stale pose republish is disabled")
        if args.pointcloud_viewer:
            self.get_logger().info("cup point cloud viewer enabled")

    def open_input_subscriptions(self) -> None:
        with self.lock:
            if self.input_subscriptions_open:
                return
            self.latest_rgb = None
            self.latest_depth_mm = None
            self.camera_matrix = None
            self.input_subscriptions_open = True
            self.latest_status = "waiting for fresh RGB-D"

        self.color_sub = self.create_subscription(
            Image,
            self.args.image_topic,
            self.color_callback,
            self.sensor_qos,
        )
        self.depth_sub = self.create_subscription(
            Image,
            self.args.depth_topic,
            self.depth_callback,
            self.sensor_qos,
        )
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            self.args.camera_info_topic,
            self.camera_info_callback,
            10,
        )
        self.get_logger().info("opened RGB/depth/camera_info subscriptions for one fresh frame")

    def close_input_subscriptions_if_ready(self) -> None:
        with self.lock:
            ready = (
                self.input_subscriptions_open
                and self.latest_rgb is not None
                and self.latest_depth_mm is not None
                and self.camera_matrix is not None
            )
            if not ready:
                return
            self.input_subscriptions_open = False
            self.ready_frame_sequence += 1
            frame_sequence = self.ready_frame_sequence
            self.latest_status = f"captured RGB-D frame seq={frame_sequence}"
            subscriptions = [
                self.color_sub,
                self.depth_sub,
                self.camera_info_sub,
            ]
            self.color_sub = None
            self.depth_sub = None
            self.camera_info_sub = None

        for subscription in subscriptions:
            if subscription is not None:
                self.destroy_subscription(subscription)
        self.get_logger().info(
            f"captured RGB/depth/camera_info frame seq={frame_sequence}; input subscriptions closed"
        )

    def load_optional_T(self, path: str) -> Optional[np.ndarray]:
        if not path:
            return None
        if not os.path.exists(path):
            self.get_logger().warn(f"missing T_body_camera; body pose disabled: {path}")
            return None
        return np.loadtxt(path, dtype=np.float64).reshape(4, 4)

    def color_callback(self, msg: Image) -> None:
        try:
            rgb = image_msg_to_rgb(msg)
        except ValueError as exc:
            self.get_logger().warn(str(exc))
            return
        with self.lock:
            if not self.input_subscriptions_open:
                return
            self.latest_rgb = rgb
            if msg.header.frame_id:
                self.latest_frame_id = msg.header.frame_id
        self.write_rgb_file(rgb)
        self.close_input_subscriptions_if_ready()

    def depth_callback(self, msg: Image) -> None:
        try:
            depth_mm = depth_msg_to_uint16_mm(msg)
        except ValueError as exc:
            self.get_logger().warn(str(exc))
            return
        with self.lock:
            if not self.input_subscriptions_open:
                return
            self.latest_depth_mm = depth_mm
        self.write_depth_file(depth_mm)
        self.close_input_subscriptions_if_ready()

    def camera_info_callback(self, msg: CameraInfo) -> None:
        with self.lock:
            if not self.input_subscriptions_open:
                return
            K = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
            self.camera_matrix = K
            if msg.header.frame_id:
                self.latest_frame_id = msg.header.frame_id
        self.write_camera_matrix_file(K)
        self.close_input_subscriptions_if_ready()

    def worker_tick(self) -> None:
        if self.running_foundationpose:
            return
        now = time.monotonic()
        if now - self.last_run_time < self.args.foundationpose_period:
            return
        with self.lock:
            ready = (
                self.latest_rgb is not None
                and self.latest_depth_mm is not None
                and self.camera_matrix is not None
            )
            has_fresh_input = self.ready_frame_sequence > self.last_started_frame_sequence
        if not ready:
            if now - self.last_wait_log_time >= self.args.wait_log_period:
                missing = []
                with self.lock:
                    if self.latest_rgb is None:
                        missing.append(self.args.image_topic)
                    if self.latest_depth_mm is None:
                        missing.append(self.args.depth_topic)
                    if self.camera_matrix is None:
                        missing.append(self.args.camera_info_topic)
                self.get_logger().warn("waiting for inputs: " + ", ".join(missing))
                self.last_wait_log_time = now
            return

        if not has_fresh_input:
            return

        with self.lock:
            self.last_started_frame_sequence = self.ready_frame_sequence
        self.last_run_time = now
        threading.Thread(target=self.foundationpose_worker, daemon=True).start()

    def foundationpose_worker(self) -> None:
        self.running_foundationpose = True
        try:
            self.cleanup_mask_and_pose_files()
            if not self.write_scene_files():
                self.latest_status = "skipped FoundationPose: incomplete RGB-D scene"
                return
            if self.args.sam_command:
                self.latest_status = "running SAM"
                self.run_shell(self.args.sam_command)

            mask_path = os.path.join(self.args.scene_dir, "masks", "000000.png")
            if not os.path.exists(mask_path):
                self.latest_status = f"missing mask: {mask_path}"
                return

            self.latest_status = "running FoundationPose"
            pose_path = os.path.join(self.args.debug_dir, "ob_in_cam", "000000.txt")
            if os.path.exists(pose_path):
                os.remove(pose_path)
            cmd = [
                "conda",
                "run",
                "-n",
                self.args.conda_env,
                "python",
                "run_demo.py",
                "--mesh_file",
                self.args.mesh_file,
                "--test_scene_dir",
                self.args.scene_dir,
                "--debug",
                str(self.args.foundationpose_debug),
                "--debug_dir",
                self.args.debug_dir,
            ]
            proc = subprocess.run(
                cmd,
                cwd=self.args.foundationpose_dir,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=self.args.foundationpose_timeout,
                check=False,
            )
            if proc.returncode != 0:
                self.latest_status = f"FoundationPose failed: {proc.returncode}"
                self.get_logger().warn(proc.stdout[-2000:])
                return

            if not os.path.exists(pose_path):
                self.latest_status = f"missing pose: {pose_path}"
                return
            T_camera_object = np.loadtxt(pose_path, dtype=np.float64).reshape(4, 4)
            T_body_object = (
                self.T_body_camera @ T_camera_object if self.T_body_camera is not None else None
            )
            with self.lock:
                self.latest_pose_camera_object = T_camera_object
                self.latest_pose_body_object = T_body_object
                camera_frame_id = self.latest_frame_id
                self.pose_sequence += 1
                pose_sequence = self.pose_sequence
            self.print_pose(T_camera_object, T_body_object)
            self.publish_pose(T_camera_object, camera_frame_id, self.pose_pub)
            self.publish_xyz(T_camera_object, camera_frame_id, self.xyz_pub)
            if T_body_object is not None:
                self.publish_pose(T_body_object, self.args.body_pose_frame, self.body_pose_pub)
            self.get_logger().info(f"published fresh FoundationPose result pose_seq={pose_sequence}")
            self.latest_status = "pose updated"
            self.pending_cleanup_after_viewer = True
            self.log_scene_file_state("after pose publish")
        except subprocess.TimeoutExpired:
            self.latest_status = "FoundationPose timeout"
        except Exception as exc:
            self.latest_status = f"error: {exc}"
            self.get_logger().warn(self.latest_status)
        finally:
            self.running_foundationpose = False
            if not self.pending_cleanup_after_viewer:
                self.cleanup_temporary_scene_files()
                self.open_input_subscriptions()

    def temporary_scene_paths(self) -> list[str]:
        return [
            os.path.join(self.args.scene_dir, "rgb", "000000.png"),
            os.path.join(self.args.scene_dir, "depth", "000000.png"),
            os.path.join(self.args.scene_dir, "masks", "000000.png"),
            os.path.join(self.args.scene_dir, "cam_K.txt"),
            os.path.join(self.args.debug_dir, "ob_in_cam", "000000.txt"),
            os.path.join(self.args.debug_dir, "track_vis", "000000.png"),
        ]

    def stale_result_paths(self) -> list[str]:
        return [
            os.path.join(self.args.scene_dir, "masks", "000000.png"),
            os.path.join(self.args.debug_dir, "ob_in_cam", "000000.txt"),
        ]

    def cleanup_mask_and_pose_files(self) -> None:
        removed = []
        for path in self.stale_result_paths():
            try:
                os.remove(path)
                removed.append(path)
            except FileNotFoundError:
                continue
        if removed:
            self.get_logger().info(
                "cleaned stale FoundationPose result files: "
                + ", ".join(removed)
            )

    def cleanup_temporary_scene_files(self, reset_status: bool = True) -> None:
        removed = []
        for path in self.temporary_scene_paths():
            try:
                os.remove(path)
                removed.append(path)
            except FileNotFoundError:
                continue
        if removed:
            self.get_logger().info(
                "cleaned FoundationPose temporary files after viewer display: "
                + ", ".join(removed)
            )
        with self.lock:
            self.latest_pose_camera_object = None
            self.latest_pose_body_object = None
            if reset_status:
                self.latest_status = "waiting fresh frame"
        self.log_scene_file_state("after cleanup")

    def log_scene_file_state(self, label: str) -> None:
        states = []
        for path in self.temporary_scene_paths():
            rel = path
            if path.startswith(self.args.scene_dir):
                rel = os.path.relpath(path, self.args.scene_dir)
            elif path.startswith(self.args.debug_dir):
                rel = os.path.join("debug", os.path.relpath(path, self.args.debug_dir))
            if os.path.exists(path):
                states.append(f"{rel}=yes({os.path.getsize(path)}B)")
            else:
                states.append(f"{rel}=no")
        self.get_logger().info(f"scene file state {label}: " + ", ".join(states))

    def write_rgb_file(self, rgb: np.ndarray) -> None:
        os.makedirs(os.path.join(self.args.scene_dir, "rgb"), exist_ok=True)
        cv2.imwrite(os.path.join(self.args.scene_dir, "rgb", "000000.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def write_depth_file(self, depth_mm: np.ndarray) -> None:
        os.makedirs(os.path.join(self.args.scene_dir, "depth"), exist_ok=True)
        cv2.imwrite(os.path.join(self.args.scene_dir, "depth", "000000.png"), depth_mm)

    def write_camera_matrix_file(self, K: np.ndarray) -> None:
        os.makedirs(self.args.scene_dir, exist_ok=True)
        np.savetxt(os.path.join(self.args.scene_dir, "cam_K.txt"), K, fmt="%.10f")

    def write_scene_files(self) -> bool:
        with self.lock:
            rgb = None if self.latest_rgb is None else self.latest_rgb.copy()
            depth_mm = None if self.latest_depth_mm is None else self.latest_depth_mm.copy()
            K = None if self.camera_matrix is None else self.camera_matrix.copy()
        if rgb is None or depth_mm is None or K is None:
            return False

        self.warn_if_camera_model_mismatch(rgb, depth_mm, K)

        self.write_rgb_file(rgb)
        self.write_depth_file(depth_mm)
        self.write_camera_matrix_file(K)
        self.log_scene_file_state("after RGB-D write")
        return True

    def run_shell(self, command: str) -> None:
        subprocess.run(
            command,
            cwd=self.args.foundationpose_dir,
            shell=True,
            timeout=self.args.sam_timeout,
            check=True,
        )

    def make_pose_msg(self, T: np.ndarray, frame_id: str) -> PoseStamped:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.pose.position.x = float(T[0, 3])
        msg.pose.position.y = float(T[1, 3])
        msg.pose.position.z = float(T[2, 3])
        qx, qy, qz, qw = rotation_matrix_to_quaternion(T[:3, :3])
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        return msg

    def publish_pose(self, T: np.ndarray, frame_id: str, publisher) -> None:
        if publisher is not None:
            publisher.publish(self.make_pose_msg(T, frame_id))

    def make_xyz_msg(self, T: np.ndarray, frame_id: str) -> PointStamped:
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.point.x = float(T[0, 3])
        msg.point.y = float(T[1, 3])
        msg.point.z = float(T[2, 3])
        return msg

    def publish_xyz(self, T: np.ndarray, frame_id: str, publisher) -> None:
        if publisher is not None:
            publisher.publish(self.make_xyz_msg(T, frame_id))

    def warn_if_camera_model_mismatch(self, rgb: np.ndarray, depth_mm: np.ndarray, K: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        dh, dw = depth_mm.shape[:2]
        cx, cy = float(K[0, 2]), float(K[1, 2])
        fx, fy = float(K[0, 0]), float(K[1, 1])
        mismatch = []
        if (h, w) != (dh, dw):
            mismatch.append(f"rgb={w}x{h}, depth={dw}x{dh}")
        if not (0.0 <= cx < w and 0.0 <= cy < h):
            mismatch.append(f"principal point cx/cy={cx:.1f}/{cy:.1f} outside image {w}x{h}")
        if fx <= 0.0 or fy <= 0.0:
            mismatch.append(f"invalid focal fx/fy={fx:.1f}/{fy:.1f}")
        if mismatch:
            now = time.monotonic()
            if now - self.last_camera_model_warn_time > 5.0:
                self.get_logger().warn("camera model mismatch: " + "; ".join(mismatch))
                self.last_camera_model_warn_time = now

    def make_masked_pointcloud(
        self,
        rgb: np.ndarray,
        depth_mm: np.ndarray,
        K: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if mask.shape[:2] != depth_mm.shape[:2]:
            mask = cv2.resize(mask, (depth_mm.shape[1], depth_mm.shape[0]), interpolation=cv2.INTER_NEAREST)
        if rgb.shape[:2] != depth_mm.shape[:2]:
            rgb = cv2.resize(rgb, (depth_mm.shape[1], depth_mm.shape[0]), interpolation=cv2.INTER_LINEAR)

        depth_m = depth_mm.astype(np.float32) * 0.001
        valid = (
            (mask > 0)
            & (depth_m >= self.args.pointcloud_min_depth)
            & (depth_m <= self.args.pointcloud_max_depth)
            & np.isfinite(depth_m)
        )
        vs, us = np.nonzero(valid)
        if vs.size == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

        if vs.size > self.args.pointcloud_max_points:
            idx = np.linspace(0, vs.size - 1, self.args.pointcloud_max_points).astype(np.int64)
            vs = vs[idx]
            us = us[idx]

        z = depth_m[vs, us].astype(np.float64)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        x = (us.astype(np.float64) - cx) * z / fx
        y = (vs.astype(np.float64) - cy) * z / fy
        points = np.column_stack((x, y, z))
        colors = rgb[vs, us].astype(np.float64) / 255.0
        return points, colors

    def update_pointcloud_viewer(self, rgb: np.ndarray, depth_mm: np.ndarray, K: np.ndarray) -> None:
        if not self.args.pointcloud_viewer:
            return

        now = time.monotonic()
        if now - self.last_pointcloud_update_time < self.args.pointcloud_period:
            if self.pointcloud_vis is not None:
                self.pointcloud_vis.poll_events()
                self.pointcloud_vis.update_renderer()
            return
        self.last_pointcloud_update_time = now

        mask_path = os.path.join(self.args.scene_dir, "masks", "000000.png")
        if not os.path.exists(mask_path):
            return
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return

        points, colors = self.make_masked_pointcloud(rgb, depth_mm, K, mask)
        if points.shape[0] == 0:
            return

        if self.pointcloud_vis is None:
            self.pointcloud_vis = o3d.visualization.Visualizer()
            self.pointcloud_vis.create_window("Cup point cloud", width=900, height=700)
            render = self.pointcloud_vis.get_render_option()
            render.background_color = np.asarray([0.02, 0.02, 0.02])
            render.point_size = float(self.args.pointcloud_point_size)

        if self.pointcloud_geom is None:
            self.pointcloud_geom = o3d.geometry.PointCloud()
            self.pointcloud_geom.points = o3d.utility.Vector3dVector(points)
            self.pointcloud_geom.colors = o3d.utility.Vector3dVector(colors)
            self.pointcloud_vis.add_geometry(self.pointcloud_geom)
        else:
            self.pointcloud_geom.points = o3d.utility.Vector3dVector(points)
            self.pointcloud_geom.colors = o3d.utility.Vector3dVector(colors)
            self.pointcloud_vis.update_geometry(self.pointcloud_geom)

        self.pointcloud_vis.poll_events()
        self.pointcloud_vis.update_renderer()

    def print_pose(self, T_camera_object: np.ndarray, T_body_object: Optional[np.ndarray]) -> None:
        print("\n========== FoundationPose ==========")
        print("T_camera_object = camera_color_optical_frame <- object")
        print(np.array2string(T_camera_object, precision=5, suppress_small=False))
        xyz = T_camera_object[:3, 3]
        qx, qy, qz, qw = rotation_matrix_to_quaternion(T_camera_object[:3, :3])
        print(
            "camera pose xyz[m] quat[x y z w]: "
            f"{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}, "
            f"{qx:.5f}, {qy:.5f}, {qz:.5f}, {qw:.5f}"
        )
        if T_body_object is not None:
            xyz = T_body_object[:3, 3]
            qx, qy, qz, qw = rotation_matrix_to_quaternion(T_body_object[:3, :3])
            print("T_body_object = body_link <- object")
            print(np.array2string(T_body_object, precision=5, suppress_small=False))
            print(
                "body pose xyz[m] quat[x y z w]: "
                f"{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}, "
                f"{qx:.5f}, {qy:.5f}, {qz:.5f}, {qw:.5f}"
            )

    def viewer_tick(self) -> None:
        with self.lock:
            rgb = None if self.latest_rgb is None else self.latest_rgb.copy()
            depth_mm = None if self.latest_depth_mm is None else self.latest_depth_mm.copy()
            K = None if self.camera_matrix is None else self.camera_matrix.copy()
            T_camera_object = None if self.latest_pose_camera_object is None else self.latest_pose_camera_object.copy()
            T_body_object = None if self.latest_pose_body_object is None else self.latest_pose_body_object.copy()
            status = self.latest_status
        if rgb is None:
            return

        rgb_panel = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.draw_pose_text(rgb_panel, T_camera_object, T_body_object, status)
        panels = [rgb_panel]
        if depth_mm is not None:
            depth_vis = self.depth_to_vis(depth_mm)
            panels.append(depth_vis)

        mask_path = os.path.join(self.args.scene_dir, "masks", "000000.png")
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                if mask.shape[:2] != panels[0].shape[:2]:
                    mask = cv2.resize(
                        mask,
                        (panels[0].shape[1], panels[0].shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                overlay = panels[0].copy()
                overlay[mask > 0] = (0.4 * overlay[mask > 0] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
                panels.append(overlay)

        fp_vis_path = os.path.join(self.args.debug_dir, "track_vis", "000000.png")
        if os.path.exists(fp_vis_path):
            fp_vis = cv2.imread(fp_vis_path, cv2.IMREAD_COLOR)
            if fp_vis is not None:
                panels.append(fp_vis)

        canvas = self.make_canvas(panels)
        y = 28
        self.put_text(canvas, f"status: {status}", (10, y))
        y += 28
        if T_camera_object is not None:
            xyz = T_camera_object[:3, 3]
            self.put_text(canvas, f"camera xyz [m]: {xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}", (10, y))
            y += 28
        if T_body_object is not None:
            xyz = T_body_object[:3, 3]
            self.put_text(canvas, f"body xyz [m]: {xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}", (10, y))

        if depth_mm is not None and K is not None:
            self.update_pointcloud_viewer(rgb, depth_mm, K)

        cv2.imshow("UnixAI FoundationPose realtime", canvas)
        key = cv2.waitKey(1) & 0xFF
        if self.pending_cleanup_after_viewer:
            self.pending_cleanup_after_viewer = False
            self.cleanup_temporary_scene_files()
            self.open_input_subscriptions()
        if key in (27, ord("q")):
            self.stop_requested = True
            rclpy.shutdown()

    def draw_pose_text(
        self,
        image: np.ndarray,
        T_camera_object: Optional[np.ndarray],
        T_body_object: Optional[np.ndarray],
        status: str,
    ) -> None:
        lines = [f"status: {status}"]
        if T_camera_object is not None:
            xyz = T_camera_object[:3, 3]
            lines.append(f"camera xyz [m]: {xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f}")
        if T_body_object is not None:
            xyz = T_body_object[:3, 3]
            lines.append(f"body xyz [m]: {xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f}")

        x, y = 12, 28
        for line in lines:
            self.put_text(image, line, (x, y))
            y += 28

    def depth_to_vis(self, depth_mm: np.ndarray) -> np.ndarray:
        valid = depth_mm > 0
        if np.any(valid):
            lo = np.percentile(depth_mm[valid], 2)
            hi = np.percentile(depth_mm[valid], 98)
            if hi <= lo:
                hi = lo + 1.0
            norm = np.clip((depth_mm.astype(np.float32) - lo) / (hi - lo), 0, 1)
        else:
            norm = np.zeros_like(depth_mm, dtype=np.float32)
        return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)

    def make_canvas(self, panels) -> np.ndarray:
        target_h = 360
        resized = []
        for panel in panels:
            h, w = panel.shape[:2]
            scale = target_h / max(h, 1)
            resized.append(cv2.resize(panel, (int(w * scale), target_h)))
        return np.concatenate(resized, axis=1)

    def put_text(self, image: np.ndarray, text: str, org) -> None:
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    def destroy_node(self) -> None:
        for subscription in (self.color_sub, self.depth_sub, self.camera_info_sub):
            if subscription is not None:
                self.destroy_subscription(subscription)
        self.color_sub = None
        self.depth_sub = None
        self.camera_info_sub = None
        self.input_subscriptions_open = False
        if self.pointcloud_vis is not None:
            self.pointcloud_vis.destroy_window()
            self.pointcloud_vis = None
        cv2.destroyAllWindows()
        super().destroy_node()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realtime RGB-D + FoundationPose monitor.")
    parser.add_argument("--image-topic", default="/camera/color/image_raw")
    parser.add_argument("--depth-topic", default="/camera/depth/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    parser.add_argument("--pose-topic", default="/foundationpose/object_pose")
    parser.add_argument("--xyz-topic", default="/foundationpose/object_xyz")
    parser.add_argument("--body-pose-topic", default="")
    parser.add_argument("--body-pose-frame", default="body_link")
    parser.add_argument("--foundationpose-dir", default="/home/zrx/FoundationPose")
    parser.add_argument("--scene-dir", default="/home/zrx/FoundationPose/demo_data/cup0")
    parser.add_argument("--mesh-file", default="/home/zrx/FoundationPose/demo_data/cup0/mesh/cup.obj")
    parser.add_argument("--debug-dir", default="/home/zrx/FoundationPose/debug")
    parser.add_argument("--conda-env", default="foundationpose")
    parser.add_argument("--T-body-camera", default="")
    parser.add_argument("--foundationpose-period", type=float, default=2.0)
    parser.add_argument("--foundationpose-timeout", type=float, default=120.0)
    parser.add_argument("--foundationpose-debug", type=int, default=2)
    parser.add_argument("--viewer-rate", type=float, default=10.0)
    parser.add_argument("--wait-log-period", type=float, default=5.0)
    parser.add_argument("--sam-command", default="", help="Optional shell command that writes masks/000000.png.")
    parser.add_argument("--sam-timeout", type=float, default=30.0)
    parser.add_argument("--pointcloud-viewer", action="store_true", help="Show an Open3D window with only the masked object point cloud.")
    parser.add_argument("--pointcloud-period", type=float, default=0.5)
    parser.add_argument("--pointcloud-max-points", type=int, default=30000)
    parser.add_argument("--pointcloud-min-depth", type=float, default=0.05)
    parser.add_argument("--pointcloud-max-depth", type=float, default=2.0)
    parser.add_argument("--pointcloud-point-size", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = FoundationPoseRealtimeLoop(args)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
