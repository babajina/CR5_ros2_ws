#!/usr/bin/env python3
"""
Body-mounted camera hand-eye calibration for the UnixAI dual-arm robot.

Verified defaults:
  image topic       : /camera/color/image_raw
  camera info topic : /camera/color/camera_info
  camera frame      : camera_color_optical_frame
  base frame        : body_link
  left EEF frame    : link_lf

Collected data:
  T_camera_aruco : camera_color_optical_frame <- aruco
  T_body_eef     : body_link <- link_lf

Keyboard:
  1-8 : move the corresponding arm joint by the signed step
  +   : positive joint direction
  -   : negative joint direction
  [   : halve joint step
  ]   : double joint step
  p   : print current joints
  0   : hold current arm position
  g   : print latest T_camera_aruco and T_body_eef
  m   : record one hand-eye sample
  n   : save samples to NPZ
  c   : calibrate from current samples
  x   : remove the worst translation-error sample and recalibrate
  v   : verify current pose with saved calibration result
  l   : load NPZ and calibrate
  q   : quit
"""

import argparse
import csv
import json
import math
import os
import select
import sys
import termios
import threading
import tty
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint


def inv_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64).reshape(4)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def transform_msg_to_T(msg) -> np.ndarray:
    t = msg.transform.translation
    q = msg.transform.rotation
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_R([q.x, q.y, q.z, q.w])
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def rotation_error_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    R_err = np.asarray(R1).T @ np.asarray(R2)
    cos_theta = (np.trace(R_err) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def image_msg_to_gray(msg: Image) -> np.ndarray:
    encoding = msg.encoding.lower()
    data = np.frombuffer(msg.data, dtype=np.uint8)

    if encoding in ("mono8", "8uc1"):
        return data.reshape((msg.height, msg.step))[:, : msg.width].copy()

    if encoding in ("bgr8", "rgb8"):
        image = data.reshape((msg.height, msg.step))[:, : msg.width * 3]
        image = image.reshape((msg.height, msg.width, 3))
        code = cv2.COLOR_BGR2GRAY if encoding == "bgr8" else cv2.COLOR_RGB2GRAY
        return cv2.cvtColor(image, code)

    if encoding in ("bgra8", "rgba8"):
        image = data.reshape((msg.height, msg.step))[:, : msg.width * 4]
        image = image.reshape((msg.height, msg.width, 4))
        code = cv2.COLOR_BGRA2GRAY if encoding == "bgra8" else cv2.COLOR_RGBA2GRAY
        return cv2.cvtColor(image, code)

    if encoding in ("yuyv", "yuyv422", "yuv422_yuy2"):
        image = data.reshape((msg.height, msg.step))[:, : msg.width * 2]
        image = image.reshape((msg.height, msg.width, 2))
        return cv2.cvtColor(image, cv2.COLOR_YUV2GRAY_YUY2)

    if encoding in ("jpeg", "jpg", "mjpeg"):
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"failed to decode {msg.encoding} image")
        return image

    raise ValueError(f"unsupported image encoding: {msg.encoding}")


def bgr_to_image_msg(image: np.ndarray, stamp, frame_id: str) -> Image:
    image = np.ascontiguousarray(image, dtype=np.uint8)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = int(image.shape[0])
    msg.width = int(image.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = int(image.shape[1] * 3)
    msg.data = image.tobytes()
    return msg


def safe_imshow(window: str, image: np.ndarray) -> bool:
    try:
        cv2.imshow(window, image)
        cv2.waitKey(1)
        return True
    except cv2.error:
        return False


def aruco_dictionary(name: str):
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco is not available. Install opencv-contrib-python.")
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"Unsupported ArUco dictionary: {name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def aruco_detector_parameters():
    if hasattr(cv2.aruco, "DetectorParameters"):
        params = cv2.aruco.DetectorParameters()
    else:
        params = cv2.aruco.DetectorParameters_create()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 51
    params.adaptiveThreshWinSizeStep = 4
    params.adaptiveThreshConstant = 7
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 6.0
    params.polygonalApproxAccuracyRate = 0.03
    params.minCornerDistanceRate = 0.02
    params.minDistanceToBorder = 1
    params.minMarkerDistanceRate = 0.02
    params.errorCorrectionRate = 0.9
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 100
        params.cornerRefinementMinAccuracy = 0.0001
    return params


def estimate_single_marker_pose(corners, marker_size: float, camera_matrix: np.ndarray, dist_coeffs: np.ndarray):
    if hasattr(cv2.aruco, "estimatePoseSingleMarkers"):
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            [corners],
            marker_size,
            camera_matrix,
            dist_coeffs,
        )
        return rvecs[0][0], tvecs[0][0]

    half = float(marker_size) / 2.0
    object_points = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    image_points = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    flags = cv2.SOLVEPNP_IPPE_SQUARE if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE") else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=flags,
    )
    if not ok:
        raise RuntimeError("cv2.solvePnP failed for ArUco marker")
    return rvec.reshape(3), tvec.reshape(3)


def check_transform_array(name: str, arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"{name} must have shape (N, 4, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def method_id(name: str) -> int:
    table = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    key = name.upper()
    if key not in table:
        raise ValueError(f"Unsupported hand-eye method: {name}")
    return table[key]


def calibrate_body_camera(T_camera_aruco_list, T_body_eef_list, method: str):
    T_camera_aruco_list = check_transform_array("T_camera_aruco", T_camera_aruco_list)
    T_body_eef_list = check_transform_array("T_body_eef", T_body_eef_list)
    if len(T_camera_aruco_list) != len(T_body_eef_list):
        raise ValueError("T_camera_aruco and T_body_eef sample counts do not match")
    if len(T_camera_aruco_list) < 4:
        raise RuntimeError(f"At least 4 samples are required, got {len(T_camera_aruco_list)}")

    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []

    for T_camera_aruco, T_body_eef in zip(T_camera_aruco_list, T_body_eef_list):
        T_eef_body = inv_T(T_body_eef)
        R_gripper2base.append(T_eef_body[:3, :3])
        t_gripper2base.append(T_eef_body[:3, 3].reshape(3, 1))
        R_target2cam.append(T_camera_aruco[:3, :3])
        t_target2cam.append(T_camera_aruco[:3, 3].reshape(3, 1))

    R_body_camera, t_body_camera = cv2.calibrateHandEye(
        R_gripper2base=R_gripper2base,
        t_gripper2base=t_gripper2base,
        R_target2cam=R_target2cam,
        t_target2cam=t_target2cam,
        method=method_id(method),
    )
    T_body_camera = make_T(R_body_camera, t_body_camera)

    T_eef_aruco_list = []
    for T_camera_aruco, T_body_eef in zip(T_camera_aruco_list, T_body_eef_list):
        T_eef_aruco_list.append(inv_T(T_body_eef) @ T_body_camera @ T_camera_aruco)

    return T_body_camera, np.asarray(T_eef_aruco_list, dtype=np.float64)


def verification_stats(T_eef_aruco_list: np.ndarray) -> Dict[str, object]:
    translations = T_eef_aruco_list[:, :3, 3]
    rotations = T_eef_aruco_list[:, :3, :3]
    t_mean = np.mean(translations, axis=0)
    t_error = np.linalg.norm(translations - t_mean, axis=1)
    t_std = np.std(translations, axis=0)
    R_ref = rotations[0]
    r_errors = np.array([rotation_error_deg(R_ref, R) for R in rotations], dtype=np.float64)
    T_eef_aruco_mean = np.eye(4, dtype=np.float64)
    T_eef_aruco_mean[:3, :3] = R_ref
    T_eef_aruco_mean[:3, 3] = t_mean
    return {
        "t_error_m": t_error,
        "r_errors_deg": r_errors,
        "translation_std_xyz_mm": (t_std * 1000.0).tolist(),
        "translation_error_mean_mm": float(np.mean(t_error) * 1000.0),
        "translation_error_max_mm": float(np.max(t_error) * 1000.0),
        "rotation_error_mean_deg": float(np.mean(r_errors)),
        "rotation_error_max_deg": float(np.max(r_errors)),
        "T_eef_aruco_mean": T_eef_aruco_mean,
    }


class UnixBodyHandEyeNode(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("unix_body_handeye_calibration")
        self.args = args
        self.running = True
        self.goal_active = False
        self.lock = threading.Lock()
        self.direction = 1.0
        self.step_rad = math.radians(args.step_deg)

        self.joint_state: Optional[JointState] = None
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
        self.latest_T_camera_aruco: Optional[np.ndarray] = None
        self.latest_aruco_stamp = None
        self.latest_detection_count = 0
        self.warned_image = False

        self.T_camera_aruco_samples: List[np.ndarray] = []
        self.T_body_eef_samples: List[np.ndarray] = []
        self.sample_stamps: List[float] = []
        self.gui_available = True

        self.configure_arm(args.side)
        self.arm_client = ActionClient(self, FollowJointTrajectory, self.action_name)
        self.joint_sub = self.create_subscription(
            JointState,
            args.joint_states_topic,
            self.joint_state_callback,
            10,
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            args.camera_info_topic,
            self.camera_info_callback,
            10,
        )
        self.image_sub = self.create_subscription(Image, args.image_topic, self.image_callback, 10)
        self.debug_image_pub = (
            self.create_publisher(Image, args.debug_image_topic, 10)
            if args.debug_image_topic
            else None
        )

        self.aruco_dict = aruco_dictionary(args.aruco_dict)
        self.aruco_params = aruco_detector_parameters()
        self.aruco_detector = (
            cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
            if hasattr(cv2.aruco, "ArucoDetector")
            else None
        )

        self.old_terminal_settings = None
        if sys.stdin.isatty():
            self.old_terminal_settings = termios.tcgetattr(sys.stdin)
            self.keyboard_thread = threading.Thread(target=self.keyboard_loop, daemon=True)
            self.keyboard_thread.start()
        else:
            self.get_logger().warn("stdin is not a TTY; keyboard control is disabled")

        self.print_help()
        self.get_logger().info(f"image_topic={args.image_topic}")
        self.get_logger().info(f"camera_info_topic={args.camera_info_topic}")
        self.get_logger().info(f"TF: {args.base_frame} <- {args.eef_frame}")
        self.get_logger().info(f"arm action={self.action_name}")
        if self.debug_image_pub is not None:
            self.get_logger().info(f"debug_image_topic={args.debug_image_topic}")
        if self.arm_client.wait_for_server(timeout_sec=args.server_timeout):
            self.get_logger().info("Arm action server is ready")
        else:
            self.get_logger().warn("Arm action server not ready yet; movement keys will retry")

    def configure_arm(self, side: str) -> None:
        if side == "left":
            self.joint_names = [
                "joint_la0",
                "joint_la1",
                "joint_la2",
                "joint_la3",
                "joint_la4",
                "joint_la5",
                "joint_la6",
                "joint_la7",
            ]
            default_action = "/left_arm_joint_trajectory_position_controller/follow_joint_trajectory"
        elif side == "right":
            self.joint_names = [
                "joint_ra0",
                "joint_ra1",
                "joint_ra2",
                "joint_ra3",
                "joint_ra4",
                "joint_ra5",
                "joint_ra6",
                "joint_ra7",
            ]
            default_action = "/right_arm_joint_trajectory_position_controller/follow_joint_trajectory"
        else:
            raise ValueError("--side must be left or right")
        self.action_name = self.args.action_name or default_action

    def print_help(self) -> None:
        print("")
        print("================ Unix Body Hand-Eye Calibration ================")
        print("1-8 : move joint 1..8 by signed step")
        print("+/- : set positive/negative joint direction")
        print("[/] : halve/double joint step")
        print("p   : print current joints")
        print("0   : hold current arm position")
        print("g   : print latest transforms")
        print("m   : record one sample")
        print("n   : save samples")
        print("c   : calibrate current samples")
        print("x   : remove worst sample and recalibrate")
        print("v   : verify current pose with saved result")
        print("l   : load samples and calibrate")
        print("q   : quit")
        print("===============================================================")
        print("")

    def keyboard_loop(self) -> None:
        tty.setcbreak(sys.stdin.fileno())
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
            self.get_logger().info(f"direction=+, step={self.step_rad:.6f} rad")
        elif key == "-":
            self.direction = -1.0
            self.get_logger().info(f"direction=-, step={self.step_rad:.6f} rad")
        elif key == "[":
            self.step_rad = max(math.radians(0.1), self.step_rad * 0.5)
            self.get_logger().info(f"step={self.step_rad:.6f} rad")
        elif key == "]":
            self.step_rad = min(math.radians(30.0), self.step_rad * 2.0)
            self.get_logger().info(f"step={self.step_rad:.6f} rad")
        elif key == "p":
            self.print_current_joints()
        elif key == "0":
            self.hold_current_position()
        elif key == "g":
            self.print_latest_transforms()
        elif key == "m":
            self.record_sample()
        elif key == "n":
            self.save_samples()
        elif key == "c":
            self.calibrate_current_samples()
        elif key == "x":
            self.remove_worst_sample_and_recalibrate()
        elif key == "v":
            self.verify_current_pose()
        elif key == "l":
            self.load_and_calibrate()
        elif key == "q":
            self.running = False
            rclpy.shutdown()

    def restore_terminal(self) -> None:
        if self.old_terminal_settings is None:
            return
        try:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_terminal_settings)
        except Exception:
            pass

    def joint_state_callback(self, msg: JointState) -> None:
        with self.lock:
            self.joint_state = msg

    def camera_info_callback(self, msg: CameraInfo) -> None:
        self.camera_matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(msg.d, dtype=np.float64).reshape(-1, 1)

    def image_callback(self, msg: Image) -> None:
        if self.camera_matrix is None or self.dist_coeffs is None:
            return
        try:
            gray = image_msg_to_gray(msg)
        except ValueError as exc:
            if not self.warned_image:
                self.get_logger().warn(str(exc))
                self.warned_image = True
            return

        if self.aruco_detector is not None:
            corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray,
                self.aruco_dict,
                parameters=self.aruco_params,
            )
        should_debug_image = self.args.show or self.debug_image_pub is not None
        color = None
        if should_debug_image:
            color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if ids is not None and len(ids) > 0:
                cv2.aruco.drawDetectedMarkers(color, corners, ids)

        if ids is None or len(ids) == 0:
            self.publish_or_show_debug_image(color, msg)
            return

        ids_flat = ids.reshape(-1)
        marker_index = 0
        if self.args.marker_id >= 0:
            matches = np.where(ids_flat == self.args.marker_id)[0]
            if len(matches) == 0:
                return
            marker_index = int(matches[0])

        selected_corners = corners[marker_index]
        try:
            rvec, tvec = estimate_single_marker_pose(
                selected_corners,
                self.args.marker_size,
                self.camera_matrix,
                self.dist_coeffs,
            )
        except RuntimeError as exc:
            self.get_logger().error(str(exc))
            return

        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = tvec

        self.latest_T_camera_aruco = T
        self.latest_aruco_stamp = msg.header.stamp
        self.latest_detection_count += 1

        if should_debug_image:
            if color is None:
                color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.aruco.drawDetectedMarkers(color, [selected_corners], ids[marker_index : marker_index + 1])
            cv2.drawFrameAxes(
                color,
                self.camera_matrix,
                self.dist_coeffs,
                rvec,
                tvec,
                self.args.marker_size * 0.7,
            )
            self.publish_or_show_debug_image(color, msg)

    def publish_or_show_debug_image(self, color: Optional[np.ndarray], source_msg: Image) -> None:
        if color is None:
            return
        if self.debug_image_pub is not None:
            self.debug_image_pub.publish(bgr_to_image_msg(color, source_msg.header.stamp, source_msg.header.frame_id))
        if self.args.show and self.gui_available:
            if not safe_imshow("Unix body hand-eye ArUco", color):
                self.gui_available = False
                self.get_logger().warn("cv2.imshow is unavailable; use --debug-image-topic and view it locally")

    def lookup_T_body_eef(self) -> Optional[np.ndarray]:
        try:
            stamp = Time() if self.args.use_latest_tf or self.latest_aruco_stamp is None else Time.from_msg(self.latest_aruco_stamp)
            tf_msg = self.tf_buffer.lookup_transform(
                self.args.base_frame,
                self.args.eef_frame,
                stamp,
                timeout=Duration(seconds=self.args.tf_timeout),
            )
            return transform_msg_to_T(tf_msg)
        except TransformException as exc:
            self.get_logger().warn(f"TF lookup failed: {self.args.base_frame} <- {self.args.eef_frame}: {exc}")
            return None

    def get_current_joints(self) -> Optional[List[float]]:
        with self.lock:
            msg = self.joint_state
        if msg is None:
            self.get_logger().warn(f"No JointState received from {self.args.joint_states_topic}")
            return None
        joint_map = dict(zip(msg.name, msg.position))
        missing = [name for name in self.joint_names if name not in joint_map]
        if missing:
            self.get_logger().warn(f"Missing joints in JointState: {missing}")
            return None
        return [float(joint_map[name]) for name in self.joint_names]

    def print_current_joints(self) -> None:
        positions = self.get_current_joints()
        if positions is None:
            return
        print(f"{self.args.side} arm joints [rad]:")
        for i, (name, value) in enumerate(zip(self.joint_names, positions), start=1):
            print(f"  {i}: {name}: {value:.6f}")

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
        self.get_logger().info(
            f"joint {joint_index + 1}: {positions[joint_index]:.6f} -> "
            f"{target[joint_index]:.6f} rad"
        )
        self.move_to_joints(target)

    def move_to_joints(self, positions: List[float]) -> None:
        if any(not math.isfinite(value) for value in positions):
            self.get_logger().warn(f"Invalid joint target: {positions}")
            return
        if not self.arm_client.wait_for_server(timeout_sec=0.1):
            self.get_logger().warn(f"Action server is not ready: {self.action_name}")
            return
        with self.lock:
            if self.goal_active:
                self.get_logger().warn("Previous goal still active; wait before sending another key")
                return
            self.goal_active = True

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self.joint_names
        point = JointTrajectoryPoint()
        point.positions = [float(x) for x in positions]
        duration = float(self.args.duration)
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        goal.trajectory.points.append(point)
        goal.goal_time_tolerance.sec = 1
        future = self.arm_client.send_goal_async(goal)
        future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future) -> None:
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Goal rejected or no response from action server")
            with self.lock:
                self.goal_active = False
            return
        self.get_logger().info("Goal accepted")
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.goal_result_callback)

    def goal_result_callback(self, future) -> None:
        try:
            result = future.result().result
            self.get_logger().info(
                f"Goal result: error_code={result.error_code}, error_string={result.error_string}"
            )
        finally:
            with self.lock:
                self.goal_active = False

    def print_latest_transforms(self) -> None:
        if self.latest_T_camera_aruco is None:
            self.get_logger().warn("No ArUco detected yet")
        else:
            print("Latest T_camera_aruco = camera <- aruco")
            print(self.latest_T_camera_aruco)
            print(f"detections: {self.latest_detection_count}")
        T_body_eef = self.lookup_T_body_eef()
        if T_body_eef is not None:
            print(f"Latest T_body_eef = {self.args.base_frame} <- {self.args.eef_frame}")
            print(T_body_eef)

    def verify_current_pose(self) -> None:
        if self.latest_T_camera_aruco is None:
            self.get_logger().warn("No ArUco detected yet; cannot verify")
            return

        T_body_eef = self.lookup_T_body_eef()
        if T_body_eef is None:
            return

        T_body_camera_path = os.path.join(self.args.result_dir, "T_body_camera.txt")
        T_eef_aruco_mean_path = os.path.join(self.args.result_dir, "T_eef_aruco_mean.txt")
        if not os.path.exists(T_body_camera_path):
            self.get_logger().warn(f"Missing calibration result: {T_body_camera_path}")
            return
        if not os.path.exists(T_eef_aruco_mean_path):
            self.get_logger().warn(f"Missing reference marker pose: {T_eef_aruco_mean_path}")
            return

        try:
            T_body_camera = np.loadtxt(T_body_camera_path, dtype=np.float64).reshape(4, 4)
            T_eef_aruco_ref = np.loadtxt(T_eef_aruco_mean_path, dtype=np.float64).reshape(4, 4)
        except ValueError as exc:
            self.get_logger().warn(f"Failed to load verification matrices: {exc}")
            return

        T_eef_aruco_now = inv_T(T_body_eef) @ T_body_camera @ self.latest_T_camera_aruco
        t_error_mm = float(
            np.linalg.norm(T_eef_aruco_now[:3, 3] - T_eef_aruco_ref[:3, 3]) * 1000.0
        )
        r_error_deg = rotation_error_deg(T_eef_aruco_ref[:3, :3], T_eef_aruco_now[:3, :3])

        print("\n========== Current Pose Verification ==========")
        print("T_eef_aruco_now = inv(T_body_eef) @ T_body_camera @ T_camera_aruco")
        print(T_eef_aruco_now)
        print(f"reference: {T_eef_aruco_mean_path}")
        print(f"translation error [mm]: {t_error_mm:.3f}")
        print(f"rotation error [deg]: {r_error_deg:.4f}")
        if t_error_mm <= 10.0 and r_error_deg <= 2.0:
            verdict = "good"
        elif t_error_mm <= 20.0 and r_error_deg <= 5.0:
            verdict = "usable"
        else:
            verdict = "check calibration/data"
        print(f"verdict: {verdict}")

    def record_sample(self) -> None:
        if self.latest_T_camera_aruco is None:
            self.get_logger().warn("No ArUco detected yet; cannot record")
            return
        T_body_eef = self.lookup_T_body_eef()
        if T_body_eef is None:
            return
        self.T_camera_aruco_samples.append(self.latest_T_camera_aruco.copy())
        self.T_body_eef_samples.append(T_body_eef.copy())
        self.sample_stamps.append(float(self.get_clock().now().nanoseconds) * 1e-9)
        self.get_logger().info(f"Recorded sample {len(self.T_camera_aruco_samples)}")
        if self.args.print_samples:
            print("T_camera_aruco:")
            print(self.latest_T_camera_aruco)
            print("T_body_eef:")
            print(T_body_eef)

    def save_samples(self) -> None:
        os.makedirs(os.path.dirname(self.args.data) or ".", exist_ok=True)
        np.savez(
            self.args.data,
            T_camera_aruco=np.asarray(self.T_camera_aruco_samples, dtype=np.float64),
            T_body_eef=np.asarray(self.T_body_eef_samples, dtype=np.float64),
            sample_stamps=np.asarray(self.sample_stamps, dtype=np.float64),
            base_frame=self.args.base_frame,
            eef_frame=self.args.eef_frame,
            camera_frame=self.args.camera_frame,
            image_topic=self.args.image_topic,
            camera_info_topic=self.args.camera_info_topic,
            marker_size_m=float(self.args.marker_size),
            marker_id=int(self.args.marker_id),
            aruco_dict=self.args.aruco_dict,
        )
        self.get_logger().info(f"Saved {len(self.T_camera_aruco_samples)} samples to {os.path.abspath(self.args.data)}")

    def calibrate_current_samples(self) -> None:
        self.run_calibration(
            np.asarray(self.T_camera_aruco_samples, dtype=np.float64),
            np.asarray(self.T_body_eef_samples, dtype=np.float64),
            source="memory",
        )

    def remove_worst_sample_and_recalibrate(self) -> None:
        if len(self.T_camera_aruco_samples) < 5:
            self.get_logger().warn(
                f"Need at least 5 samples before removing one, got {len(self.T_camera_aruco_samples)}"
            )
            return

        T_camera_aruco = np.asarray(self.T_camera_aruco_samples, dtype=np.float64)
        T_body_eef = np.asarray(self.T_body_eef_samples, dtype=np.float64)
        _, T_eef_aruco_list = calibrate_body_camera(
            T_camera_aruco,
            T_body_eef,
            self.args.method,
        )
        stats = verification_stats(T_eef_aruco_list)
        worst_index = int(np.argmax(stats["t_error_m"]))
        worst_t_mm = float(stats["t_error_m"][worst_index] * 1000.0)
        worst_r_deg = float(stats["r_errors_deg"][worst_index])

        del self.T_camera_aruco_samples[worst_index]
        del self.T_body_eef_samples[worst_index]
        if worst_index < len(self.sample_stamps):
            del self.sample_stamps[worst_index]

        self.get_logger().warn(
            f"Removed sample {worst_index}: translation_error={worst_t_mm:.3f} mm, "
            f"rotation_error={worst_r_deg:.4f} deg. Remaining samples={len(self.T_camera_aruco_samples)}"
        )
        self.calibrate_current_samples()

    def load_and_calibrate(self) -> None:
        data = np.load(self.args.data, allow_pickle=True)
        keys = set(data.files)
        if "T_camera_aruco" not in keys or "T_body_eef" not in keys:
            raise KeyError(f"NPZ must contain T_camera_aruco and T_body_eef. Existing keys: {sorted(keys)}")
        self.run_calibration(data["T_camera_aruco"], data["T_body_eef"], source=self.args.data)

    def run_calibration(self, T_camera_aruco, T_body_eef, source: str) -> None:
        T_body_camera, T_eef_aruco_list = calibrate_body_camera(
            T_camera_aruco,
            T_body_eef,
            self.args.method,
        )
        stats = verification_stats(T_eef_aruco_list)
        print("\n========== Calibration Result ==========")
        print("T_body_camera = body_link <- camera_color_optical_frame")
        print(T_body_camera)
        print("\n========== Verification ==========")
        print("T_eef_aruco = inv(T_body_eef) @ T_body_camera @ T_camera_aruco")
        print("translation std xyz [mm]:", np.asarray(stats["translation_std_xyz_mm"]))
        print(f"translation error mean [mm]: {stats['translation_error_mean_mm']:.3f}")
        print(f"translation error max  [mm]: {stats['translation_error_max_mm']:.3f}")
        print(f"rotation error mean [deg]: {stats['rotation_error_mean_deg']:.4f}")
        print(f"rotation error max  [deg]: {stats['rotation_error_max_deg']:.4f}")

        os.makedirs(self.args.result_dir, exist_ok=True)
        np.save(os.path.join(self.args.result_dir, "T_body_camera.npy"), T_body_camera)
        np.savetxt(os.path.join(self.args.result_dir, "T_body_camera.txt"), T_body_camera, fmt="%.10f")
        np.save(os.path.join(self.args.result_dir, "T_eef_aruco_samples.npy"), T_eef_aruco_list)
        np.savetxt(
            os.path.join(self.args.result_dir, "T_eef_aruco_mean.txt"),
            stats["T_eef_aruco_mean"],
            fmt="%.10f",
        )

        with open(os.path.join(self.args.result_dir, "sample_errors.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample", "translation_error_mm", "rotation_error_deg"])
            for i, (te, re) in enumerate(zip(stats["t_error_m"], stats["r_errors_deg"])):
                writer.writerow([i, float(te * 1000.0), float(re)])

        summary = {
            "source": source,
            "sample_count": int(len(T_eef_aruco_list)),
            "method": self.args.method,
            "base_frame": self.args.base_frame,
            "eef_frame": self.args.eef_frame,
            "camera_frame": self.args.camera_frame,
            "translation_std_xyz_mm": stats["translation_std_xyz_mm"],
            "translation_error_mean_mm": stats["translation_error_mean_mm"],
            "translation_error_max_mm": stats["translation_error_max_mm"],
            "rotation_error_mean_deg": stats["rotation_error_mean_deg"],
            "rotation_error_max_deg": stats["rotation_error_max_deg"],
        }
        with open(os.path.join(self.args.result_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        self.get_logger().info(f"Saved calibration results to {os.path.abspath(self.args.result_dir)}")

    def destroy_node(self) -> None:
        self.running = False
        self.restore_terminal()
        if self.args.show:
            cv2.destroyAllWindows()
        super().destroy_node()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UnixAI body camera hand-eye calibration collector/calculator.")
    parser.add_argument("--side", default="left", choices=["left", "right"], help="Arm side for keyboard teleop.")
    parser.add_argument("--joint-states-topic", default="/joint_states", help="JointState topic.")
    parser.add_argument("--action-name", default="", help="Override FollowJointTrajectory action name.")
    parser.add_argument("--step-deg", type=float, default=2.0, help="Initial joint step in degrees.")
    parser.add_argument("--duration", type=float, default=2.0, help="Trajectory duration in seconds.")
    parser.add_argument("--server-timeout", type=float, default=2.0, help="Initial action server wait timeout.")
    parser.add_argument("--image-topic", default="/camera/color/image_raw", help="Orbbec color image topic.")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info", help="Orbbec color camera_info topic.")
    parser.add_argument("--camera-frame", default="camera_color_optical_frame", help="Camera frame for metadata.")
    parser.add_argument("--base-frame", default="body_link", help="Robot body/base frame.")
    parser.add_argument("--eef-frame", default="link_lf", help="End-effector frame. Left default is link_lf.")
    parser.add_argument("--marker-size", type=float, default=0.12, help="ArUco marker side length in meters.")
    parser.add_argument("--marker-id", type=int, default=-1, help="Specific marker ID. -1 uses first detected marker.")
    parser.add_argument("--aruco-dict", default="DICT_7X7_50", help="OpenCV ArUco dictionary name.")
    parser.add_argument("--data", default="./handeye_data/body_handeye_data.npz", help="Output/input NPZ path.")
    parser.add_argument("--result-dir", default="./handeye_result", help="Calibration result directory.")
    parser.add_argument("--method", default="TSAI", choices=["TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"])
    parser.add_argument("--tf-timeout", type=float, default=0.2, help="TF lookup timeout in seconds.")
    parser.add_argument("--use-latest-tf", action="store_true", help="Use latest TF instead of image timestamp.")
    parser.add_argument("--show", action="store_true", help="Show ArUco detection window.")
    parser.add_argument(
        "--debug-image-topic",
        default="",
        help="Publish BGR debug image with detected ArUco instead of relying on a GUI window.",
    )
    parser.add_argument("--print-samples", action="store_true", help="Print matrices when recording samples.")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    rclpy.init()
    node = UnixBodyHandEyeNode(parse_args())
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
