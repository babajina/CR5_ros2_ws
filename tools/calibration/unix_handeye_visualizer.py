#!/usr/bin/env python3
"""
Visual checker for UnixAI body-mounted camera hand-eye calibration.

It detects the ArUco marker in the camera image, loads the saved hand-eye
calibration result, compares the camera-derived marker pose against the
FK-derived marker pose, and overlays the result on the image.

Default frames:
  camera frame : camera_color_optical_frame
  base frame   : body_link
  EEF frame    : link_lf

Keyboard in image window:
  q or ESC : quit
  s        : print current matrices
"""

import argparse
import math
import os
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener


def inv_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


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


def image_msg_to_bgr(msg: Image) -> np.ndarray:
    encoding = msg.encoding.lower()
    data = np.frombuffer(msg.data, dtype=np.uint8)

    if encoding in ("mono8", "8uc1"):
        gray = data.reshape((msg.height, msg.step))[:, : msg.width].copy()
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if encoding == "bgr8":
        image = data.reshape((msg.height, msg.step))[:, : msg.width * 3]
        return image.reshape((msg.height, msg.width, 3)).copy()

    if encoding == "rgb8":
        image = data.reshape((msg.height, msg.step))[:, : msg.width * 3]
        image = image.reshape((msg.height, msg.width, 3))
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if encoding == "bgra8":
        image = data.reshape((msg.height, msg.step))[:, : msg.width * 4]
        image = image.reshape((msg.height, msg.width, 4))
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if encoding == "rgba8":
        image = data.reshape((msg.height, msg.step))[:, : msg.width * 4]
        image = image.reshape((msg.height, msg.width, 4))
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)

    if encoding in ("yuyv", "yuyv422", "yuv422_yuy2"):
        image = data.reshape((msg.height, msg.step))[:, : msg.width * 2]
        image = image.reshape((msg.height, msg.width, 2))
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUY2)

    if encoding in ("jpeg", "jpg", "mjpeg"):
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"failed to decode {msg.encoding} image")
        return image

    raise ValueError(f"unsupported image encoding: {msg.encoding}")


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


def put_line(image: np.ndarray, text: str, y: int, color=(255, 255, 255)) -> None:
    cv2.putText(
        image,
        text,
        (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        1,
        cv2.LINE_AA,
    )


class HandEyeVisualizer(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("unix_handeye_visualizer")
        self.args = args
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
        self.last_T_camera_aruco: Optional[np.ndarray] = None
        self.last_T_body_aruco_camera: Optional[np.ndarray] = None
        self.last_T_body_aruco_fk: Optional[np.ndarray] = None
        self.last_marker_id: Optional[int] = None
        self.warned_image = False
        self.running = True

        self.T_body_camera = self.load_matrix("T_body_camera.txt")
        self.T_eef_aruco_ref = self.load_matrix("T_eef_aruco_mean.txt")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            args.camera_info_topic,
            self.camera_info_callback,
            10,
        )
        self.image_sub = self.create_subscription(Image, args.image_topic, self.image_callback, 10)

        self.aruco_dict = aruco_dictionary(args.aruco_dict)
        self.aruco_params = aruco_detector_parameters()
        self.aruco_detector = (
            cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
            if hasattr(cv2.aruco, "ArucoDetector")
            else None
        )

        self.get_logger().info(f"Loaded result_dir={os.path.abspath(args.result_dir)}")
        self.get_logger().info(f"image_topic={args.image_topic}")
        self.get_logger().info(f"camera_info_topic={args.camera_info_topic}")
        self.get_logger().info(f"TF: {args.base_frame} <- {args.eef_frame}")
        self.get_logger().info("OpenCV window keys: q/ESC quit, s print matrices")

    def load_matrix(self, filename: str) -> np.ndarray:
        path = os.path.join(self.args.result_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}")
        return np.loadtxt(path, dtype=np.float64).reshape(4, 4)

    def camera_info_callback(self, msg: CameraInfo) -> None:
        self.camera_matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(msg.d, dtype=np.float64).reshape(-1, 1)

    def lookup_T_body_eef(self, stamp_msg) -> Optional[np.ndarray]:
        try:
            stamp = Time() if self.args.use_latest_tf else Time.from_msg(stamp_msg)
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

    def detect_marker(self, bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[int], Optional[np.ndarray], Optional[np.ndarray]]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.aruco_detector is not None:
            corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray,
                self.aruco_dict,
                parameters=self.aruco_params,
            )
        if ids is None or len(ids) == 0:
            return None, None, None, None

        ids_flat = ids.reshape(-1)
        marker_index = 0
        if self.args.marker_id >= 0:
            matches = np.where(ids_flat == self.args.marker_id)[0]
            if len(matches) == 0:
                return corners, None, None, None
            marker_index = int(matches[0])

        selected_corners = [corners[marker_index]]
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            selected_corners,
            self.args.marker_size,
            self.camera_matrix,
            self.dist_coeffs,
        )
        R, _ = cv2.Rodrigues(rvecs[0][0])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = tvecs[0][0]
        return selected_corners, int(ids_flat[marker_index]), rvecs[0][0], tvecs[0][0], T

    def image_callback(self, msg: Image) -> None:
        if self.camera_matrix is None or self.dist_coeffs is None:
            return
        try:
            bgr = image_msg_to_bgr(msg)
        except ValueError as exc:
            if not self.warned_image:
                self.get_logger().warn(str(exc))
                self.warned_image = True
            return

        detection = self.detect_marker(bgr)
        overlay_y = 26
        put_line(bgr, "Unix hand-eye visualizer", overlay_y, (255, 255, 255))
        overlay_y += 24

        if len(detection) == 5 and detection[1] is not None:
            selected_corners, marker_id, rvec, tvec, T_camera_aruco = detection
            T_body_eef = self.lookup_T_body_eef(msg.header.stamp)
            cv2.aruco.drawDetectedMarkers(bgr, selected_corners, np.asarray([[marker_id]], dtype=np.int32))
            cv2.drawFrameAxes(
                bgr,
                self.camera_matrix,
                self.dist_coeffs,
                rvec,
                tvec,
                self.args.marker_size * 0.7,
            )
            put_line(bgr, f"marker id: {marker_id}", overlay_y, (0, 255, 255))
            overlay_y += 24
            put_line(
                bgr,
                "camera<-aruco xyz [m]: "
                f"{T_camera_aruco[0,3]:+.3f} {T_camera_aruco[1,3]:+.3f} {T_camera_aruco[2,3]:+.3f}",
                overlay_y,
                (0, 255, 255),
            )
            overlay_y += 24

            if T_body_eef is not None:
                T_body_aruco_camera = self.T_body_camera @ T_camera_aruco
                T_body_aruco_fk = T_body_eef @ self.T_eef_aruco_ref
                t_error_mm = float(
                    np.linalg.norm(T_body_aruco_camera[:3, 3] - T_body_aruco_fk[:3, 3]) * 1000.0
                )
                r_error_deg = rotation_error_deg(
                    T_body_aruco_fk[:3, :3],
                    T_body_aruco_camera[:3, :3],
                )
                if t_error_mm <= 10.0 and r_error_deg <= 2.0:
                    verdict = "GOOD"
                    color = (0, 220, 0)
                elif t_error_mm <= 20.0 and r_error_deg <= 5.0:
                    verdict = "USABLE"
                    color = (0, 200, 255)
                else:
                    verdict = "CHECK"
                    color = (0, 0, 255)

                put_line(
                    bgr,
                    "body<-aruco camera xyz [m]: "
                    f"{T_body_aruco_camera[0,3]:+.3f} {T_body_aruco_camera[1,3]:+.3f} {T_body_aruco_camera[2,3]:+.3f}",
                    overlay_y,
                    (255, 255, 255),
                )
                overlay_y += 24
                put_line(
                    bgr,
                    "body<-aruco FK xyz [m]:     "
                    f"{T_body_aruco_fk[0,3]:+.3f} {T_body_aruco_fk[1,3]:+.3f} {T_body_aruco_fk[2,3]:+.3f}",
                    overlay_y,
                    (255, 255, 255),
                )
                overlay_y += 24
                put_line(
                    bgr,
                    f"error: {t_error_mm:.1f} mm, {r_error_deg:.2f} deg  {verdict}",
                    overlay_y,
                    color,
                )

                self.last_T_camera_aruco = T_camera_aruco
                self.last_T_body_aruco_camera = T_body_aruco_camera
                self.last_T_body_aruco_fk = T_body_aruco_fk
                self.last_marker_id = marker_id
        else:
            put_line(bgr, "marker: not detected", overlay_y, (0, 0, 255))

        cv2.imshow("Unix hand-eye visualizer", bgr)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            self.running = False
            rclpy.shutdown()
        elif key == ord("s"):
            self.print_current_matrices()

    def print_current_matrices(self) -> None:
        print("\n========== Visualizer Snapshot ==========")
        print(f"marker id: {self.last_marker_id}")
        if self.last_T_camera_aruco is not None:
            print("T_camera_aruco:")
            print(self.last_T_camera_aruco)
        if self.last_T_body_aruco_camera is not None:
            print("T_body_aruco_from_camera:")
            print(self.last_T_body_aruco_camera)
        if self.last_T_body_aruco_fk is not None:
            print("T_body_aruco_from_fk:")
            print(self.last_T_body_aruco_fk)

    def destroy_node(self) -> None:
        cv2.destroyAllWindows()
        super().destroy_node()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize UnixAI body camera hand-eye calibration.")
    parser.add_argument("--image-topic", default="/camera/color/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    parser.add_argument("--base-frame", default="body_link")
    parser.add_argument("--eef-frame", default="link_lf")
    parser.add_argument("--marker-size", type=float, default=0.12)
    parser.add_argument("--marker-id", type=int, default=-1)
    parser.add_argument("--aruco-dict", default="DICT_7X7_50")
    parser.add_argument("--result-dir", default="./handeye_result")
    parser.add_argument("--tf-timeout", type=float, default=0.2)
    parser.add_argument("--use-latest-tf", action="store_true")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    rclpy.init()
    node = HandEyeVisualizer(parse_args())
    try:
        while rclpy.ok() and node.running:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
