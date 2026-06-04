#!/usr/bin/env python3
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Header, Bool

from realsense import RealSense


class RealSenseNode(Node):
    def __init__(self):
        super().__init__("realsense_node")

        # =========================
        # 参数
        # =========================
        self.declare_parameter("serial", "")
        self.declare_parameter("fps", 30)
        self.declare_parameter("timer_period", 1.0 / 30.0)

        serial = self.get_parameter("serial").value
        fps = int(self.get_parameter("fps").value)
        timer_period = float(self.get_parameter("timer_period").value)

        # =========================
        # 相机初始化
        # =========================
        cams = RealSense.list_cameras()

        if len(cams) == 0:
            raise RuntimeError("未检测到 RealSense 相机")

        if serial == "":
            serial = cams[0]["serial"]

        self.get_logger().info(f"使用 RealSense: {serial}")

        self.cam = RealSense(
            serial=serial,
            depth_resolution=(640, 480),
            color_resolution=(640, 480),
            fps=fps,
            depth_hole_filling=False,
        )

        self.cam.start()

        # 预热相机
        for _ in range(30):
            self.cam.get_frame()

        # =========================
        # 发布开关
        # =========================
        self.cam_enabled = False

        # =========================
        # Publishers
        # =========================
        self.color_pub = self.create_publisher(
            Image,
            "/cam/color/image_raw",
            5
        )

        self.depth_pub = self.create_publisher(
            Image,
            "/cam/depth/image_raw",
            5
        )

        self.info_pub = self.create_publisher(
            CameraInfo,
            "/cam/color/camera_info",
            5
        )
        # =========================
        # Subscribers
        # =========================
        self.cam_state_sub = self.create_subscription(
            Bool,
            "/cam/cam_state",
            self.cam_state_callback,
            10
        )

        # =========================
        # Timer
        # =========================
        self.timer = self.create_timer(
            timer_period,
            self.publish_frames
        )

    # ==================================================
    # cam_state callback
    # ==================================================

    def cam_state_callback(self, msg):
        self.cam_enabled = bool(msg.data)

        if self.cam_enabled:
            self.get_logger().info("Camera publish enabled")
        else:
            self.get_logger().info("Camera publish disabled")

    # ==================================================
    # numpy -> ROS Image
    # ==================================================

    def numpy_to_image_msg(self, image, encoding, frame_id):
        """
        image:
            color: H x W x 3, uint8
            depth: H x W, uint16 或 float32
        """

        msg = Image()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id

        msg.height = image.shape[0]
        msg.width = image.shape[1]

        msg.encoding = encoding
        msg.is_bigendian = False

        if image.ndim == 3:
            msg.step = (
                image.shape[1]
                * image.shape[2]
                * image.dtype.itemsize
            )
        else:
            msg.step = (
                image.shape[1]
                * image.dtype.itemsize
            )

        msg.data = image.tobytes()

        return msg

    # ==================================================
    # CameraInfo
    # ==================================================

    def make_camera_info_msg(
        self,
        K,
        width,
        height,
        frame_id
    ):
        msg = CameraInfo()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id

        msg.width = width
        msg.height = height

        msg.k = [
            float(K[0, 0]), float(K[0, 1]), float(K[0, 2]),
            float(K[1, 0]), float(K[1, 1]), float(K[1, 2]),
            float(K[2, 0]), float(K[2, 1]), float(K[2, 2]),
        ]

        msg.distortion_model = "plumb_bob"

        msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]

        msg.r = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ]

        msg.p = [
            float(K[0, 0]), 0.0, float(K[0, 2]), 0.0,
            0.0, float(K[1, 1]), float(K[1, 2]), 0.0,
            0.0, 0.0, 1.0, 0.0,
        ]

        return msg

    # ==================================================
    # 发布图像
    # ==================================================

    def publish_frames(self):

        # 相机关闭时不发布
        if not self.cam_enabled:
            return

        try:
            color, depth, _ = self.cam.get_frame()

            if color is None or depth is None:
                self.get_logger().warn("未获取到 color/depth")
                return

            color = np.asarray(color)

            # 保证 rgb8
            if color.dtype != np.uint8:
                color = color.astype(np.uint8)

            # 如果 RealSense 返回 BGR，则取消注释
            # color = color[..., ::-1].copy()

            # 深度转 uint16(mm)
            if depth.dtype in [np.float32, np.float64]:

                depth_mm = np.clip(
                    depth * 1000.0,
                    0,
                    65535
                ).astype(np.uint16)

            else:
                depth_mm = depth.astype(np.uint16)

            frame_id = "camera_depth_optical_frame"

            # =========================
            # Image msgs
            # =========================
            color_msg = self.numpy_to_image_msg(
                color,
                encoding="rgb8",
                frame_id=frame_id
            )

            depth_msg = self.numpy_to_image_msg(
                depth_mm,
                encoding="16UC1",
                frame_id=frame_id
            )

            # =========================
            # CameraInfo
            # =========================
            K = self.cam.get_color_intrinsics()

            K = np.asarray(
                K,
                dtype=np.float64
            ).reshape(3, 3)

            camera_info_msg = self.make_camera_info_msg(
                K=K,
                width=color.shape[1],
                height=color.shape[0],
                frame_id=frame_id
            )

            # =========================
            # 发布
            # =========================
            self.color_pub.publish(color_msg)

            self.depth_pub.publish(depth_msg)

            self.info_pub.publish(camera_info_msg)

        except Exception as e:
            self.get_logger().error(
                f"发布 RealSense 数据失败: {str(e)}"
            )

    # ==================================================
    # 退出
    # ==================================================

    def destroy_node(self):
        self.cam.stop()
        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = RealSenseNode()

    try:
        rclpy.spin(node)

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()