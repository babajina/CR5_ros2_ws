import numpy as np

import rclpy
from rclpy.node import Node

from std_msgs.msg import Bool
from geometry_msgs.msg import PoseStamped

from cam_control.realsense import RealSense, ArucoTracker

def rotation_matrix_to_quaternion(R):
    """
    旋转矩阵转四元数，返回 [x, y, z, w]
    """
    trace = np.trace(R)

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

    return [float(x), float(y), float(z), float(w)]


class ArucoTopicNode(Node):
    def __init__(self):
        super().__init__("aruco_topic_node")

        self.declare_parameter("serial", "")
        self.declare_parameter("marker_size", 0.12)
        self.declare_parameter("show", True)
        self.declare_parameter("publish_rate", 30.0)
        self.declare_parameter("frame_id", "camera_color_optical_frame")

        serial = self.get_parameter("serial").value
        marker_size = self.get_parameter("marker_size").value
        self.show = self.get_parameter("show").value
        publish_rate = self.get_parameter("publish_rate").value
        self.frame_id = self.get_parameter("frame_id").value

        cams = RealSense.list_cameras()
        if len(cams) == 0:
            raise RuntimeError("未检测到 RealSense 相机")

        if serial == "":
            serial = cams[0]["serial"]

        self.get_logger().info(f"使用 RealSense: {serial}")

        self.cam = RealSense(serial=serial)
        self.cam.start()

        self.tracker = ArucoTracker(
            cam=self.cam,
            marker_size=marker_size,
        )

        self.pose_pub = self.create_publisher(
            PoseStamped,
            "/cam/aruco_pose",
            10
        )

        self.detected_pub = self.create_publisher(
            Bool,
            "/cam/aruco_detected",
            10
        )

        timer_period = 1.0 / publish_rate
        self.timer = self.create_timer(timer_period, self.update_and_publish)

        self.get_logger().info("Aruco topic publisher ready:")
        self.get_logger().info("  /cam/aruco_pose")
        self.get_logger().info("  /cam/aruco_detected")

    def update_and_publish(self):
        try:
            # 更新 ArUco 检测
            self.tracker.update(show=self.show)

            # 获取稳定后的 ArUco 位姿
            T = self.tracker.get_pose()

            detected_msg = Bool()

            if T is None:
                detected_msg.data = False
                self.detected_pub.publish(detected_msg)
                return

            detected_msg.data = True
            self.detected_pub.publish(detected_msg)

            R = T[:3, :3]
            t = T[:3, 3]
            q = rotation_matrix_to_quaternion(R)

            pose_msg = PoseStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.header.frame_id = self.frame_id

            pose_msg.pose.position.x = float(t[0])
            pose_msg.pose.position.y = float(t[1])
            pose_msg.pose.position.z = float(t[2])

            pose_msg.pose.orientation.x = float(q[0])
            pose_msg.pose.orientation.y = float(q[1])
            pose_msg.pose.orientation.z = float(q[2])
            pose_msg.pose.orientation.w = float(q[3])

            self.pose_pub.publish(pose_msg)

        except Exception as e:
            self.get_logger().warn(f"Aruco update/publish failed: {e}")

    def destroy_node(self):
        try:
            self.cam.stop()
        except Exception:
            pass

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = ArucoTopicNode()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()