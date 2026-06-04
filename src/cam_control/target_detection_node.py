import numpy as np
import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64MultiArray, Bool
from geometry_msgs.msg import PoseStamped

from realsense import RealSense
from FastSAM.segment_object import segment_object
from pcd_utils import *

import cv2


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def rotation_matrix_to_quaternion(R):
    """
    旋转矩阵转四元数，返回 [x, y, z, w]
    """
    q = np.empty(4)

    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        q[3] = 0.25 / s
        q[0] = (R[2, 1] - R[1, 2]) * s
        q[1] = (R[0, 2] - R[2, 0]) * s
        q[2] = (R[1, 0] - R[0, 1]) * s
    else:
        i = np.argmax(np.diag(R))
        if i == 0:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q[3] = (R[2, 1] - R[1, 2]) / s
            q[0] = 0.25 * s
            q[1] = (R[0, 1] + R[1, 0]) / s
            q[2] = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q[3] = (R[0, 2] - R[2, 0]) / s
            q[0] = (R[0, 1] + R[1, 0]) / s
            q[1] = 0.25 * s
            q[2] = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q[3] = (R[1, 0] - R[0, 1]) / s
            q[0] = (R[0, 2] + R[2, 0]) / s
            q[1] = (R[1, 2] + R[2, 1]) / s
            q[2] = 0.25 * s

    q = q / np.linalg.norm(q)
    return q

def draw_pose_axis(img, T_cam_obj, K, dist=None, axis_len=0.05):
    """
    在图像上绘制物体坐标系

    img: OpenCV BGR图像
    T_cam_obj: 4x4, 物体坐标系到相机坐标系
    K: 3x3 相机内参
    dist: 畸变参数，没有可传 None
    axis_len: 坐标轴长度，单位 m
    """

    if dist is None:
        dist = np.zeros((5, 1), dtype=np.float64)

    R = T_cam_obj[:3, :3]
    t = T_cam_obj[:3, 3].reshape(3, 1)

    rvec, _ = cv2.Rodrigues(R)

    # 物体坐标系下的原点和 xyz 轴端点
    axis_3d = np.array([
        [0, 0, 0],
        [axis_len, 0, 0],
        [0, axis_len, 0],
        [0, 0, axis_len],
    ], dtype=np.float32)

    pts_2d, _ = cv2.projectPoints(
        axis_3d,
        rvec,
        t,
        K,
        dist
    )

    pts_2d = pts_2d.reshape(-1, 2).astype(int)

    o = tuple(pts_2d[0])
    x = tuple(pts_2d[1])
    y = tuple(pts_2d[2])
    z = tuple(pts_2d[3])

    # OpenCV 是 BGR
    cv2.line(img, o, x, (0, 0, 255), 3)   # X: 红色
    cv2.line(img, o, y, (0, 255, 0), 3)   # Y: 绿色
    cv2.line(img, o, z, (255, 0, 0), 3)   # Z: 蓝色

    cv2.putText(img, "X", x, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(img, "Y", y, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(img, "Z", z, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    return img


class TargetDetectionNode(Node):
    def __init__(self):
        super().__init__("target_detection_node")

        self.declare_parameter("serial", "")
        self.declare_parameter("stl_path", "./src/cam_control/CAD_models/cup.STL")
        self.declare_parameter("model_path", "./src/cam_control/FastSAM/weights/FastSAM_X.pt")
        self.declare_parameter("voxel_size", 0.005)
        self.declare_parameter("timer_period", 1.0)

        serial = self.get_parameter("serial").value
        self.stl_path = self.get_parameter("stl_path").value
        self.model_path = self.get_parameter("model_path").value
        self.voxel_size = self.get_parameter("voxel_size").value
        timer_period = self.get_parameter("timer_period").value

        cams = RealSense.list_cameras()
        if len(cams) == 0:
            raise RuntimeError("未检测到 RealSense 相机")

        if serial == "":
            serial = cams[0]["serial"]

        self.get_logger().info(f"使用 RealSense: {serial}")

        self.cam = RealSense(
            serial=serial,
            depth_resolution=(640, 480),
            color_resolution=(1280, 720),
            fps=30,
            depth_hole_filling=False,
        )
        self.cam.start()

        # 预热相机
        for _ in range(30):
            self.cam.get_frame()

        # 发布 4x4 矩阵
        self.T_pub = self.create_publisher(
            PoseStamped,
            "/target/T_cam_obj",
            10
        )
        self.processing_pub = self.create_publisher(
            Bool,
            "/target/is_processing",
            10
        )
        self.is_processing = False

        self.timer = self.create_timer(timer_period, self.detect_and_publish)

    def publish_processing_state(self, state: bool):
        msg = Bool()
        msg.data = state
        self.processing_pub.publish(msg)


    def detect_and_publish(self):

        # 如果上一帧还没结束，直接跳过
        if self.is_processing:
            self.get_logger().warn("上一帧仍在计算，跳过当前帧")
            return

        self.is_processing = True
        self.publish_processing_state(True)
        try:
            self.get_logger().info("开始目标检测...")

            color_img, _ = self.cam.get_color_frame()
            color, depth, _ = self.cam.get_frame()

            # 1. FastSAM 分割
            color_mask = segment_object(
                color_image=color_img,
                model_path=self.model_path,
                save_mask=False
            )

            if color_mask is None:
                self.get_logger().warn("未检测到目标 mask")
                return

            # 2. mask 转 depth mask
            depth_mask = self.cam.color_mask2depth_mask(
                color_mask,
                depth,
                depth_scale=1.0,
                depth_trunc=np.inf
            )

            depth_mask = depth_mask > 0

            # 3. 点云生成
            pcd = self.cam.frames_to_pointcloud(
                color=color,
                depth=depth,
                mask=depth_mask,
                bound=None,
                npoints=16384,
                min_depth=0.1,
                max_depth=2.0,
            )

            pcd_points = _to_numpy(pcd["pos"])

            if pcd_points.shape[0] < 100:
                self.get_logger().warn("目标点云过少")
                return

            # 4. ICP
            T_cam_cup, reg = estimate_pose_by_icp(
                target_points=pcd_points,
                stl_path=self.stl_path,
                voxel_size=self.voxel_size,
                init_T=None,
                visualize=False
            )

            if reg.fitness <= 0.0:
                self.get_logger().warn("ICP 配准失败")
                return

            # 5. 发布
            R = T_cam_cup[:3, :3]
            t = T_cam_cup[:3, 3]

            q = rotation_matrix_to_quaternion(R)

            msg = PoseStamped()

            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "target_detection"

            # position
            msg.pose.position.x = float(t[0])
            msg.pose.position.y = float(t[1])
            msg.pose.position.z = float(t[2])

            # quaternion
            msg.pose.orientation.x = float(q[0])
            msg.pose.orientation.y = float(q[1])
            msg.pose.orientation.z = float(q[2])
            msg.pose.orientation.w = float(q[3])

            self.T_pub.publish(msg)

            self.get_logger().info(
                f"检测完成 fitness={reg.fitness:.4f}"
            )

            img_result = cv2.imread('./output/result.jpg')

            if img_result is not None:
                # 注意：这里需要使用和 img_result 对应分辨率的彩色相机内参
                K = self.cam.get_color_intrinsics()

                img_result = draw_pose_axis(
                    img_result,
                    T_cam_cup,
                    K,
                    dist=None,
                    axis_len=0.05
                )

                cv2.imshow("FastSAM Result", img_result)
                cv2.waitKey(1)
            else:
                print("读取结果图失败")

        except Exception as e:
            self.get_logger().error(f"目标检测失败: {str(e)}")

        finally:
            self.is_processing = False
            self.publish_processing_state(False)

    def destroy_node(self):
        self.cam.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = TargetDetectionNode()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()