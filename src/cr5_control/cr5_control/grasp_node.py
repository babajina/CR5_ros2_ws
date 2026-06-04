import sys
import os
import time
import termios
import tty
import threading

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import Int32MultiArray, Float64MultiArray, Float64, Bool
from geometry_msgs.msg import PoseStamped

import numpy as np


def quaternion_to_rotation_matrix(q):
    """
    四元数 [x, y, z, w] 转旋转矩阵 R
    """
    x, y, z, w = q

    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        raise ValueError("Invalid quaternion: norm is zero")

    x /= norm
    y /= norm
    z /= norm
    w /= norm

    R = np.array([
        [1 - 2 * (y * y + z * z),     2 * (x * y - z * w),     2 * (x * z + y * w)],
        [    2 * (x * y + z * w), 1 - 2 * (x * x + z * z),     2 * (y * z - x * w)],
        [    2 * (x * z - y * w),     2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)

    return R
def rot_to_matrix(roll, pitch, yaw, degrees=True):
    """
    RPY 欧拉角转旋转矩阵
    默认输入角度制，旋转顺序为 R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    """
    if degrees:
        roll = np.deg2rad(roll)
        pitch = np.deg2rad(pitch)
        yaw = np.deg2rad(yaw)

    cx, sx = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cz, sz = np.cos(yaw), np.sin(yaw)

    Rx = np.array([
        [1, 0, 0],
        [0, cx, -sx],
        [0, sx, cx]
    ], dtype=np.float64)

    Ry = np.array([
        [cy, 0, sy],
        [0, 1, 0],
        [-sy, 0, cy]
    ], dtype=np.float64)

    Rz = np.array([
        [cz, -sz, 0],
        [sz, cz, 0],
        [0, 0, 1]
    ], dtype=np.float64)

    return Rz @ Ry @ Rx
def matrix_to_xyzrpy(T):
    x = T[0, 3] * 1000
    y = T[1, 3] * 1000
    z = T[2, 3] * 1000

    R = T[:3, :3]
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        rx = np.arctan2(R[2, 1], R[2, 2])
        ry = np.arctan2(-R[2, 0], sy)
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        rx = np.arctan2(-R[1, 2], R[1, 1])
        ry = np.arctan2(-R[2, 0], sy)
        rz = 0.0

    return [
        float(x),
        float(y),
        float(z),
        float(np.degrees(rx)),
        float(np.degrees(ry)),
        float(np.degrees(rz)),
    ]
def normalize(v):
    return v / (np.linalg.norm(v) + 1e-12)
def build_eef_pose(z_axis_target, x_axis_target, position):
    """
    构造末端/tool位姿：
    - z轴严格对齐 z_axis_target
    - x轴尽量对齐 x_axis_target
    """

    z_eef = normalize(z_axis_target)

    # 将 x_axis_target 投影到垂直 z_eef 的平面上
    x_proj = x_axis_target - np.dot(x_axis_target, z_eef) * z_eef

    if np.linalg.norm(x_proj) < 1e-6:
        raise ValueError("x_axis_target 与 z_axis_target 接近平行，无法构造稳定坐标系")

    x_eef = normalize(x_proj)

    # 保证 x_eef 与给定 x_axis_target 同向
    if np.dot(x_eef, x_axis_target) < 0:
        x_eef = -x_eef

    # 构造右手系
    y_eef = normalize(np.cross(z_eef, x_eef))
    x_eef = normalize(np.cross(y_eef, z_eef))

    R_eef = np.stack([x_eef, y_eef, z_eef], axis=1)

    T = np.eye(4)
    T[:3, :3] = R_eef
    T[:3, 3] = position

    return T
def rotation_score(R_current, R_candidate):
    """
    分数越大，说明 R_candidate 越接近当前末端/tool姿态
    """
    return np.trace(R_current.T @ R_candidate)
def get_target_eef_pose_from_world_obj(
    T_world_eef,
    T_world_obj,
    T_eef_tool=None,
    position=None,
):
    """
    约束：
    1. tool/eef 的 z 轴对齐物体 ±x 或 ±y
    2. tool/eef 的 x 轴对齐物体 ±z
    3. tool/eef 的 z 轴必须朝下
    4. tool/eef 的 x 轴必须朝前，即世界 +x 方向
    """

    if T_eef_tool is None:
        T_world_control_current = T_world_eef
    else:
        T_world_control_current = T_world_eef @ T_eef_tool

    R_current = T_world_control_current[:3, :3]

    R_obj = T_world_obj[:3, :3]
    obj_x = R_obj[:, 0]
    obj_y = R_obj[:, 1]
    obj_z = R_obj[:, 2]

    if position is None:
        position = T_world_obj[:3, 3] + 0.05 * obj_z

    world_x = np.array([1.0, 0.0, 0.0])
    world_down = np.array([0.0, 0.0, -1.0])

    candidates = []

    z_candidates = [
        ("+obj_x",  obj_x),
        ("-obj_x", -obj_x),
        ("+obj_y",  obj_y),
        ("-obj_y", -obj_y),
    ]

    x_candidates = [
        ("+obj_z",  obj_z),
        ("-obj_z", -obj_z),
    ]

    for z_name, z_target in z_candidates:
        for x_name, x_target in x_candidates:

            try:
                T_world_target = build_eef_pose(
                    z_axis_target=z_target,
                    x_axis_target=x_target,
                    position=position,
                )
            except ValueError:
                continue

            R_target = T_world_target[:3, :3]

            tool_x = R_target[:, 0]
            tool_z = R_target[:, 2]

            # tool z 朝下：与世界 -Z 夹角 < 90°
            if np.dot(tool_z, world_down) < np.cos(np.deg2rad(45.0)):
                continue

            # tool x 朝前：与世界 +X 夹角 < 90°
            if np.dot(tool_x, world_x) <= 0:
                continue

            if T_eef_tool is None:
                T_world_eef_target = T_world_target
                R_score_target = R_target
            else:
                T_world_eef_target = T_world_target @ np.linalg.inv(T_eef_tool)
                R_score_target = R_target

            score = rotation_score(
                R_current,
                R_score_target
            )

            candidates.append(
                (
                    score,
                    f"z={z_name}, x={x_name}",
                    T_world_eef_target,
                    T_world_target,
                )
            )

    if len(candidates) == 0:
        self.get_logger().warn("没有生成有效抓取候选姿态：需要 tool z 朝下，且 tool x 朝世界 +X。")

    candidates.sort(key=lambda x: x[0], reverse=True)

    best_score, best_name, best_T_world_eef, best_T_world_tool = candidates[0]

    return best_T_world_eef, best_name, best_score, candidates

class GraspNode(Node):
    def __init__(self):
        super().__init__('grasp_node')


        self.hand_close = False

        # =========================
        # 状态缓存
        # =========================
        self.robot_mode = None
        self.current_command_id = None
        self.digital_inputs = None
        self.digital_outputs = None

        self.current_pose = None
        self.current_eef_pose = None
        self.current_aruco_pose = None

        self.init_done = False
        self.running = False
        self.place_start = False
        self.deliver_start = False
        self.target_detection_is_processing = False

        self.T_world_obj = None

        theta = np.deg2rad(50)
        self.T_eef_tool = np.eye(4)
        self.T_eef_tool[:3, :3] = np.array([
            [1, 0, 0],
            [0,  np.cos(theta), -np.sin(theta)],
            [0,  np.sin(theta),  np.cos(theta)],
        ])
        self.T_eef_tool[:3, 3] = np.array([0.02, -0.05, 0.16])

        # 终端设置
        self.old_terminal_settings = termios.tcgetattr(sys.stdin)

        # =========================
        # Publishers
        # =========================
        self.cmd_pose_pub = self.create_publisher(
            Float64MultiArray,
            '/cr5/cmd_pose',
            10
        )

        self.cmd_joints_pub = self.create_publisher(
            Float64MultiArray,
            '/cr5/cmd_joints',
            10
        )

        self.speed_l_pub = self.create_publisher(
            Float64,
            '/cr5/set_speed_l',
            10
        )

        self.acc_l_pub = self.create_publisher(
            Float64,
            '/cr5/set_acc_l',
            10
        )

        self.hand_state_pub = self.create_publisher(
            Bool,
            '/hand/hand_close',
            10
        )

        self.cam_state_pub = self.create_publisher(
            Bool,
            '/cam/cam_state',
            10
        )

        self.robot_running = self.create_publisher(
            Bool,
            '/line/arm/status',
            10
        )
        # =========================
        # Subscribers
        # =========================
        self.status_sub = self.create_subscription(
            Int32MultiArray,
            '/cr5/status',
            self.status_callback,
            10
        )

        self.pose_sub = self.create_subscription(
            Float64MultiArray,
            '/cr5/pose',
            self.pose_callback,
            10
        )

        self.obj_sub = self.create_subscription(
            PoseStamped,
            "/foundationpose/local/object_pose",
            self.obj_callback,
            10
        )
        
        self.place_flg = self.create_subscription(
            Bool,
            '/line/place/cmd',
            self.place_callback,
            10
        )

        self.deliver_flg = self.create_subscription(
            Bool,
            '/line/deliver/cmd',
            self.deliver_callback,
            10
        )

        # =========================
        # 初始化
        # =========================
        # topic 发布端启动初期可能还没匹配，稍微延迟初始化
        self.init_timer = self.create_timer(0.5, self.init_check_loop)

        self.robot_running_timmer = self.create_timer(0.5, self.robot_running_pub)

        self.robot_control_timer = self.create_timer(0.1, self.robot_control)
        # =========================
        # 键盘控制开关
        # 后期不需要键盘触发时，直接注释掉这一整段即可
        # =========================
        self.enable_keyboard_control = True
        self.keyboard_thread = threading.Thread(
            target=self.keyboard_loop,
            daemon=True
        )
        self.keyboard_thread.start()

    # ==================================================
    # 初始化
    # ==================================================

    def init_check_loop(self):
        if self.init_done:
            return

        if self.robot_mode is None:
            self.get_logger().warn('Waiting for /cr5/status ...')
            return
        if self.current_eef_pose is None:
            self.get_logger().warn("Waiting for /cr5/pose ...")
            return

        self.set_speed_l(2)
        self.set_acc_l(2)

        self.go_home()

        self.get_logger().info('Robot is ready. Start grasp control.')
        self.init_done = True

    def go_home(self):
        self.move_joints([0, 0, -90, 0, 90, -90])

    def stop_obj_sub(self):
        if self.obj_sub is not None:
            self.destroy_subscription(self.obj_sub)
            self.obj_sub = None
            self.T_world_obj = None
            self.get_logger().info("Object pose subscription stopped")

    def start_obj_sub(self):
        if self.obj_sub is None:
            self.obj_sub = self.create_subscription(
                PoseStamped,
                "/foundationpose/local/object_pose",
                self.obj_callback,
                10
            )
            self.get_logger().info("Object pose subscription started")

    def robot_running_pub(self):
        msg = Bool()
        msg.data = bool(self.running)
        self.robot_running.publish(msg)
    
    def robot_control(self):
        if not self.init_done:
            return
        if self.running:
            return
        if self.place_start and not self.deliver_start and not self.running:
            self.place_start = False
            threading.Thread(
                target=self.place_sequence,
                daemon=True
            ).start()

        elif self.deliver_start and not self.place_start and not self.running:
            self.deliver_start = False
            threading.Thread(
                target=self.deliver_sequence,
                daemon=True
            ).start()
            
    def place_sequence(self):
        self.running = True
        try:
            self.robot_pick()
            time.sleep(2)
            self.robot_place()
        finally:
            self.running = False
    def deliver_sequence(self):
        self.running = True
        try:
            self.robot_pick()
            time.sleep(2)
            self.robot_pass()
        finally:
            self.running = False
    # ==================================================
    # 键盘控制
    # ==================================================
    def keyboard_loop(self):
        """
        键盘控制线程：
        g：执行 robot_pick()
        q：退出程序

        后期如果不需要键盘控制，只需要在 __init__ 中注释掉线程启动部分。
        """
        self.get_logger().info(
            "Keyboard control enabled: press [g] to grasp, [q] to quit."
        )

        try:
            tty.setcbreak(sys.stdin.fileno())

            while rclpy.ok() and self.enable_keyboard_control:
                key = sys.stdin.read(1)

                if key == 'g':
                    self.get_logger().info("Keyboard command: start robot_pick()")
                    try:
                        self.robot_pick()
                    except Exception as e:
                        self.get_logger().error(f"robot_pick failed: {e}")

                elif key == 'h':
                    self.get_logger().info("Keyboard command: start robot_place()")
                    try:
                        self.robot_place()
                    except Exception as e:
                        self.get_logger().error(f"robot_place failed: {e}")

                elif key == 'j':
                    self.get_logger().info("Keyboard command: start robot_pass()")
                    try:
                        self.robot_pass()
                    except Exception as e:
                        self.get_logger().error(f"robot_pass failed: {e}")

                elif key == 'v':
                    self.get_logger().info("Keyboard command: start robot_control_all()")
                    try:
                        self.robot_pick()
                        time.sleep(5)
                        self.robot_place()
                        time.sleep(5)

                        self.robot_pick()
                        time.sleep(5)
                        self.robot_pass()
                    except Exception as e:
                        self.get_logger().error(f"robot_control_all failed: {e}")
                 
        except Exception as e:
            self.get_logger().error(f"Keyboard loop error: {e}")

        finally:
            try:
                termios.tcsetattr(
                    sys.stdin,
                    termios.TCSADRAIN,
                    self.old_terminal_settings
                )
            except Exception:
                pass
    # ==================================================
    # Topic callbacks
    # ==================================================

    def status_callback(self, msg):
        data = list(msg.data)

        if len(data) < 4:
            self.get_logger().warn(f'Invalid status message: {data}')
            return

        self.robot_mode = int(data[0])
        self.current_command_id = int(data[1])
        self.digital_inputs = int(data[2])
        self.digital_outputs = int(data[3])

    def pose_callback(self, msg):
        if len(msg.data) != 6:
            self.get_logger().warn(f'Invalid /cr5/pose length: {len(msg.data)}')
            return

        self.current_pose = [float(v) for v in msg.data]

        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = np.array(self.current_pose[:3], dtype=np.float64) * 0.001
        T[:3, :3] = rot_to_matrix(
            self.current_pose[3],
            self.current_pose[4],
            self.current_pose[5],
            degrees=True
        )

        self.current_eef_pose = T

    def obj_processing_callback(self, msg):
        self.target_detection_is_processing = msg.data

    def obj_callback(self, msg):
        t = msg.pose.position
        q = msg.pose.orientation

        translation = [t.x, t.y, t.z]
        quaternion = [q.x, q.y, q.z, q.w]

        T_camera_obj = np.eye(4, dtype=np.float64)
        T_camera_obj[:3, 3] = np.array(translation, dtype=np.float64)
        T_camera_obj[:3, :3] = quaternion_to_rotation_matrix(quaternion)
        result_path = "./handeye_result/T_world_camera.npy"
        T_world_camera = np.load(result_path)
        self.T_world_obj = T_world_camera @ T_camera_obj
        print("T_camera_obj: ",T_camera_obj)
        print("T_world_obj: ",self.T_world_obj)

    def place_callback(self, msg):
        if self.running is False:
            self.get_logger().info("start place")
            self.place_start = bool(msg.data)


    def deliver_callback(self, msg):
        if self.running is False:
            self.get_logger().info("start deliver")
            self.deliver_start = bool(msg.data)

    # ==================================================
    # 机器人运动
    # ==================================================

    def robot_is_ready(self, log=True):
        if self.robot_mode is None:
            if log:
                self.get_logger().warn('Robot status has not been received yet.')
            return False

        if self.robot_mode == 5:
            return True

        if log:
            self.get_logger().warn(
                f'Robot is not ready, robot_mode={self.robot_mode}'
            )

        return False

    def move_pose(self, pose):
        if len(pose) != 6:
            self.get_logger().warn(f'Invalid pose length: {len(pose)}')
            return

        msg = Float64MultiArray()
        msg.data = [float(v) for v in pose]

        self.cmd_pose_pub.publish(msg)
        self.get_logger().info(f'Move pose: {msg.data}')

    def move_joints(self, joints):
        if len(joints) != 6:
            self.get_logger().warn(f'Invalid joints length: {len(joints)}')
            return

        msg = Float64MultiArray()
        msg.data = [float(v) for v in joints]

        self.cmd_joints_pub.publish(msg)
        self.get_logger().info(f'Move joints: {msg.data}')

    def set_speed_l(self, value):
        msg = Float64()
        msg.data = float(value)
        self.speed_l_pub.publish(msg)
        self.get_logger().info(f'Set SpeedL: {msg.data}')

    def set_acc_l(self, value):
        msg = Float64()
        msg.data = float(value)
        self.acc_l_pub.publish(msg)
        self.get_logger().info(f'Set AccL: {msg.data}')

    def set_hand_close(self, close: bool):
        msg = Bool()
        msg.data = bool(close)
        self.hand_state_pub.publish(msg)

        if close:
            self.get_logger().info("Hand close")
        else:
            self.get_logger().info("Hand open")

    def set_cam_state(self, cam_state: bool):
        msg = Bool()
        msg.data = bool(cam_state)
        self.cam_state_pub.publish(msg)

        if cam_state:
            self.get_logger().info("Cam open")
        else:
            self.get_logger().info("Cam close")
    # ==================================================
    # 抓取
    # ==================================================
    def wait_until_pose_reached(
        self,
        target_pose,
        pos_tol=2.0,     # mm
        rot_tol=2.0,     # degree
        timeout=20.0,
    ):
        """
        等待机械臂运动到目标位姿。

        target_pose:
            [x,y,z,rx,ry,rz]
            单位 mm / degree
        """

        start_time = time.time()

        while rclpy.ok():

            if self.current_pose is None:
                time.sleep(0.02)
                continue

            current = self.current_pose

            # 位置误差
            pos_err = np.linalg.norm(
                np.array(current[:3]) -
                np.array(target_pose[:3])
            )

            # 欧拉角误差
            rot_err = np.linalg.norm(
                np.array(current[3:]) -
                np.array(target_pose[3:])
            )

            # 到位
            if pos_err < pos_tol and rot_err < rot_tol:

                self.get_logger().info(
                    f'Pose reached. '
                    f'pos_err={pos_err:.2f} mm, '
                    f'rot_err={rot_err:.2f} deg'
                )

                return True

            # 超时
            if time.time() - start_time > timeout:

                self.get_logger().warn(
                    f'Wait pose timeout. '
                    f'pos_err={pos_err:.2f} mm, '
                    f'rot_err={rot_err:.2f} deg'
                )

                return False

            time.sleep(0.02)

    def wait_T_world_obj(
        self,
        timeout=60.0,
    ):
        """
        等待机械臂运动到目标位姿。

        target_pose:
            [x,y,z,rx,ry,rz]
            单位 mm / degree
        """

        start_time = time.time()

        while rclpy.ok():

            if self.T_world_obj is None:
                time.sleep(0.02)
                continue
            else:
                return True
            # 超时
            if time.time() - start_time > timeout:
                self.get_logger().warn(
                    f'Wait object pose timeout.')
                return False

            time.sleep(0.02)

    def robot_pick(self): #抓取物体并抬起
        if self.current_eef_pose is None:
            self.get_logger().warn("current_eef_pose is None")
            return

        # self.T_world_obj = np.array([
        #     [-0.10358290,  0.12344618,  0.98693040,  0.56962309],
        #     [-0.99278113,  0.04749133, -0.11013722,  0.04635631],
        #     [-0.06046666, -0.99121421,  0.11763575,  0.10937028],
        #     [ 0.0,         0.0,         0.0,         1.0       ],
        # ], dtype=np.float64)
        self.set_cam_state(True)
        self.start_obj_sub()
        self.wait_T_world_obj(timeout = 60)

        T_world_eef = self.current_eef_pose
        T_world_obj = self.T_world_obj

        self.set_cam_state(False)
        self.stop_obj_sub()# 关闭接收
        # =========================
        # 生成抓取姿态
        # =========================
        T_grasp, align_name, score, candidates = get_target_eef_pose_from_world_obj(
            T_world_eef,
            T_world_obj,
            T_eef_tool=self.T_eef_tool
        )
        print('T_grasp: ',T_grasp)
        print('T_world_eef: ',T_world_eef)
        self.get_logger().info(f"Selected grasp alignment: {align_name}, score={score:.4f}")

        # =========================
        # 生成预抓取姿态和抬起姿态
        # ==========================
        T_pre_grasp1 = T_grasp.copy()
        T_pre_grasp1[:3, :3] = T_world_eef[:3, :3]
        T_pre_grasp1[:3, 3] += np.array([0, 0, 0.20])#移动到上方

        T_pre_grasp2 = T_grasp.copy()
        T_tool = T_pre_grasp2 @ self.T_eef_tool
        tool_z_world = T_tool[:3, 2]
        T_pre_grasp2[:3, 3] -= 0.20 * tool_z_world#调整姿态

        # T_grasp[:3, 3] += np.array([0, 0, 0.05])
        # =========================
        # 转成机械臂指令格式
        # =========================
        pre_grasp_pose1 = matrix_to_xyzrpy(T_pre_grasp1)
        pre_grasp_pose2 = matrix_to_xyzrpy(T_pre_grasp2)
        grasp_pose = matrix_to_xyzrpy(T_grasp)
        # =========================
        # 执行流程：
        # 预抓取 -> 抓取 -> 闭合夹爪 -> 抬起
        # =========================
        self.set_hand_close(False)
        time.sleep(0.5)

        self.move_pose(pre_grasp_pose1)
        self.wait_until_pose_reached(
            pre_grasp_pose1,
            pos_tol=3.0,
            rot_tol=3.0,
        )
        time.sleep(0.5)

        self.move_pose(pre_grasp_pose2)
        self.wait_until_pose_reached(
            pre_grasp_pose2,
            pos_tol=3.0,
            rot_tol=3.0,
        )
        time.sleep(0.5)

        self.move_pose(grasp_pose)
        self.wait_until_pose_reached(
            grasp_pose,
            pos_tol=2.0,
            rot_tol=2.0,
        )
        time.sleep(0.5)

        self.set_hand_close(True)
        time.sleep(0.5)

        self.move_pose(pre_grasp_pose2)
        self.wait_until_pose_reached(
            pre_grasp_pose2,
            pos_tol=3.0,
            rot_tol=3.0,
        )
        time.sleep(0.5)

        self.get_logger().info("Grasp-place sequence finished.")
    
    def robot_place(self): 
        pre_pick_pose = [417, -435, 600, 135, 0, 0]
        pick_pose = [417, -435, 270, 135, 0, 0]
        self.move_pose(pre_pick_pose)# 移动到放置位置上方
        self.wait_until_pose_reached(
            pre_pick_pose,
            pos_tol=2.0,
            rot_tol=2.0,
        )
        time.sleep(0.5)

        self.move_pose(pick_pose)
        self.wait_until_pose_reached(# 移动到放置位置
            pick_pose,
            pos_tol=2.0,
            rot_tol=2.0,
        )

        self.set_hand_close(False)# 放置
        time.sleep(0.5)

        self.move_pose(pre_pick_pose)# 返回预放置位置
        self.wait_until_pose_reached(
            pre_pick_pose,
            pos_tol=2.0,
            rot_tol=2.0,
        )
        time.sleep(0.5)
        self.go_home()
        time.sleep(5)

    def robot_pass(self):
        pre_pass_pose = [500, 100, 500, 135, 0, 0]
        pass_pose = [650, 100, 250, 135, 0, 0]
        self.move_pose(pre_pass_pose)# 移动到放置位置上方
        self.wait_until_pose_reached(
            pre_pass_pose,
            pos_tol=2.0,
            rot_tol=2.0,
        )
        time.sleep(0.5)

        self.move_pose(pass_pose)
        self.wait_until_pose_reached(# 移动到放置位置
            pass_pose,
            pos_tol=2.0,
            rot_tol=2.0,
        )

        self.set_hand_close(False)# 放置
        time.sleep(0.5)

        self.move_pose(pre_pass_pose)# 返回预放置位置
        self.wait_until_pose_reached(
            pre_pass_pose,
            pos_tol=2.0,
            rot_tol=2.0,
        )
        time.sleep(0.5)
        self.go_home()
        time.sleep(5)
    # ==================================================
    # 退出清理
    # ==================================================

    def destroy_node(self):
        self.running = False

        try:
            termios.tcsetattr(
                sys.stdin,
                termios.TCSADRAIN,
                self.old_terminal_settings
            )
        except Exception:
            pass

        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)

    node = GraspNode()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
if __name__ == '__main__':
    main()