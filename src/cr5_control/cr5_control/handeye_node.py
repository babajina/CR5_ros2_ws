import sys
import os
import time
import termios
import tty
import threading

import rclpy
from rclpy.node import Node

from std_msgs.msg import Int32MultiArray, Float64MultiArray, Float64, Bool
from geometry_msgs.msg import PoseStamped

import numpy as np

from cam_control.handeye_calibration import *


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


class HandEyeNode(Node):
    def __init__(self):
        super().__init__('handeye_node')

        # =========================
        # 控制参数
        # =========================
        self.xyz_step = 10.0      # mm
        self.rpy_step = 15.0      # deg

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
        self.aruco_detected = False

        self.T_camera_aruco_list = []
        self.T_world_eef_list = []

        self.init_done = False
        self.running = True

        # 键盘控制缓存
        self.keyboard2new_pose = False
        self.keyboard_delta = None

        # 自动运动位姿列表
        self.pose_list = [
            [410.618164, 142.082855, 458.281921, 89.980408, 0.221333, 90.248428],
            [410.618164, 192.082855, 458.281921, 89.980408, 0.221333, 90.248428],
            [460.618164, 192.082855, 458.281921, 89.980408, 0.221333, 90.248428],
        ]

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

        self.aruco_pose_sub = self.create_subscription(
            PoseStamped,
            '/cam/aruco_pose',
            self.aruco_pose_callback,
            10
        )

        self.aruco_detected_sub = self.create_subscription(
            Bool,
            '/cam/aruco_detected',
            self.aruco_detected_callback,
            10
        )

        # =========================
        # 初始化
        # =========================
        self.print_help()

        # topic 发布端启动初期可能还没匹配，稍微延迟初始化
        self.init_timer = self.create_timer(0.5, self.init_check_loop)

        self.keyboard_thread = threading.Thread(
            target=self.keyboard_thread_loop,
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

        self.set_speed_l(5)
        self.set_acc_l(5)

        self.go_home()

        self.get_logger().info('Robot is ready. Start hand-eye keyboard control.')
        self.init_done = True

    def go_home(self):
        self.move_joints([0, 0, -90, 0, 90, -90])

    def print_help(self):
        print('')
        print('================ Hand-Eye Keyboard Control ================')
        print('Position control:')
        print('  w / s : X + / X -')
        print('  a / d : Y + / Y -')
        print('  r / f : Z + / Z -')
        print('')
        print('Orientation control:')
        print('  i / k : Rx + / Rx -')
        print('  j / l : Ry + / Ry -')
        print('  u / o : Rz + / Rz -')
        print('')
        print('hand control:')
        print('  z/x     : hand open/close')
        print('Other:')
        print('  g     : print current pose')
        print('  m     : record current hand-eye sample')
        print('  n     : save samples')
        print('  c     : calibrate')
        print('  p     : move through pose list')
        print('  q     : quit')
        print('===========================================================')
        print('')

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

    def aruco_pose_callback(self, msg):
        t = msg.pose.position
        q = msg.pose.orientation

        translation = [t.x, t.y, t.z]
        quaternion = [q.x, q.y, q.z, q.w]

        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = np.array(translation, dtype=np.float64)
        T[:3, :3] = quaternion_to_rotation_matrix(quaternion)

        self.current_aruco_pose = T
        self.aruco_detected = True

    def aruco_detected_callback(self, msg):
        self.aruco_detected = bool(msg.data)

    # ==================================================
    # 键盘线程
    # ==================================================

    def keyboard_thread_loop(self):
        tty.setcbreak(sys.stdin.fileno())

        try:
            while rclpy.ok() and self.running:
                key = sys.stdin.read(1)

                if key:
                    self.handle_key(key)

        except Exception as e:
            self.get_logger().error(f'Keyboard thread error: {e}')

        finally:
            termios.tcsetattr(
                sys.stdin,
                termios.TCSADRAIN,
                self.old_terminal_settings
            )

    def handle_key(self, key):
        if key == 'q':
            self.get_logger().info('Quit handeye_node.')
            self.running = False
            rclpy.shutdown()
            return

        if not self.init_done:
            self.get_logger().warn('Robot is not ready yet.')
            return

        if key == 'g':
            self.print_current_pose()
            return

        if key == 'p':
            self.move_pose_list(self.pose_list)
            return

        if key == 'm':
            self.record_sample()
            return

        if key == 'n':
            self.save_samples()
            return

        if key == 'c':
            self.run_calibration()
            return

        if key == 'z':
            self.set_hand_close(False)
            return

        if key == 'x':
            time.sleep(10)
            self.set_hand_close(True)
            return

        if key == 'b':
            result_path = "./handeye_result/T_world_camera.npy"
            T_world_camera = np.load(result_path)
            print(T_world_camera)
            T_camera_aruco = self.current_aruco_pose.copy()
            T_world_aruco = T_world_camera @ T_camera_aruco
            pos = T_world_aruco[:3, 3]
            pose = self.current_pose.copy()
            pose[:3] = (pos * 1000 + np.array([0, 0, 300])).tolist()#测试代码
            print(self.current_pose, pose)
            self.move_pose(pose)


        self.keyboard_delta = self.key_to_delta(key)

        if self.keyboard_delta is None:
            return

        if self.current_pose is None:
            self.get_logger().warn('Current robot pose not received yet.')
            return

        target_pose = [
            float(self.current_pose[i] + self.keyboard_delta[i])
            for i in range(6)
        ]
        self.move_pose(target_pose)

    def key_to_delta(self, key):
        delta = [0.0] * 6

        if key == 'w':
            delta[0] = self.xyz_step
        elif key == 's':
            delta[0] = -self.xyz_step
        elif key == 'a':
            delta[1] = self.xyz_step
        elif key == 'd':
            delta[1] = -self.xyz_step
        elif key == 'r':
            delta[2] = self.xyz_step
        elif key == 'f':
            delta[2] = -self.xyz_step
        elif key == 'i':
            delta[3] = self.rpy_step
        elif key == 'k':
            delta[3] = -self.rpy_step
        elif key == 'j':
            delta[4] = self.rpy_step
        elif key == 'l':
            delta[4] = -self.rpy_step
        elif key == 'u':
            delta[5] = self.rpy_step
        elif key == 'o':
            delta[5] = -self.rpy_step
        else:
            self.get_logger().info(f'key={key}, ignored')
            return None
            
        return delta

    # ==================================================
    # 采样 / 保存 / 标定
    # ==================================================

    def record_sample(self):
        if self.current_aruco_pose is None:
            self.get_logger().warn('Aruco pose not received yet.')
            return

        if not self.aruco_detected:
            self.get_logger().warn('Aruco is not detected now.')
            return

        if self.current_eef_pose is None:
            self.get_logger().warn('Robot eef pose not received yet.')
            return

        self.T_camera_aruco_list.append(self.current_aruco_pose.copy())
        self.T_world_eef_list.append(self.current_eef_pose.copy())

        self.get_logger().info(
            '已记录: %d' % len(self.T_camera_aruco_list)
        )

        print('T_camera_aruco:')
        print(self.current_aruco_pose)

        print('T_world_eef:')
        print(self.current_eef_pose)

    def save_samples(self):
        save_dir = "./handeye_data"
        os.makedirs(save_dir, exist_ok=True)

        np.savez(
            os.path.join(save_dir, "data.npz"),
            T_camera_aruco=np.array(self.T_camera_aruco_list),
            T_world_eef=np.array(self.T_world_eef_list),
        )

        self.get_logger().info(
            f'Saved hand-eye data: {len(self.T_camera_aruco_list)} samples'
        )

    def run_calibration(self):
        data_path = "./handeye_data/data.npz"
        result_dir = "./handeye_result"

        self.get_logger().info('Start hand-eye calibration...')
        handeye_calibration(data_path, result_dir)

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

    def move_pose_list(self, pose_list):
        for idx, pose in enumerate(pose_list):
            while rclpy.ok() and self.running:
                if self.robot_is_ready(log=False):
                    break
                time.sleep(0.05)

            self.get_logger().info(f'Move pose list index: {idx}')
            self.move_pose(pose)

            time.sleep(2.0)

        self.get_logger().info('Pose list finished.')

    def print_current_pose(self):
        if self.current_pose is None:
            self.get_logger().warn('Current pose not received yet.')
            return

        self.get_logger().info(f'Current pose: {self.current_pose}')

        if self.current_eef_pose is not None:
            print('T_world_eef:')
            print(self.current_eef_pose)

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

    node = HandEyeNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()

    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()