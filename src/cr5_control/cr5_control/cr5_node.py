import numpy as np
import rclpy
from rclpy.node import Node
import time
from std_msgs.msg import Float64MultiArray, Int32MultiArray, Float64

from cr5_control.Dobot_Controller import Dobot_Controller

def to_float(v):
    v = float(v)
    if abs(v) < 1e-6:
        v = 0.0
    return v

def interpolate_motion(self, start, target, steps=10):
    """
    从 start 线性插值到 target
    """
    start = np.array(start, dtype=float)
    target = np.array(target, dtype=float)

    path = []

    for i in range(1, steps + 1):
        alpha = i / steps
        point = (1.0 - alpha) * start + alpha * target
        path.append(point.tolist())

    return path

class CR5ControlNode(Node):
    def __init__(self):
        super().__init__('cr5_control_node')

        self.declare_parameter('robot_ip', '192.168.5.2')
        self.declare_parameter('status_rate', 10.0)

        self.robot_ip = self.get_parameter('robot_ip').value
        status_rate = self.get_parameter('status_rate').value

        self.robot = Dobot_Controller(self.robot_ip)
        self.robot_speedJ = 10
        self.robot_speedL = 10
        self.robot_accJ = 10
        self.robot_accL = 10
        
        #Z轴高度限位
        self.robot_Z_limit = [230, 700]
        
        try:
            self.robot.start()
            self.get_logger().info(f'CR5 robot connected: {self.robot_ip}')
        except Exception as e:
            self.get_logger().error(f'Failed to start robot: {e}')
        time.sleep(2)
        # =========================
        # Publishers
        # =========================

        # 机器人状态: robotMode, commandID, DI, DO
        self.status_pub = self.create_publisher(
            Int32MultiArray,
            '/cr5/status',
            10
        )

        # 当前关节角
        self.joints_pub = self.create_publisher(
            Float64MultiArray,
            '/cr5/joints',
            10
        )

        # 当前末端位姿 [x, y, z, rx, ry, rz]
        self.pose_pub = self.create_publisher(
            Float64MultiArray,
            '/cr5/pose',
            10
        )

        # =========================
        # Subscribers
        # =========================

        # 订阅关节运动指令
        self.create_subscription(
            Float64MultiArray,
            '/cr5/cmd_joints',
            self.cmd_joints_callback,
            10
        )

        # 订阅末端位姿运动指令
        self.create_subscription(
            Float64MultiArray,
            '/cr5/cmd_pose',
            self.cmd_pose_callback,
            10
        )

        # 订阅速度/加速度设置
        self.create_subscription(
            Float64,
            '/cr5/set_speed_j',
            self.set_speed_j_callback,
            10
        )

        self.create_subscription(
            Float64,
            '/cr5/set_speed_l',
            self.set_speed_l_callback,
            10
        )

        self.create_subscription(
            Float64,
            '/cr5/set_acc_j',
            self.set_acc_j_callback,
            10
        )

        self.create_subscription(
            Float64,
            '/cr5/set_acc_l',
            self.set_acc_l_callback,
            10
        )

        timer_period = 1.0 / status_rate
        self.timer = self.create_timer(timer_period, self.publish_robot_state)

    def publish_robot_state(self):
        """
        周期发布机器人状态、关节角、末端位姿
        """
        try:
            status_msg = Int32MultiArray()
            status_msg.data = [
                int(self.robot.feedData.robotMode),
                int(self.robot.feedData.robotCurrentCommandID),
                int(self.robot.feedData.DigitalInputs),
                int(self.robot.feedData.DigitalOutputs),
            ]
            self.status_pub.publish(status_msg)

        except Exception as e:
            self.get_logger().warn(f'Publish status failed: {e}')

        try:
            result = self.robot.Get_Angle()
            if result is not None:
                error_id, joints = result
                if int(error_id) == 0:
                    joints_msg = Float64MultiArray()
                    joints_msg.data = [float(v) for v in joints]
                    self.joints_pub.publish(joints_msg)

        except Exception as e:
            self.get_logger().warn(f'Publish joints failed: {e}')

        try:
            result = self.robot.Get_Pose()
            if result is not None:
                error_id, pose = result
                if int(error_id) == 0:
                    pose_msg = Float64MultiArray()
                    pose_msg.data = [float(v) for v in pose]
                    self.pose_pub.publish(pose_msg)

        except Exception as e:
            self.get_logger().warn(f'Publish pose failed: {e}')

    def cmd_joints_callback(self, msg):
        """
        接收关节运动指令:
        /cr5/cmd_joints
        data: [j1, j2, j3, j4, j5, j6]
        """
        current_joints = self.robot.Get_Angle()
        try:
            if len(msg.data) != 6:
                self.get_logger().warn(
                    f'Invalid joints length: {len(msg.data)}, expected 6'
                )
                return

            joints = [to_float(v) for v in msg.data]
            self.robot.Set_SpeedJ(self.robot_speedJ)
            self.robot.Set_AccJ(self.robot_accJ)
            self.robot.Move_Joint(joints)

            self.get_logger().info(f'Move_Joint command sent: {joints}')

        except Exception as e:
            self.get_logger().error(f'Move_Joint failed: {e}')

    def cmd_pose_callback(self, msg):
        """
        接收末端位姿运动指令:
        /cr5/cmd_pose
        data: [x, y, z, rx, ry, rz]
        """
        current_pose = self.robot.Get_Pose()
        try:
            if len(msg.data) != 6:
                self.get_logger().warn(
                    f'Invalid pose length: {len(msg.data)}, expected 6'
                )
                return

            pose = [to_float(v) for v in msg.data]
            self.robot.Set_SpeedL(self.robot_speedL)
            self.robot.Set_AccL(self.robot_accL)
            if pose[2] <= self.robot_Z_limit[0]:
                pose[2] = self.robot_Z_limit[0]
            elif pose[2] >= self.robot_Z_limit[1]:
                pose[2] = self.robot_Z_limit[1]

            self.robot.Move_Pose(pose)
            self.get_logger().info(f'Move_Pose command sent: {pose}')

        except Exception as e:
            self.get_logger().error(f'Move_Pose failed: {e}')

    def set_speed_j_callback(self, msg):
        if msg.data:
            self.robot_speedJ = int(msg.data)
            self.get_logger().info(f'Set SpeedJ: {msg.data}')
        else:
            self.get_logger().error(f'Set SpeedJ failed')

    def set_speed_l_callback(self, msg):
        if msg.data:
            self.robot_speedL = int(msg.data)
            self.get_logger().info(f'Set SpeedL: {msg.data}')
        else:
            self.get_logger().error(f'Set SpeedL failed')

    def set_acc_j_callback(self, msg):
        if msg.data:
            self.robot_accJ = int(msg.data)
            self.get_logger().info(f'Set AccJ: {msg.data}')
        else:
            self.get_logger().error(f'Set AccJ failed')

    def set_acc_l_callback(self, msg):
        if msg.data:
            self.robot_accL = int(msg.data)
            self.get_logger().info(f'Set AccL: {msg.data}')
        else:
            self.get_logger().error(f'Set AccL failed')


def main(args=None):
    rclpy.init(args=args)

    node = CR5ControlNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()