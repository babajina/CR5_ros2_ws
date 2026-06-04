from hand_control.hand_controller import RH56FHand
import rclpy
from rclpy.node import Node

from std_msgs.msg import Bool
import serial
import time
import os

class HandNode(Node):

    def __init__(self):
        super().__init__("hand_node")

        # -----------------------------
        # 参数
        # -----------------------------
        self.declare_parameter("port", "/dev/ttyUSB0")
        self.declare_parameter("baudrate", 115200)
        self.declare_parameter("hand_id", 1)

        port = self.get_parameter("port").value
        baudrate = self.get_parameter("baudrate").value
        hand_id = self.get_parameter("hand_id").value

        # -----------------------------
        # 初始化手爪
        # -----------------------------
        while True:

            if not os.path.exists(port):

                self.get_logger().warn(
                    f"{port} 不存在，等待 USB 连接..."
                )

                time.sleep(1.0)
                continue

            try:

                self.hand = RH56FHand(
                    port=port,
                    baudrate=baudrate,
                    hand_id=hand_id,
                )

                self.hand.connect()

                self.hand.init_hand(
                    speed=4000,
                    force=1200,
                )

                self.get_logger().info(
                    f"成功连接手爪: {port}"
                )

                break

            except serial.SerialException as e:

                self.get_logger().error(
                    f"串口连接失败: {e}"
                )

                self.get_logger().warn(
                    "等待重新连接..."
                )

                time.sleep(1.0)

                self.get_logger().info("RH56F hand connected")

        # -----------------------------
        # 预设开合角度
        # -----------------------------
        self.open_angles = [1600, 1600, 1600, 1600, 1350, 900]

        self.close_angles = [1000, 1000, 1000, 1000, 750, 900]

        self.hand.write6(
            "angleSet",
            self.open_angles,
        )
        self.hand.write6(
            "angleSet",
            self.open_angles,
        )
        # -----------------------------
        # ROS 订阅
        # -----------------------------
        self.sub = self.create_subscription(
            Bool,
            "/hand/hand_close",
            self.cmd_callback,
            10,
        )

    def cmd_callback(self, msg: Bool):

        cmd = msg.data

        if cmd == False:

            self.hand.write6(
                "angleSet",
                self.open_angles,
            )

            self.get_logger().info("Hand OPEN")

        elif cmd == True:

            self.hand.write6(
                "angleSet",
                self.close_angles,
            )

            self.get_logger().info("Hand CLOSE")


    def destroy_node(self):

        self.hand.close()

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = HandNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()