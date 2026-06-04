from  cr5_control.TCP_IP_Python_V3.dobot_api import DobotApiFeedBack, DobotApiDashboard, DobotApiMove
import threading
from time import sleep
import re
class FeedData:
    robotMode: int = -1
    robotCurrentCommandID: int = -1
    MessageSize: int = -1
    DigitalInputs: int = -1
    DigitalOutputs: int = -1

class Dobot_Controller:
    def __init__(self, ip):
        self.ip = ip
        self.dashboardPort = 29999
        self.movePort = 30003
        self.feedPortFour = 30004

        self.dashboard = None
        self.move = None
        self.feedFour = None

        self.feedInfo = []
        self.__globalLockValue = threading.Lock()
        
        class item:
            def __init__(self):
                self.robotMode = -1     #
                self.robotCurrentCommandID = 0
                self.MessageSize = -1
                self.DigitalInputs =-1
                self.DigitalOutputs = -1
                self.robotCurrentCommandID = -1
                # 自定义添加所需反馈数据

        self.feedData = FeedData()  # 定义结构对象

    def start(self):
        # 启动机器人并使能
        self.dashboard = DobotApiDashboard(self.ip, self.dashboardPort)
        self.move = DobotApiMove(self.ip, self.movePort)
        self.feedFour = DobotApiFeedBack(self.ip, self.feedPortFour)
        self.dashboard.DisableRobot()
        sleep(10)
        self.dashboard.ClearError()
        self.dashboard.PowerOn()
        sleep(10)
        while self.parseResultId(self.dashboard.EnableRobot())[0] != 0:
            print("EnableRobot failed, retry...")
            sleep(1.0)
        print("EnableRobot succeed")

        # 启动状态反馈线程
        feed_thread = threading.Thread(
            target=self.GetFeed)  # 机器状态反馈线程
        feed_thread.daemon = True
        feed_thread.start()

    def GetFeed(self):
        # 获取机器人状态
        while True:
            with self.__globalLockValue:
                feedInfo = self.feedFour.feedBackData()
                if hex((feedInfo['test_value'][0])) == '0x123456789abcdef':
                    # Refresh Properties
                    self.feedData.robotMode=feedInfo['robot_mode'][0]
                    self.feedData.current_actual = feedInfo["tool_vector_actual"][0]
                    self.feedData.algorithm_queue = feedInfo['run_queued_cmd'][0]
                    self.feedData.enableStatus_robot = feedInfo['enable_status'][0]
                    self.feedData.robotErrorState = feedInfo['error_status'][0]
                    # 自定义添加所需反馈数据
                sleep(0.001)

    def Set_SpeedJ(self, Speed):
        self.dashboard.SpeedJ(Speed)

    def Set_SpeedL(self, Speed):
        self.dashboard.SpeedL(Speed)

    def Set_AccJ(self, Acc):
        self.dashboard.SpeedJ(Acc)

    def Set_AccL(self, Acc):
        self.dashboard.SpeedL(Acc)

    def fk(self, joints):
        recvmovemess = self.dashboard.PositiveSolution(joints[0], joints[1], joints[2], joints[3],joints[4], joints[5], 0, 0)
        print(recvmovemess)
        pattern = r'\s*(-?\d+)\s*,\s*\{([^}]*)\}\s*,\s*(\w+)\(([^)]*)\)\s*;'
        m = re.match(pattern, recvmovemess)
        print(m)
        if m:
            error_id = int(m.group(1))
            pose = [float(x.strip()) for x in m.group(2).split(',')]
            pose = pose[:6]
            return error_id, pose
        return None
    def ik(self, pose):
        recvmovemess = self.dashboard.InverseSolution(pose[0], pose[1], pose[2], pose[3], pose[4], pose[5], 0, 0)
        pattern = r'\s*(-?\d+)\s*,\s*\{([^}]*)\}\s*,\s*(\w+)\(([^)]*)\)\s*;'
        m = re.match(pattern, recvmovemess)
        if m:
            error_id = int(m.group(1))
            joints = [float(x.strip()) for x in m.group(2).split(',')]
            joints = joints[:6]
            return error_id, joints
        return None

    def Move_Joint(self, joints):
        recvmovemess = self.move.JointMovJ(joints[0], joints[1], joints[2], joints[3],joints[4], joints[5])

    def Move_Pose(self, pose):
        recvmovemess = self.move.MovJ(pose[0], pose[1], pose[2], pose[3], pose[4], pose[5])

    def Get_Angle(self):
        recvmovemess = self.dashboard.GetAngle()
        # "-30001,{146.3,-283.4,332.3,177.7,-1.8,147.5},GetAngle();"
        pattern = r'\s*(-?\d+)\s*,\s*\{([^}]*)\}\s*,\s*GetAngle\(\)\s*;'
        m = re.match(pattern, recvmovemess)
        if m:
            error_id = int(m.group(1))
            joints = [float(x.strip()) for x in m.group(2).split(',')]
        return error_id, joints

    def Get_Pose(self):
        recvmovemess = self.dashboard.GetPose()
        # "-30001,{146.3,-283.4,332.3,177.7,-1.8,147.5},GetAngle();"
        pattern = r'\s*(-?\d+)\s*,\s*\{([^}]*)\}\s*,\s*GetPose\(\)\s*;'
        m = re.match(pattern, recvmovemess)
        if m:
            error_id = int(m.group(1))
            pose = [float(x.strip()) for x in m.group(2).split(',')]
        return error_id, pose

    def Power_On(self):
        self.dashboard.PowerOn()

    def Clear_Error(self):
        self.dashboard.ClearError()

    def parseResultId(self, valueRecv):
        # 解析返回值，确保机器人在 TCP 控制模式
        if "Not Tcp" in valueRecv:
            print("Control Mode Is Not Tcp")
            return [1]
        return [int(num) for num in re.findall(r'-?\d+', valueRecv)] or [2]

    def __del__(self):
        del self.dashboard
        del self.feedFour
