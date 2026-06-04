import serial
import time
import struct


class RH56FHand:
    REG = {
        "mode": 1100,
        "clearErr": 1003,
        "forceClb": 1007,
        "angleSet": 1040,
        "forceSet": 1046,
        "speedSet": 1052,
        "angleAct": 1064,
        "forceAct": 1070,
        "errCode": 1082,
        "statusCode": 1088,
        "temp": 1094,
    }

    TOUCH_REGISTERS = {
        "pinky":  {"tip_end": (3000, 4), "tip_touch": (3004, 30), "force": (3034, 6)},
        "ring":   {"tip_end": (3040, 4), "tip_touch": (3044, 30), "force": (3074, 6)},
        "middle": {"tip_end": (3080, 4), "tip_touch": (3084, 30), "force": (3114, 6)},
        "index":  {"tip_end": (3120, 4), "tip_touch": (3124, 30), "force": (3154, 6)},
        "thumb":  {"tip_end": (3160, 4), "tip_touch": (3164, 30), "force": (3194, 6)},
        "palm":   {"touch": (3200, 90)},
    }

    def __init__(self, port="/dev/ttyUSB0", baudrate=115200, hand_id=1, timeout=0.1):
        self.port = port
        self.baudrate = baudrate
        self.hand_id = hand_id
        self.timeout = timeout
        self.ser = None

    def connect(self):
        self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        return self.ser

    def close(self):
        if self.ser is not None and self.ser.is_open:
            self.ser.close()

    def _check_serial(self):
        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("串口未打开，请先调用 connect()")

    def write_register(self, addr, data):
        self._check_serial()

        frame = [0xEB, 0x90]
        frame.append(self.hand_id)
        frame.append(len(data) + 3)
        frame.append(0x12)
        frame.append(addr & 0xFF)
        frame.append((addr >> 8) & 0xFF)
        frame.extend(data)

        checksum = sum(frame[2:]) & 0xFF
        frame.append(checksum)

        self.ser.write(bytearray(frame))
        time.sleep(0.025)
        self.ser.read_all()

    def read_register(self, addr, num, mute=True):
        self._check_serial()

        frame = [0xEB, 0x90]
        frame.append(self.hand_id)
        frame.append(0x04)
        frame.append(0x11)
        frame.append(addr & 0xFF)
        frame.append((addr >> 8) & 0xFF)
        frame.append(num)

        checksum = sum(frame[2:]) & 0xFF
        frame.append(checksum)

        self.ser.write(bytearray(frame))
        time.sleep(0.025)

        recv = self.ser.read_all()
        if len(recv) == 0:
            return []

        data_num = (recv[3] & 0xFF) - 3
        values = []

        for i in range(data_num):
            values.append(recv[7 + i])

        if not mute:
            print("读到的寄存器值:", values)

        return values

    def write6(self, name, values):
        if name not in ["angleSet", "forceSet", "speedSet", "mode"]:
            raise ValueError("name 必须为 angleSet / forceSet / speedSet / mode")

        if len(values) != 6:
            raise ValueError("values 必须是长度为 6 的 list")

        data = []
        for v in values:
            data.append(v & 0xFF)
            data.append((v >> 8) & 0xFF)

        self.write_register(self.REG[name], data)

    def read6(self, name):
        if name not in ["angleSet", "forceSet", "speedSet", "angleAct", "forceAct", "temp", "errCode", "statusCode"]:
            raise ValueError("不支持读取该寄存器")

        raw = self.read_register(self.REG[name], 12, mute=True)

        if len(raw) < 12:
            print("没有读到数据")
            return None

        values = []
        for i in range(6):
            value = (raw[2 * i] & 0xFF) + (raw[2 * i + 1] << 8)
            if value > 32767:
                value -= 65536
            values.append(value)

        return values

    def init_hand(self, speed=4000, force=900, mode=0):
        self.write6("mode", [mode] * 6)
        time.sleep(0.1)

        self.write6("speedSet", [speed] * 6)
        time.sleep(0.1)

        self.write6("forceSet", [force] * 6)
        time.sleep(0.1)



    def clear_error(self):
        self.write_register(self.REG["clearErr"], [1, 0])

    @staticmethod
    def _int16_array_to_bytes(int16_array):
        data = []
        for value in int16_array:
            if value < 0:
                value += 65536
            data.append(value & 0xFF)
            data.append((value >> 8) & 0xFF)
        return data

    @staticmethod
    def _bytes_to_float_array(bytes_data):
        values = []
        for i in range(0, len(bytes_data), 4):
            if i + 3 < len(bytes_data):
                values.append(struct.unpack("<f", bytes(bytes_data[i:i + 4]))[0])
        return values

    def read_finger_touch(self, finger_name):
        regs = self.TOUCH_REGISTERS[finger_name]
        result = {}

        addr, count = regs["tip_end"]
        result["tip_end"] = self.read_register(addr, count, mute=True)

        addr, count = regs["tip_touch"]
        result["tip_touch"] = self.read_register(addr, count, mute=True)

        addr, count = regs["force"]
        raw_force = self.read_register(addr, count, mute=True)

        if raw_force is not None and len(raw_force) >= 6:
            force_bytes = self._int16_array_to_bytes(raw_force)
            force = self._bytes_to_float_array(force_bytes)
            result["force"] = {
                "x": force[0],
                "y": force[1],
                "z": force[2],
            }
        else:
            result["force"] = None

        return result

    def read_all_touch(self):
        data = {}
        for finger in ["pinky", "ring", "middle", "index", "thumb"]:
            data[finger] = self.read_finger_touch(finger)

        addr, count = self.TOUCH_REGISTERS["palm"]["touch"]
        palm_raw = self.read_register(addr, count, mute=True)

        if palm_raw is not None and len(palm_raw) >= 90:
            data["palm"] = [palm_raw[i * 15:(i + 1) * 15] for i in range(6)]
        else:
            data["palm"] = None

        return data


def main():
    hand = RH56FHand(port="/dev/ttyUSB0", baudrate=115200, hand_id=1)

    try:
        hand.connect()
        hand.init_hand(speed=4000, force=900)
        hand.write6("angleSet",[1600,1600,1600,1600,1350,1700])
        time.sleep(2)
        print("读取当前角度")
        angels = hand.read6("angleAct")
        print(angels)
        time.sleep(2)
        angels[0] = 1600
        hand.write6("angleSet",angels)
        angels[1] = 1600
        hand.write6("angleSet",angels)
        angels[2] = 1600
        hand.write6("angleSet",angels)
        angels[3] = 1600
        hand.write6("angleSet",angels)
        angels[5] = 800
        hand.write6("angleSet",angels)  
        time.sleep(2)

        angels[0] = 1500
        hand.write6("angleSet",angels)
        angels[1] = 1500
        hand.write6("angleSet",angels)
        angels[2] = 1400
        hand.write6("angleSet",angels)
        angels[3] = 1400
        hand.write6("angleSet",angels)	  
        angels[4] = 1400
        hand.write6("angleSet",angels)
        time.sleep(2)   
   
        print(hand.read6("angleAct"))
        #print("读取触觉数据")
        #touch_data = hand.read_all_touch()
        #print(touch_data)

    finally:
        hand.close()


if __name__ == "__main__":
    main()
