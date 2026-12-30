"""Decode only feedback. Timestamps supplied by callers are host monotonic ns."""
from dataclasses import dataclass
import math
import struct

import numpy as np

FPS = 30
NS = 1_000_000_000
WIDTH, HEIGHT = 640, 480
TOP, WRIST, SIDE = CAMERAS = ("global_d455", "wrist_d435_1", "side_d415")
SERIALS = {TOP: "324422300699", WRIST: "140122074456", SIDE: "211622069098"}
MODELS = {TOP: "D455", WRIST: "D435I", SIDE: "D415"}
ADAPTER = "002B002F4648571020303731"
STATUS, XY, ZRX, RYRZ, J12, J34, J56, GRIP = IDS = tuple(range(0x2A1, 0x2A9))
GRIP_FAULT_MASK = 0x3F  # 0x2A8 byte 6: bits 0–5 are faults, 6–7 report enable and zeroing.
JOINTS = (J12, J34, J56)
JOINT_SPAN_NS = 14_000_000
# Station passive-feedback freshness limits. Camera timeout allows three frame periods.
TIMEOUT_NS = {key: (35 if key in JOINTS else 100) * 1_000_000 for key in IDS}
CAMERA_TIMEOUT_NS = 3 * NS // FPS
ANGLE = math.pi / 180_000
LEGACY_FIELDS = ("x_m", "y_m", "xy_ns", "z_m", "rx_rad", "zrx_ns",
          "ry_rad", "rz_rad", "ryrz_ns",
          *(f"joint{i}_rad" for i in range(1, 7)), "raw_gap_m", "gap_m")
LEGACY_ROBOT = np.dtype([(k, "<i8" if k.endswith("_ns") else "<f8") for k in LEGACY_FIELDS])
ROBOT = np.dtype(LEGACY_ROBOT.descr + [
    ("j12_ns", "<i8"), ("j34_ns", "<i8"), ("j56_ns", "<i8"), ("gripper_ns", "<i8"),
    ("gripper_force_n", "<f8"), ("gripper_status", "u1"), ("gripper_mode", "u1"),
])
FIELDS = ROBOT.names


@dataclass(frozen=True)
class Sample:
    stamp: int
    values: tuple
    rx_ns: int | None = None  # Socket return, before taking the rig lock.

    @property
    def received(self):
        return self.stamp if self.rx_ns is None else self.rx_ns


def decode(key, data):
    """PiPER-X standard feedback IDs. Values are SI, except volatile status flags."""
    if key not in IDS or len(data) != 8:
        raise ValueError("无效 CAN 反馈")
    if key == STATUS:
        ctrl, state, _, teach, _, _, error = struct.unpack(">6BH", data)
        return ctrl, state, teach, error
    if key == GRIP:
        width, force, status, mode = struct.unpack(">ihBB", data)
        return width * 1e-6, status, mode, force * 1e-3
    a, b = struct.unpack(">ii", data)
    return (a * (1e-6 if key in (XY, ZRX) else ANGLE),
            b * (1e-6 if key == XY else ANGLE))


def check_mode(key, values, *, calibration=False, replay=False):
    if key == STATUS:
        ctrl, state, teach, error = values
        if state not in (0, 0x0B) or error:
            raise ValueError(f"机械臂状态异常或处于回放，状态 0x{state:02X}，故障码 0x{error:04X}")
        if replay:
            if calibration or ctrl != 1 or state != 0 or teach not in (0, 2):
                raise ValueError("上位机回放要求 CAN 控制就绪且已退出示教")
        elif calibration:
            # 0x2A1: exclude offline trajectories and playback, including pause and homing to start.
            if ctrl not in range(7) or teach not in (0, 1, 2, 6):
                raise ValueError(f"标定不支持轨迹回放或未知模式，控制 0x{ctrl:02X}，示教 0x{teach:02X}")
        elif ctrl != 2 or teach != 1:
            raise ValueError("录制需要原厂拖动示教记录状态，禁止回放")
    if key == GRIP:
        _, status, mode, _ = values
        if status & GRIP_FAULT_MASK:
            raise ValueError(f"夹爪反馈故障，状态码 0x{status:02X}")
        if replay and not status & 0x40:
            raise ValueError("回放期间夹爪未使能")
        if mode != 0:
            raise ValueError(f"夹爪未处于开度模式，当前模式 0x{mode:02X}")


def validate(latest, now, *, calibration=False, replay=False):
    for key in IDS:
        if (key not in latest or not now - TIMEOUT_NS[key] <= latest[key].received
                <= latest[key].stamp <= now):
            raise ValueError(f"缺少或过期的 CAN 反馈 0x{key:X}")
        check_mode(key, latest[key].values, calibration=calibration, replay=replay)
    for stamps in ([latest[k].stamp for k in JOINTS], [latest[k].received for k in JOINTS]):
        if max(stamps) - min(stamps) >= JOINT_SPAN_NS:
            raise ValueError("三组关节反馈时间差过大")


def joints_at_frame(latest):
    return tuple(angle for key in JOINTS for angle in latest[key].values)


def ticks(start, n):
    return start + np.arange(n, dtype=np.int64) * NS // FPS


def previous(stamps, grid, limit):
    stamps = np.asarray(stamps, np.int64)
    delta = np.diff(stamps)
    if not len(stamps) or (delta < 0).any() or (delta > limit).any():
        raise ValueError("数据流缺失、回跳或断流")
    indices = np.searchsorted(stamps, grid, side="right") - 1
    if (indices < 0).any() or (grid - stamps[indices] > limit).any():
        raise ValueError("缺少有效的历史样本")
    return indices


def robot_row(s: dict[int, Sample], offset: int) -> tuple:
    """Same state layout at each camera snapshot and on the training grid."""
    width, status, mode, force = s[GRIP].values
    return (*s[XY].values, s[XY].stamp + offset,
            *s[ZRX].values, s[ZRX].stamp + offset,
            *s[RYRZ].values, s[RYRZ].stamp + offset,
            *joints_at_frame(s), width, width,
            *(s[k].stamp + offset for k in (*JOINTS, GRIP)), force, status, mode)
