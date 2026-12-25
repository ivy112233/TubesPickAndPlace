"""One local, operator-confirmed gripper disable. No arm driver or motion API."""

import sys
import time

import numpy as np

from clock_io import wall_ns
from guide import Guard, require
from passive import Feedback
import station


DRIVES = tuple(range(0x261, 0x267))
PAIRS = (0x2A5, 0x2A6, 0x2A7)
STATUS, GRIP = 0x2A1, 0x2A8
FEEDBACK = (STATUS, GRIP, *PAIRS, *DRIVES)


def observe(bus, *, after_send=False):
    """Read a fresh window, excluding everything queued before this call."""
    reader = Feedback()
    start = wall_ns() * 1e-9
    until = time.monotonic() + (0.6 if after_send else 0.3)
    stamps, axes, positions = {}, {}, {}
    enabled = None
    grip_stamps = []
    modes = set()
    while (left := until - time.monotonic()) > 0:
        frame = bus.recv(timeout=left)
        if frame is None:
            break
        require(not frame.is_error_frame, "CAN 错误帧")
        fid = frame.arbitration_id
        if frame.timestamp <= start:
            continue
        if 0x150 <= fid <= 0x15F or 0x181 <= fid <= 0x186 or fid in (0x191, 0x470, 0x471):
            raise Guard("检测到其他控制指令，请先停用其他发送方")
        if fid not in FEEDBACK:
            continue
        require(not frame.is_extended_id and not frame.is_remote_frame and not frame.is_fd
                and frame.dlc == len(frame.data) == 8, "反馈帧格式异常")
        require(frame.timestamp > stamps.get(fid, start), "反馈时间未递增")
        stamps[fid] = frame.timestamp
        parser = reader.grip if fid == GRIP else reader.joints
        msg = parser.parse_packet(frame).msg
        if fid == STATUS:
            # STOP_RECORDING can leave ctrl_mode at TEACHING_MODE. No mode switch here.
            require(int(msg.arm_status) == 0 and not int(msg.err_code)
                    and int(msg.ctrl_mode) in (0, 1, 2) and int(msg.teach_status) in (0, 2)
                    and int(msg.mode_feedback) in (0, 1, 2, 3),
                    "机械臂报错、正在示教/回放或控制模式不适用")
            modes.add((int(msg.ctrl_mode), int(msg.mode_feedback), int(msg.teach_status)))
            require(len(modes) == 1, "控制模式发生变化")
        elif fid in DRIVES:
            require(msg.foc_status_code in (0, 64), "关节驱动异常")
            state = bool(msg.foc_status.driver_enable_status)
            require(axes.setdefault(fid, state) == state, "关节使能发生变化")
        elif fid in PAIRS:
            joint = 1 + (fid - PAIRS[0]) * 2
            pair = np.array([getattr(msg, f"joint_{i}") for i in (joint, joint + 1)])
            require(np.max(abs(positions.setdefault(fid, pair) - pair)) < 0.0035,
                    "机械臂未停稳")
        else:
            require(frame.data[7] == 0 and not (msg.status_code & 0x3F),
                    "夹爪故障或非开度模式")
            on = bool(msg.foc_status.driver_enable_status)
            if enabled is not None and on != enabled:
                require(after_send and not on, "夹爪使能意外变化，禁止触碰")
                grip_stamps.clear()
            enabled = on
            grip_stamps.append(frame.timestamp)
            if not after_send:
                require(abs(positions.setdefault(fid, msg.value) - msg.value) < 0.002,
                        "夹爪未停稳")
    now = wall_ns() * 1e-9
    for fid in FEEDBACK:
        limit = 0.22 if fid in DRIVES else 0.035 if fid in PAIRS else 0.100
        require(fid in stamps and -0.003 <= now - stamps[fid] <= limit,
                f"缺少新鲜反馈 {fid:#x}，禁止触碰")
    require(len(grip_stamps) >= 3 and grip_stamps[-1] - grip_stamps[0] >= 0.10
            and max(np.diff(grip_stamps)) <= 0.100, "夹爪连续反馈不足")
    return enabled, tuple(axes[i] for i in DRIVES), modes.pop()


def disable_frame():
    from pyAgxArm.protocols.can_protocol.msgs.effector.agx_gripper.default import ArmMsgGripperCtrl

    # Same width-mode packet as the bundled SDK's disable_gripper(). No reset or zeroing.
    frame = Feedback().grip.pack(ArmMsgGripperCtrl(status_code=0))
    require(frame is not None and frame.arbitration_id == 0x159 and frame.dlc == 8
            and bytes(frame.data) == bytes(8) and not frame.is_extended_id
            and not frame.is_remote_frame and not frame.is_error_frame and not frame.is_fd,
            "SDK 失能帧不符，拒绝发送")
    return frame


def disable_gripper(info, channel=None):
    import can

    station.local_console()
    require(sys.platform == "linux", "native Linux SocketCAN only")
    link = station.resolve(info, channel)
    print(station.describe_station(info), link["channel"])
    try:
        with station.lease(info["arm"], False), can.interface.Bus(
            interface="socketcan", channel=link["channel"], receive_own_messages=False,
            ignore_config=True,
        ) as bus:
            _release(bus, info, link)
    except can.CanError as err:
        raise Guard(f"CAN 通信异常，禁止触碰。{err}") from err


def _release(bus, info, link):
    require(station.resolve(info) == link, "连接中 USB-CAN 身份发生变化")
    before = observe(bus)
    if not before[0]:
        print("夹爪已失能，未发送任何指令。")
        return
    token = info["arm"] + " OFF"
    print("仅失能夹爪，夹持物可能掉落。确保空载、机械臂有独立支撑、双手离开夹爪和握环。")
    try:
        reply = input(f"现场条件满足后输入 {token} 并回车，其他输入取消 > ")
    except EOFError:
        reply = ""
    require(reply.strip() == token, "已取消，未发送指令")
    frame = disable_frame()
    require(station.resolve(info) == link, "确认时 USB-CAN 身份发生变化")
    require(observe(bus) == before, "状态发生变化，未发送指令")
    try:
        bus.send(frame, timeout=0.002)
        on, axes, mode = observe(bus, after_send=True)
        require(not on, "夹爪仍使能")
        require((axes, mode) == before[1:], "六轴使能或控制模式发生变化")
        require(station.resolve(info) == link, "USB-CAN 身份发生变化")
    except (Exception, KeyboardInterrupt) as err:
        raise Guard(f"无法确认夹爪单独失能，请保持距离、禁止触碰。{err}") from err
    print("已确认夹爪失能，六轴使能状态和控制模式未变。")
