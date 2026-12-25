"""Receive-only SocketCAN path. No arm driver, firmware request, mode change or actuation."""

from contextlib import contextmanager
from types import SimpleNamespace
import time

import numpy as np

from clock_io import host_ns, wall_ns
from guide import require, Guard
from record import row
import station

IDS = (0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8)


class Feedback:
    def __init__(self, closed_mm: float = 0.0):
        from pyAgxArm.protocols.can_protocol.drivers.piper.versions.v188.parser import Parser
        from pyAgxArm.protocols.can_protocol.drivers.effector.agx_gripper.default.parser import (
            Parser as GripParser,
        )
        from pyAgxArm.utiles.fps import FPSManager

        self.joints = Parser(FPSManager())
        self.grip = GripParser(FPSManager())
        self.samples = {}
        self.closed_m = closed_mm / 1000

    def feed(self, packet) -> None:
        if packet is None:
            return
        require(not packet.is_error_frame, "CAN 错误帧")
        key = packet.arbitration_id
        if (
            key not in IDS
            or packet.is_extended_id
            or packet.is_remote_frame
            or len(packet.data) != 8
        ):
            return
        parser = self.grip if key == 0x2A8 else self.joints
        decoded = parser.parse_packet(packet)
        if decoded is not None:
            self.samples[key] = decoded

    def snapshot(self, wall: int):
        require(all(i in self.samples for i in IDS), "缺少状态、角度或夹爪 CAN 反馈")
        status, *joints, grip = [self.samples[i] for i in IDS]
        now = wall / 1e9
        stamps = tuple(float(j.timestamp) for j in joints)
        require(
            max(stamps) - min(stamps) < 0.014 and all(-0.003 <= now - s <= 0.035 for s in stamps),
            "关节反馈超时或时间差过大",
        )
        require(
            all(-0.003 <= now - p.timestamp <= 0.100 for p in (status, grip)), "状态或夹爪反馈过期"
        )
        st = status.msg
        require(int(st.arm_status) != 1,
                "控制器仍报告急停。保持独立防坠支撑，请现场排查，程序不会复位或接管。")
        require(
            int(st.arm_status) in (0, 0x0B)
            and not int(st.err_code)
            and int(st.ctrl_mode) in (0, 1, 2)
            and int(st.teach_status) in (0, 1, 2),
            "原厂模式正在回放、报错或状态不可用，请保持安全距离",
        )
        # Bit 7 means "has been zeroed". Only bit 6 is enable, 0..5 are faults.
        require(
            grip.msg.mode == "width" and int(grip.msg.status_code) in (0, 0x80),
            "夹爪已使能、反馈异常或未处于开度模式，请勿将手伸入。若仍使能，可单独运行 --disable-gripper",
        )
        raw_gap = float(grip.msg.value)
        q = np.array([getattr(joints[i // 2].msg, f"joint_{i + 1}") for i in range(6)])
        return SimpleNamespace(
            q=q,
            raw_gap=raw_gap,
            gap=raw_gap - self.closed_m,
            stamps=stamps,
            grip_stamp=float(grip.timestamp),
            teach=int(st.teach_status),
        )


@contextmanager
def socket(info: dict, link: dict):
    import can

    require(station.resolve(info) == link, "监听前 CAN 绑定发生变化")
    filters = [dict(can_id=i, can_mask=0x7FF, extended=False) for i in IDS]
    with can.interface.Bus(
        interface="socketcan",
        channel=link["channel"],
        can_filters=filters,
        receive_own_messages=False,
    ) as bus:
        require(station.resolve(info) == link, "监听时 CAN 绑定发生变化")
        yield bus


def read(bus, sensor: Feedback, warm: bool = False):
    # Consume queued packets and keep only the latest for each CAN id.
    deadline = time.perf_counter() + (1.2 if warm else 0.005)
    while True:
        wait = deadline - time.perf_counter()
        if wait <= 0:
            break
        sensor.feed(bus.recv(timeout=wait))
        if warm and len(sensor.samples) == len(IDS):
            break
    # The binding check can take longer than a feedback period. Drain that backlog.
    if warm:
        while True:
            msg = bus.recv(timeout=0.0)
            if msg is None:
                break
            sensor.feed(msg)
            require(time.perf_counter() < deadline, "CAN 反馈积压")
    now = wall_ns()
    return sensor.snapshot(now), now, host_ns()


def measure(info: dict, link: dict, closed_mm: float, seconds: float = 12.0) -> None:
    sensor = Feedback(closed_mm)
    with socket(info, link) as bus:
        s, _, _ = read(bus, sensor, True)
        print("夹爪反馈显示断使能。独立托稳，手在环外慢推至两端，勿硬掰。12 秒内只接收反馈。")
        start = time.perf_counter()
        low = high = s.raw_gap
        while time.perf_counter() - start < seconds:
            s, _, _ = read(bus, sensor)
            low = min(low, s.raw_gap)
            high = max(high, s.raw_gap)
    print(f"原始反馈 {low * 1000:.2f} 到 {high * 1000:.2f} mm，变化 {(high - low) * 1000:.2f} mm。")
    print(
        f"本地闭合零偏 {closed_mm:g} mm，已修正范围 {low * 1000 - closed_mm:.2f} 到 {high * 1000 - closed_mm:.2f} mm。"
    )
    print("请用尺核对夹面净距。此检查不改固件、不自动设置零点。")


def record(bus, journal, get_key, seconds: float, closed_mm: float = 0.0) -> None:
    sensor = Feedback(closed_mm)
    initial, _, start = read(bus, sensor, True)

    def check_gap(gap):
        require(
            -0.0005 <= gap <= 0.1005,
            "夹爪开度超出范围，请用 --range 核对实际闭合读数，纯采集可用 --closed-mm 传入本次实测值",
        )

    check_gap(initial.gap)
    print("纯采集模式。按 R 开始或结束一段，Q 退出采集。机械臂原有模式与支撑不变。")
    print("夹爪原始反馈 mm", round(initial.raw_gap * 1000, 3))
    while True:
        state, wall, host = read(bus, sensor)
        check_gap(state.gap)
        elapsed = (host - start) * 1e-9
        key = get_key()
        if key == "q" or elapsed >= seconds:
            journal.quit(host)
            return
        # No servo target, feedforward or assumed offline force is stored in this mode.
        null = [""] * 6
        meta = SimpleNamespace(mode="TEACH" if state.teach == 1 else "PASSIVE", ref=null, ff=null)
        journal.add(row(host, wall, elapsed, state, meta, null), key)
        if journal.issue:
            raise Guard(journal.issue)
