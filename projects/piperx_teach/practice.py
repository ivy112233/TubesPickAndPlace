"""Operator-only SocketCAN practice. Gripper release is a separate, explicit mode."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from clock_io import host_ns, wall_ns
from guide import Guide, Guard, Model, ROOT, TAU_MAX, require, vector, np

from configuration import EXAMPLE, load, make_model, configure, check_closed
import station
from record import row, Journal, new_session
from streams import Cameras, save_json

PERIOD = 0.005
STILL_RAD = 0.0035
STILL_SECONDS = 0.55
ALLOWED = {"S-V1.8-8": "v188", "S-V1.8-9": "v189", "S-V1.9-0": "v189"}
# The arm TxGate never permits gripper, trajectory, reset, or tuning writes.
JOINT_IDS = set(range(0x15A, 0x160))


def arm_factory(channel, fw):
    from pyAgxArm import AgxArmFactory, create_agx_arm_config, ArmModel, PiperFW

    profile = {"v188": PiperFW.V188, "v189": PiperFW.V189}[fw]
    config = create_agx_arm_config(
        robot=ArmModel.PIPER_X,
        firmeware_version=profile,
        interface="socketcan",
        channel=channel,
        receive_own_messages=False,
    )
    arm = AgxArmFactory.create_arm(config)
    require(f".piper_x.versions.{fw}." in type(arm).__module__, "wrong SDK/driver")
    require(
        np.allclose(config["joint_torque_c"], [1, 1, 1, 1.0723, 1.016565, 0.813252]),
        "unexpected torque scaling",
    )
    arm.set_auto_set_motion_mode_enabled(False)
    gripper = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
    return arm, gripper


class TxGate:
    """Firmware read only until local confirmation. During handoff allow only a
    one-shot standby request and a position hold matching measured joint angles.
    Normal control admits MIT, optional axis-only enable and the damped stop.
    The pinned SDK's default send can swallow ENOBUFS or ENETDOWN.
    """

    def __init__(self, arm):
        comm = arm._ctx.get_comm()
        self.bus = comm.send_bus
        self.live = self.enable = False
        self.standby_sent = self.hold_sent = False
        self.exit_sent = False
        self._expected = None
        comm.send = self.send

    def prepare_mode(self, arm, s, *, exiting=False):
        """One mode request. Never accept an arbitrary MoveJ target from the SDK."""
        require(self.live and not self.enable and not self.exit_sent,
                "未获准切换控制来源或已请求原位保持")
        require(not s.grip_on and all(s.enabled), "接管状态异常")
        if exiting:
            require((s.control, s.motion) == (1, 6) and s.teach in (0, 2),
                    "退出交接需要正常的 CAN MIT 反馈")
        else:
            require(not self.hold_sent and needs_transfer(s), "接管状态异常")
        standby = s.control == 2
        require(not standby or not self.standby_sent, "已请求待机")
        ctrl = 0 if standby else 1
        messages = [arm._MSG_ModeCtrl(ctrl_mode=ctrl, move_mode=1, move_spd_rate_ctrl=5)]
        expected = [(0x151, bytes([ctrl, 1, 5, 0, 0, 0, 0, 0]))]
        if not standby:
            q = vector(s.q)
            messages += arm._deal_move_j_msgs(q.tolist())
            mdeg = np.rint(np.rad2deg(q) * 1000).astype(int)
            expected.extend((0x155 + j, struct.pack(">ii", *mdeg[2*j:2*j+2])) for j in range(3))
        frames = [arm._parser.pack(m) for m in messages]
        require(all(f is not None and f.dlc == len(f.data) == 8 and not f.is_extended_id
                    and not f.is_remote_frame and not f.is_error_frame and not f.is_fd for f in frames)
                and [(f.arbitration_id, bytes(f.data)) for f in frames] == expected,
                "SDK 保持指令与当前实测姿态不一致")
        require(-0.003 <= wall_ns() * 1e-9 - s.stamp < 0.035, "接管前角度反馈已过期")
        if exiting:
            self.exit_sent = True
        elif standby:
            self.standby_sent = True
        else:
            self.hold_sent = True
        try:
            for f, item in zip(frames, expected):
                self._expected = item
                self.send(f)
        finally:
            self._expected = None

    def send(self, msg, timeout=None):
        i = msg.arbitration_id
        b = bytes(msg.data)
        ok = i == 0x4AF and b == bytes([1]) and not self.live
        if self._expected is not None:
            ok = self.live and (i, b) == self._expected
            self._expected = None
        elif self.live:
            ok = (
                not self.exit_sent and i in JOINT_IDS
                and len(b) == 8
                or not self.exit_sent and i == 0x151
                and b == bytes.fromhex("01 06 32 ad 00 00 00 00")
                or i == 0x150
                and b == bytes([1]) + bytes(7)
                or self.enable
                and i == 0x471
                and len(b) == 8
                and 1 <= b[0] <= 6
                and b[1:] == bytes([2]) + bytes(6)
            )
        require(
            ok and not msg.is_extended_id and not msg.is_remote_frame and not msg.is_error_frame
            and not msg.is_fd and msg.dlc == len(b),
            f"blocked unexpected CAN command {i:#x}",
        )
        self.bus.send(msg, timeout=0.002)


def firmware_code(arm, *, quiet=False):
    report = arm.get_firmware(timeout=1.5)
    require(isinstance(report, dict), "no firmware response")
    code = report.get("software_version", "").strip()
    if not quiet:
        print("Controller firmware", repr(code))
    require(code in ALLOWED, "未适配的固件，仅支持 S-V1.8-8、S-V1.8-9、S-V1.9-0。未发送运动命令。")
    return code


def firmware(arm):
    return ALLOWED[firmware_code(arm)]


def fresh(packet, now, max_age):
    require(
        packet is not None and -0.003 <= now - float(packet.timestamp) <= max_age,
        "missing/stale CAN feedback or incompatible clock",
    )
    return packet.msg


@dataclass
class Sample:
    q: np.ndarray
    gap: float
    enabled: list
    control: int
    motion: int
    stamp: float
    stamps: tuple
    grip_on: bool
    grip_stamp: float
    raw_gap: float
    status_stamp: float
    at_target: bool
    teach: int


def needs_transfer(s):
    # STOP_RECORDING (2) means drag teaching has ended. ctrl_mode can remain 2.
    return (s.control, s.teach) in ((2, 2), (0, 0), (0, 2))


class Monitor:
    """Read cached pairs separately. SDK aggregate timestamp covers only the last joint pair."""

    def __init__(self, arm, gripper, closed_mm=0.0):
        self.closed_m = closed_mm * 0.001
        self.arm = arm
        self.gripper = gripper
        self.conflict = None
        arm._ctx.register_parser_packet_fun(self.check_bus)

    def check_bus(self, frame):
        fid = frame.arbitration_id
        if (
            frame.is_error_frame
            or 0x150 <= fid <= 0x15F
            or 0x181 <= fid <= 0x186
            or fid in (0x191, 0x470, 0x471)
        ):
            self.conflict = f"CAN error or second command source: {fid:#x}"

    def read(self, live=False, now=None):
        a = self.arm
        require(not self.conflict, self.conflict)
        require(not a._ctx.has_comm_error(), "driver communication fault")
        if now is None:
            now = wall_ns() * 1e-9
        # The SDK mutates its caches. Retry if any pair changed across the copy.
        for attempt in range(4):
            p = [getattr(a._parser, "joint_" + k, None) for k in ("12", "34", "56")]
            require(all(i is not None for i in p), "incomplete joint feedback")
            ts = tuple(i.timestamp for i in p)
            q = [getattr(fresh(p[i // 2], now, 0.035), f"joint_{i + 1}") for i in range(6)]
            if ts == tuple(i.timestamp for i in p):
                break
        else:
            raise Guard("unstable CAN snapshot")
        require(max(ts) - min(ts) < 0.014, "joint feedback skew")
        status_packet = a.get_arm_status()
        status = fresh(status_packet, now, 0.100)
        status_stamp = float(status_packet.timestamp)
        ctrl, teach = int(status.ctrl_mode), int(status.teach_status)
        require(int(status.arm_status) != 1,
                "控制器仍报告急停。保持独立防坠支撑，请现场排查，程序不会复位或接管。")
        require(teach in (0, 2), f"原厂示教记录、回放或其他动作尚未结束 (teach_status={teach})")
        require(int(status.arm_status) == 0 and int(status.err_code) == 0,
                "arm fault / collision / limit")
        require(ctrl in (0, 1) or (ctrl, teach) == (2, 2),
                f"控制来源不适用 (ctrl_mode={ctrl}, teach_status={teach})")
        ds = [fresh(a.get_driver_states(i + 1), now, 0.22) for i in range(6)]
        require(all(d.foc_status_code in (0, 64) for d in ds), "driver fault")
        enabled = [bool(d.foc_status.driver_enable_status) for d in ds]
        for _ in range(4):
            packet = self.gripper.get_gripper_status()
            grip = fresh(packet, now, 0.10)
            stamp = packet.timestamp
            raw_gap = float(grip.value)
            gap = raw_gap - self.closed_m
            if stamp == packet.timestamp:
                break
        else:
            raise Guard("unstable gripper snapshot")
        require(
            grip.mode == "width" and -0.0005 <= gap <= 0.1005,
            "开度超范围，先在 --range 确认原始读数、夹面实际净距及闭合零偏",
        )
        require(not (grip.status_code & 0x3F), "gripper fault")
        grip_on = bool(grip.foc_status.driver_enable_status)
        if live:
            require(not grip_on, "powered gripper. Do not put fingers in rings")
            require(
                all(enabled) and int(status.ctrl_mode) == 1 and int(status.mode_feedback) == 6,
                "expected six enabled axes and MIT/CAN feedback",
            )
        return Sample(
            vector(q),
            gap,
            enabled,
            int(status.ctrl_mode),
            int(status.mode_feedback),
            min(ts),
            ts,
            grip_on,
            float(stamp),
            raw_gap,
            status_stamp,
            int(status.motion_status) == 0,
            teach,
        )


def describe(s, model):
    print(
        "q (deg)",
        np.round(np.rad2deg(s.q), 2),
        "width (mm)",
        round(s.gap * 1000, 2),
        "arm drives",
        s.enabled,
        "gripper powered",
        s.grip_on,
        "control/motion",
        s.control,
        s.motion,
    )
    print("estimated static torque (Nm)", np.round(model.gravity(s.q, s.gap), 3))
    print("原厂示教已结束。" if s.teach == 2 else "原厂示教未启动。",
          "控制来源", {0: "待机", 1: "CAN", 2: "示教结束后仍保留原控制来源"}[s.control],
          "到位反馈", "已到位" if s.at_target else "未到位")
    if s.grip_on:
        print("Keep hands clear. Gripper must be passive and disabled before practice.")


def timing_probe(mon, model, n=400, *, quiet=False):
    """Shadow the feedback, gravity and schedule only. No motor object or writes."""
    periods = []
    ages = []
    skews = []
    changed = np.zeros(3, dtype=int)
    last = mon.read()
    origin = tick = time.perf_counter()
    for _ in range(n):
        wait = tick + PERIOD - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        now = time.perf_counter()
        dt = now - tick
        tick = now
        require(0.0005 <= dt <= 0.030, f"preflight period {dt * 1000:.2f} ms. No motor commands")
        s = mon.read()
        model.validate(s.q, s.gap)
        age = (wall_ns() * 1e-9) - s.stamp
        require(
            -0.003 <= age < 0.035 and time.perf_counter() - now < 0.015,
            "preflight feedback/compute deadline",
        )
        delta = np.subtract(s.stamps, last.stamps)
        require(np.all(delta >= 0), "nonmonotonic CAN time")
        changed += delta > 0
        periods.append(dt)
        ages.append(age)
        skews.append(max(s.stamps) - s.stamp)
        last = s
    elapsed = tick - origin
    require(np.all(changed > 0), "feedback not advancing")
    if quiet:
        return last
    print("Read-only preflight (no transmit load):", n, "cycles,", round(n / elapsed, 1), "Hz")
    print(
        "cycle ms p50/p99/max",
        np.round(np.percentile(periods, [50, 99, 100]) * 1000, 2),
        "max feedback age/skew ms",
        np.round([max(ages) * 1000, max(skews) * 1000], 2),
    )
    print("joint pair updates observed per s (12/34/56)", np.round(changed / elapsed, 1))
    return last


class StartMotion(Guard):
    """Only the first stillness test may return to the local confirmation prompt."""

    def __init__(self, lo, hi, elapsed):
        span = np.rad2deg(hi - lo)
        axis = int(np.argmax(span))
        limit = float(np.rad2deg(STILL_RAD))
        self.details = dict(elapsed_s=elapsed, window_s=STILL_SECONDS, limit_deg=limit,
                            min_deg=np.rad2deg(lo).tolist(), max_deg=np.rad2deg(hi).tolist(),
                            range_deg=span.tolist(), largest_joint=axis + 1)
        super().__init__(
            f"启动前未停稳。{elapsed:.3f} 秒内 J{axis + 1} 角度变化范围 {span[axis]:.4f}°，"
            f"要求连续 {STILL_SECONDS:g} 秒内各轴变化均小于 {limit:.4f}°。"
        )


def ready(mon, model, enable, *, prepare=False, reference=None):
    start = time.perf_counter()
    first = mon.read()
    lo = hi = first.q
    while True:
        s = mon.read()
        model.validate(s.q, s.gap)
        require(
            not s.grip_on and s.enabled == [not enable] * 6,
            "expected gripper OFF and all joints " + ("disabled" if enable else "enabled"),
        )
        if prepare and not enable and needs_transfer(first):
            require((s.control, s.teach, s.motion) == (first.control, first.teach, first.motion)
                    and s.motion in (0, 1, 2, 3), "接管前控制状态发生变化或模式不适用")
        elif not enable:
            require(
                s.control == 1 and s.motion == 1 and s.at_target,
                "尚未确认 CAN MoveJ 到位，未进入 MIT",
            )
        else:
            require(s.control in (0, 1), "请在待机或 CAN 状态逐轴使能")
        if reference is not None:
            check_hold(s, reference)
        require(abs(s.gap - first.gap) < 0.002, "gripper moving")
        lo = np.minimum(lo, s.q)
        hi = np.maximum(hi, s.q)
        elapsed = time.perf_counter() - start
        if np.max(hi - lo) >= STILL_RAD:
            failure = StartMotion(lo, hi, elapsed)
            if reference is not None:
                raise Guard(f"CAN 原位保持后复查失败。{failure}") from failure
            raise failure
        if elapsed > STILL_SECONDS:
            break
        time.sleep(PERIOD)
    require(min(np.subtract(s.stamps, first.stamps)) > 0.45, "stale joint pair")
    return s


def check_hold(s, reference):
    require(all(s.enabled) and not s.grip_on, "原位保持时六轴或夹爪使能发生变化")
    delta = abs(s.q - reference.q)
    if np.max(delta) >= STILL_RAD:
        j = int(np.argmax(delta))
        raise Guard(f"切换控制来源时 J{j+1} 偏移 {np.rad2deg(delta[j]):.4f}°，请检查独立支撑")
    require(abs(s.gap - reference.gap) < 0.002, "切换控制来源时夹爪开度变化，请检查独立支撑")


def transfer(arm, mon, model, gate, initial, *, trace=None, exiting=False):
    """Confirm controller-side position hold. Normal MIT exit never goes via standby."""
    sample = initial
    for target in ([0, 1] if not exiting and initial.control == 2 else [1]):
        command = sample
        gate.prepare_mode(arm, sample, exiting=exiting)
        sent = wall_ns() * 1e-9
        if trace is not None:
            trace.append(dict(phase="exit" if exiting else "start",
                              request="standby" if target == 0 else "CAN MoveJ",
                              sent_s=sent, q_deg=np.rad2deg(command.q).tolist()))
        deadline = time.perf_counter() + (1.0 if target == 0 else 2.0)
        previous = sample.control
        while time.perf_counter() < deadline:
            time.sleep(PERIOD)
            sample = mon.read()
            fresh_ack = min(sample.status_stamp, sample.stamp, sample.grip_stamp) > sent
            if trace is not None:
                trace.append(dict(status_s=sample.status_stamp, joint_s=sample.stamp,
                                  gripper_s=sample.grip_stamp, fresh=fresh_ack,
                                  control=sample.control, motion=sample.motion,
                                  teach=sample.teach, at_target=sample.at_target,
                                  q_deg=np.rad2deg(sample.q).tolist()))
            check_hold(sample, initial)
            model.validate(sample.q, sample.gap)
            if exiting:
                require(sample.control == 1 and sample.motion in (1, 6), "退出时控制模式异常")
                if sample.motion == 6:
                    require(wall_ns() * 1e-9 - sent < 0.030, "未及时确认退出 MIT")
                    continue
            require(sample.control in (previous, target) and sample.motion in (0, 1, 2, 3),
                    "切换时出现意外控制模式")
            if sample.control != target:
                continue
            previous = target
            if not fresh_ack:
                continue
            if target == 0 or (sample.motion == 1 and sample.at_target):
                break
        else:
            if sample.control != target:
                why = "未切到待机" if target == 0 else "控制器未确认切换到 CAN"
            elif min(sample.status_stamp, sample.stamp, sample.grip_stamp) <= sent:
                why = "缺少指令发出后的新状态、关节或夹爪反馈"
            elif sample.motion != 1:
                why = "CAN 已确认，MoveJ 模式未确认"
            else:
                err = float(np.max(np.abs(np.rad2deg(sample.q - command.q))))
                why = f"CAN MoveJ 已确认，控制器未报告到位，最大关节偏差 {err:.4f}°"
            detail = "退出保持未确认" if exiting else "未进入 MIT"
            raise Guard(f"{why} (ctrl={sample.control}, mode={sample.motion})，{detail}")
    stable = ready(mon, model, False, reference=initial)
    if trace is not None:
        trace.append(dict(confirmed="exit_hold" if exiting else "start_hold",
                          status_s=stable.status_stamp, q_deg=np.rad2deg(stable.q).tolist(),
                          enabled=stable.enabled, at_target=stable.at_target))
    return stable


def send(arm, c):
    for x in [c.ref, c.kp, c.kd, c.ff]:
        vector(x)
    require(
        np.all(abs(c.ff) < TAU_MAX)
        and np.all((c.kp >= 0) & (c.kp <= 50))
        and np.all((c.kd > 0) & (c.kd <= 4.1)),
        "invalid command envelope",
    )
    for i in range(6):
        arm.move_mit(
            joint_index=i + 1,
            p_des=float(c.ref[i]),
            v_des=0.0,
            kp=float(c.kp[i]),
            kd=float(c.kd[i]),
            t_ff=float(c.ff[i]),
        )


def enter(arm, mon, model, enable, s):
    # Explicitly supported handoff only. Never drive a home/zero trajectory.
    loop = Guide(model)
    c = loop.step(s.q, s.gap, PERIOD)
    require((wall_ns() * 1e-9) - s.stamp < 0.035, "initial frame expired")
    last = time.perf_counter()
    switched_wall = wall_ns() * 1e-9
    arm.set_motion_mode("mit")
    send(arm, c)
    if enable:
        # Never use the default/broadcast index. Index 7 is ambiguous in the SDK.
        for axis in range(1, 7):
            arm.enable(joint_index=axis)
    start = time.perf_counter()
    while time.perf_counter() - start < 0.6:
        time.sleep(PERIOD)
        now = mon.read()
        tick = time.perf_counter()
        require(tick - last < 0.030, "handoff deadline missed")
        last = tick
        require(
            now.control in (0, 1) and not now.grip_on and np.max(abs(now.q - s.q)) < 0.016,
            "unsafe movement or gripper enabled during handoff",
        )
        if (
            now.control == 1
            and now.motion == 6
            and all(now.enabled)
            and now.status_stamp > switched_wall
        ):
            mon.read(live=True)
            return loop
        send(arm, c)
    raise Guard("MIT mode or drive enable not acknowledged")


@contextmanager
def keyboard():
    import termios, tty, select

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)

        def get():
            if not select.select([fd], [], [], 0.0)[0]:
                return ""
            c = os.read(fd, 1)
            require(c not in (b"", b"\x04", b"\x1b"), "console closed / ESC")
            return c.decode("ascii", errors="ignore").lower()

        yield get
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def run_loop(arm, mon, loop, key, writer, duration, *, teach=False, hold_on_exit=False):
    notice = getattr(writer, "notice", print)
    start = last = time.perf_counter()
    target = start + PERIOD
    old = ""
    idx = 0
    expired = False
    previous = None
    # T requests automatic drag only after an uninterrupted, stable LOCK.
    pending = teach
    closing = None
    lo = hi = loop.ref if teach else None
    while True:
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        now = time.perf_counter()
        dt = now - last
        last = now
        target = now + PERIOD
        s = mon.read(live=True)
        wall = wall_ns()
        host = host_ns()
        k = key()
        requested = k == "q" and closing is None
        if requested:
            if hasattr(writer, "quit"):
                writer.quit(host)
            if not hold_on_exit:
                return
            pending = False
            closing = s
            quiet_since = now
            low = high = s.q
            notice("已结束录制，正在锁定当前位置并确认六轴保持。请继续独立托稳。")
        if closing is not None:
            k = " " if requested else ""
            low, high = np.minimum(low, s.q), np.maximum(high, s.q)
            if np.max(high - low) >= STILL_RAD or abs(s.gap - closing.gap) >= 0.002:
                low = high = s.q
                quiet_since = now
                closing = s
        elif now - start >= duration:
            k = "" if expired else " "
            if not expired:
                notice("已到时限，保持锁定。撤手并独立托稳后按 Q。")
            expired = True
        if pending:
            lo, hi = np.minimum(lo, s.q), np.maximum(hi, s.q)
            if k == " " or expired:
                pending = False
            elif np.max(hi - lo) >= STILL_RAD:
                pending = False
                k = ""
                notice("LOCK 时检测到位移，保持锁定。请检查支撑，异常立即物理急停。")
            elif now - start >= STILL_SECONDS:
                pending = False
                k = "a"
            else:
                k = ""
        if previous is not None:
            require(
                all(a >= b for a, b in zip(s.stamps, previous.stamps)), "CAN time moved backwards"
            )
            require(s.grip_stamp >= previous.grip_stamp, "gripper clock moved backwards")
            require(abs(s.gap - previous.gap) < 0.010, "gripper feedback jump")
        previous = s
        c = loop.step(s.q, s.gap, dt, k)
        require(
            (wall_ns() * 1e-9) - s.stamp < 0.035 and time.perf_counter() - now < 0.015,
            "expired command",
        )
        send(arm, c)
        if (closing is not None and now - quiet_since >= STILL_SECONDS
                and min(np.subtract(s.stamps, closing.stamps)) > 0.45):
            require(c.mode == "LOCK", "退出前未锁定")
            return s
        if old != c.mode:
            if teach and c.mode == "HOLD" and old == "LOCK":
                notice("示教就绪  HOLD  |  R 开始/结束录制  |  空格锁定  |  托稳后 Q 退出")
            else:
                notice(f"{now - start:6.2f}s  {c.mode}")
            old = c.mode
        if hasattr(writer, "add"):
            writer.add(row(host, wall, now - start, s, c, loop.dq), k, expired)
        elif idx % 2 == 0:
            writer.writerow([now - start, *s.stamps, s.gap, c.mode, *s.q, *loop.dq, *c.ref, *c.ff])
        idx += 1


def stop(arm):
    # This request is not a safety-rated stop. Loss of power or CAN can cause a fall.
    requested = wall_ns() * 1e-9
    arm.electronic_emergency_stop()
    time.sleep(0.06)
    packet = arm.get_arm_status()
    now = wall_ns() * 1e-9
    require(
        packet is not None
        and requested < packet.timestamp <= now
        and now - packet.timestamp <= 0.1
        and int(packet.msg.arm_status) == 1,
        "STOP UNCONFIRMED. 立即托稳并使用独立物理急停，不能确认电子停止。",
    )
    print("电子停止已收到新反馈，继续独立托稳。")


def wait_teach_key():
    # Enter cbreak mode before printing the prompt. Discard queued keystrokes.
    with keyboard() as key:
        print("T 进入示教，Q 取消。按 T 会接管六轴，等待“示教就绪”再拖动或按 R。", flush=True)
        while True:
            k = key()
            if k:
                require(k == "t", "已取消，未发出接管指令")
                return
            time.sleep(0.02)


def practice(arm, mon, model, args, gate, journal=None):
    require(sys.stdin.isatty(), "an interactive local console is required")
    hold_on_exit = getattr(args, "arm", None) == "B"
    prepare = hold_on_exit and not args.enable
    print("空载、独立防坠支撑、物理急停就绪、停稳并撤手。切换可能产生运动，异常请立即物理急停。")
    print(f"{args.seconds:g} 秒后锁定。请先独立托稳再按 Q。")
    if hold_on_exit:
        print("Q 请求切回控制器原位保持并保留使能。故障或交接失败时可能下坠。")
    if not prepare:
        print("启动进入 LOCK。A 自动拖动，空格锁定，R 开始或结束录制。")
    failures = 0
    while True:
        if prepare:
            wait_teach_key()
        else:
            try:
                reply = input("To start, type PIPER-X SUPPORTED: ").strip()
            except EOFError:
                reply = ""
            require(reply == "PIPER-X SUPPORTED", "已取消，未发出接管指令")
        require(journal is not None, "dual camera capture required")
        journal.cam.verify()
        require(not journal.worker_error, "recording writer unavailable")
        station_link = getattr(args, "link", None)
        if station_link:
            require(station.resolve(args.info) == station_link, "USB-CAN 在确认时发生变化")
        with keyboard() as key:
            try:
                s = ready(mon, model, args.enable, prepare=prepare)
            except StartMotion as exc:
                failures += 1
                save_json(journal.root / f"startup_motion_{failures:02d}.json", exc.details)
                if not prepare:
                    raise
                print(exc, "本次未发出接管指令。")
                print("保持独立支撑，排除晃动或下滑后可重新按 T。")
                continue
            journal.cam.verify()
            trace = []
            held = False
            gate.live = True
            gate.enable = args.enable
            try:
                if prepare and needs_transfer(s):
                    s = transfer(arm, mon, model, gate, s, trace=trace)
                    journal.cam.verify()
                loop = enter(arm, mon, model, args.enable, s)
                gate.enable = False
                final = run_loop(arm, mon, loop, key, journal, args.seconds,
                                 teach=prepare, hold_on_exit=hold_on_exit)
                if hold_on_exit:
                    require(final is not None, "退出时缺少锁定姿态")
                    transfer(arm, mon, model, gate, final, trace=trace, exiting=True)
                    held = True
                    print("已确认 CAN MoveJ 原位保持和六轴使能。退出后设备仍带动力，请保持独立支撑。")
            finally:
                try:
                    if not held:
                        stop(arm)
                except BaseException as err:
                    print("电子停止发送或确认失败，立即托稳并使用物理急停。", err, file=sys.stderr)
                    raise
                finally:
                    if trace:
                        try:
                            save_json(journal.root / "handoff.json", trace)
                        except OSError as err:
                            print("无法保存接管记录", err, file=sys.stderr)
            return


def interrupt(*args):
    raise KeyboardInterrupt


def connect(a, model, journal=None) -> None:
    """Query first. Open the exact profile, then query again before any mode change."""
    import fcntl

    channel = a.link["channel"]
    with open("/tmp/piperx_r3_" + channel + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGHUP, interrupt)
        probe, _ = arm_factory(channel, "v189")
        try:
            station.bind(probe, a.info, a.link)
            TxGate(probe)
            time.sleep(0.6)
            code = firmware_code(probe, quiet=a.live)
        finally:
            probe.disconnect()
        fw = ALLOWED[code]
        arm, grip = arm_factory(channel, fw)
        mon = Monitor(arm, grip, a.closed_mm)
        try:
            station.bind(arm, a.info, a.link)
            gate = TxGate(arm)
            time.sleep(0.7)
            require(firmware_code(arm, quiet=a.live) == code, "controller changed during configuration")
            s = mon.read()
            if not a.live:
                print("R4 / wrist g", round(1000 * model.mass, 2), round(1000 * model.camera_mass, 2))
                describe(s, model)
            model.validate(s.q, s.gap)
            s = timing_probe(mon, model, quiet=a.live)
            if a.live:
                require(journal is not None, "camera journal unavailable")
                if a.arm == "B" and not a.enable:
                    require(not s.grip_on, "夹爪仍使能，不能手动示教")
                    require(all(s.enabled), "六轴未全部使能，未接管")
                    require(needs_transfer(s) or (s.control == 1 and s.motion == 1 and s.at_target),
                            f"尚未就绪 (ctrl={s.control}, mode={s.motion}, 到位={s.at_target})")
                save_json(
                    journal.root / "driver.json",
                    dict(
                        firmware=code,
                        profile=fw,
                        can_transport=a.link,
                        requested_enable=a.enable,
                        gravity_scale=model.factor.tolist(),
                        period_s=PERIOD,
                    ),
                )
                practice(arm, mon, model, a, gate, journal)
            else:
                print("诊断结束。只查询固件和状态，未发送动作。")
                if s.grip_on:
                    print("夹爪仍使能，禁止将手指伸入。空载、托稳、撤手后可单独运行 --disable-gripper。")
                elif not any(s.enabled):
                    print("已观察到六轴关闭。需独立防坠支撑和现场确认，禁止直接接管。")
                elif all(s.enabled) and s.control == 1 and s.motion == 1 and s.at_target:
                    print("已观察到六轴使能，处于 CAN MoveJ 到位。仍需核实现场安全条件。")
                elif a.arm == "B" and all(s.enabled) and needs_transfer(s):
                    ready(mon, model, False, prepare=True)
                    print("六轴已使能并停稳，夹爪已失能。B --live 现场确认后可请求切换到 CAN 并原位保持。")
                else:
                    print("未满足接管条件，检查六轴状态与控制来源。")
        finally:
            arm.disconnect()


def capture(a, cfg: dict, model) -> None:
    """Start the selected session, finalize datasets after releasing the hardware."""
    from passive import Feedback, read, record, socket

    kind = "live" if a.live else "passive"
    if a.live and a.arm == "B" and not a.enable:
        # Report an existing stop before starting cameras or querying firmware.
        with socket(a.info, a.link) as bus:
            initial, _, _ = read(bus, Feedback(a.closed_mm), warm=True)
        model.validate(initial.q, initial.gap)
    root = new_session(a.output, kind, cfg)
    print("本次记录", root, flush=True)
    try:
        with Cameras(root, a.info["serials"], models=a.info["models"]) as camera:
            with Journal(root, camera) as journal:
                if a.live:
                    connect(a, model, journal)
                else:
                    save_json(root / "driver.json", dict(can_transport=a.link, mode="receive_only"))
                    with socket(a.info, a.link) as bus, keyboard() as key:
                        record(bus, journal, key, a.seconds, a.closed_mm)
    except BaseException:
        print("请先独立托稳机械臂并确认现场安全。原始记录位于", root, file=sys.stderr)
        raise
    if not camera.ok:
        print("相机进程异常，仅尝试导出此前完整的段落。保留原始数据。")
    if a.live:
        from inspect_log import inspect

        try:
            inspect(journal.log, model)
        except Exception as err:
            print("控制日志分析未完成", err)
    if journal.events:
        from align import finish

        reports = finish(root)
        if any(r["alignment"] != "PASS" for r in reports):
            raise SystemExit("部分段落未通过验收。请查看 quality.json 和原始文件。")
    else:
        print("未录制片段。日志保存在", root)
    if journal.issue:
        raise SystemExit("采集异常 " + journal.issue)
    require(camera.ok, "camera worker failed. Keep raw session for inspection")


def parser():
    ap = argparse.ArgumentParser(
        description="PiPER-X 示教采集。默认离线，不操作设备。", allow_abbrev=False
    )
    ap.add_argument(
        "arm",
        nargs="?",
        type=str.upper,
        choices=("A", "B"),
        help="A 单管，B 整盒，任何设备操作都须指定",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--status", action="store_true", help="只读本机工位信息与接口名，不打开 CAN 和相机"
    )
    mode.add_argument("--setup", action="store_true", help="保存实测重量、重心、闭合零偏")
    mode.add_argument(
        "--disable-gripper", action="store_true",
        help="机旁确认空载后单独失能夹爪并验证反馈，不切换或控制六轴",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="双相机预览、12 秒开度、固件和 CAN 定时检查，不发运动指令",
    )
    mode.add_argument("--diagnose", action="store_true", help="仅查询固件与 CAN 状态")
    mode.add_argument("--range", action="store_true", help="被动监听 12 秒原始夹爪开度，不发 CAN")
    mode.add_argument("--check-cameras", action="store_true", help="只保存两张相机预览，不开 CAN")
    mode.add_argument("--record", action="store_true", help="只听 CAN 并采集双相机，不接管机械臂")
    mode.add_argument("--live", action="store_true", help="现场监督 MIT 拖动示教，可能产生运动")
    mode.add_argument("--demo", action="store_true", help="合成数据离线自检，默认")
    ap.add_argument(
        "--enable", action="store_true", help="仅在已独立托稳且六轴都禁用时，明确请求逐轴上电"
    )
    ap.add_argument(
        "--closed-mm",
        type=float,
        help="仅 --record 时使用的实测夹面闭合读数 mm，不能覆盖已保存的零偏",
    )
    ap.add_argument("--channel", help="可选的额外接口名校验，不能覆盖工位绑定")
    ap.add_argument(
        "--seconds", type=float, default=300.0, help="录制时限，MIT 模式到时进入 LOCK 等待操作者"
    )
    ap.add_argument("--output", type=Path, help="可选数据父目录")
    ap.add_argument("--config", type=Path, help="指定当前臂的本地参数")
    ap.add_argument("--trim", type=Path, help="经复核的同一安装配置微调文件")
    return ap


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    require(a.closed_mm is None or a.record, "--closed-mm 仅用于 --record，不修改安装参数或控制器")
    require(not a.enable or a.live, "--enable requires --live")
    require(5 <= a.seconds <= 1800, "choose 5..1800 s")
    require(not a.trim or a.live or a.diagnose or a.check, "--trim 仅适用于动力模型")
    if a.status:
        station.report()
        return
    if a.disable_gripper:
        from gripper_off import disable_gripper

        disable_gripper(station.profile(a.arm), a.channel)
        return
    devices = a.live or a.check or a.diagnose or a.check_cameras or a.range or a.record
    if not devices and not a.setup:
        from synthetic import demo

        print("离线合成测试，不打开相机或 CAN。")
        print(
            demo(
                a.output or ROOT / "validation" / "demo",
                info=station.profile(a.arm) if a.arm else None,
            )
            / "episode_0001"
            / "Review.html"
        )
        return
    a.info = station.profile(a.arm)
    print(f"{a.arm} 臂 · {a.info['role']} · 正在检查设备" if a.live else station.describe_station(a.info))
    a.config = a.config or ROOT / f"installation_{a.arm}.local.json"
    if a.setup:
        configure(a.config, a.info)
        return
    if a.live:
        station.local_console()
    if a.record:
        require(sys.stdin.isatty(), "只采集模式需要可按 R/Q 的交互终端")
    require(sys.platform == "linux", "native Linux SocketCAN only")
    a.output = a.output or ROOT / "sessions" / a.arm
    cfg = load(a.config, required=a.live, info=a.info, allow_estimate=a.live and a.arm == "B")
    if cfg is not None and not cfg["measured"]:
        print(f"使用试验配置，R4 {cfg['mass_g']:g} g，腕部 {cfg['camera_g']:g} g，"
              f"仿真重心 {cfg['camera_mm']} mm，暂定零偏 {cfg['closed_mm']:g} mm。")
        if a.live:
            print("重心和零偏未实测，可能产生漂移或意外运动。请先空载检查 LOCK，异常立即物理急停。")
        if a.record:
            # Do not turn the draft zero into a calibration or block --closed-mm.
            cfg = None
    if a.closed_mm is not None:
        zero = check_closed(a.closed_mm)
        require(
            cfg is None or cfg.get("closed_mm", 0.0) == zero,
            "与本臂保存的闭合读数不符，请核对后重新 --setup",
        )
        if cfg is None:
            cfg = dict(a.info, closed_mm=zero)
    a.closed_mm = (cfg or {}).get("closed_mm", 0.0)
    if not a.check_cameras:
        a.link = station.resolve(a.info, a.channel)
        if not a.live:
            print("本次 USB 绑定", a.link)
    with station.lease(a.arm, a.check or a.check_cameras or a.record or a.live):
        if a.check_cameras or a.check:
            root = new_session(a.output, "camera_check", a.info)
            with Cameras(root, a.info["serials"], models=a.info["models"]) as camera:
                time.sleep(0.4)
                camera.verify()
            require(camera.ok, "camera shutdown problem")
            print("请核对腕部和外部画面", root / "wrist.jpg", root / "global.jpg")
            if a.check_cameras:
                return
        if a.range or a.check:
            from passive import measure

            measure(a.info, a.link, a.closed_mm)
            if a.range:
                return
        if a.record:
            capture(a, cfg or a.info, None)
            return
        if cfg is None:
            print("尚未称重。诊断以示例质量计算重力矩，不会启用电机。")
        factors = [1.0] * 6
        if a.trim:
            data = json.loads(a.trim.read_text(encoding="utf8"))
            require(cfg and data.get("installation") == cfg, "trim installation mismatch")
            factors = data["factor"]
            require(max(abs(vector(factors) - 1)) <= 0.022501, "unsupported trim")
        model = make_model(cfg or {**EXAMPLE, **a.info}, factors)
        if a.live:
            capture(a, cfg, model)
        else:
            connect(a, model)


if __name__ == "__main__":
    try:
        main()
    except (
        Guard,
        KeyboardInterrupt,
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as e:
        sys.exit(f"已停止。{e or 'interrupted'} 若已连接实机，请独立托稳并确认物理停止。")
