"""Single-use B-arm reset process. Stage changes require distinct operator commands."""
import argparse
from contextlib import ExitStack
import math
import os
import select
import signal
import socket
import struct
import time
from uuid import UUID

import numpy as np

from . import live, p5, reset, signals
from .pickup_worker import load_backend, notify, check_cancel


def receive(request, allowed, *, trim_sequence=None):
    raw = os.read(0, 256)
    if not raw or raw == b"STOP\n":
        raise RuntimeError("已请求停止或工作台失去连接")
    # Reject batched commands and commands for a previous stage or request.
    for action in allowed:
        if raw == f"{action} {request}\n".encode():
            return action
    if trim_sequence is not None and raw.startswith(b"TRIM "):
        fields = raw.split()
        if len(fields) == 6:
            angles = reset.trim_angles([float(v) for v in fields[2:5]])
            command = reset.trim_command(trim_sequence, angles)
            if raw == f"{command} {request}\n".encode():
                return angles
    if trim_sequence is not None and raw.startswith(b"POSE "):
        fields = raw.split()
        if len(fields) == 9:
            position = reset.position_mm([float(v) for v in fields[2:5]])
            angles = reset.trim_angles([float(v) for v in fields[5:8]])
            command = reset.trim_command(trim_sequence, angles, position)
            if raw == f"{command} {request}\n".encode():
                return (*position, *angles)
    raise ValueError("复位阶段或请求不匹配")


def passive_start():
    """No SDK connection, enable, claw or motion commands during preview."""
    with ExitStack() as stack:
        bus = live.receiver(stack)
        latest = {}
        deadline = time.monotonic()+4
        anchor = None
        last = 0
        while time.monotonic() < deadline:
            check_cancel()
            try:
                key, length, payload = struct.unpack("=IB3x8s", bus.recv(16))
            except socket.timeout:
                continue
            if length != 8 or key not in signals.IDS:
                raise ValueError("复位预检收到无效 CAN 帧")
            now = time.monotonic_ns()
            latest[key] = signals.Sample(now, signals.decode(key, payload))
            if key != signals.GRIP or len(latest) != len(signals.IDS):
                continue
            signals.validate(latest, now, calibration=True)
            ctrl, state, teach, _ = latest[signals.STATUS].values
            if state != 0 or (ctrl, teach) not in ((0,0), (0,2), (2,2), (1,0), (1,2)):
                raise ValueError("请先结束示教或回放，待空爪停稳")
            q = np.array(signals.joints_at_frame(latest))
            width = latest[key].values[0]*1000
            force = int.from_bytes(payload[4:6], "big", signed=True)/1000
            empty(width, force)
            if (anchor is None or np.max(abs(q-anchor[1])) > math.radians(.2)
                    or abs(width-anchor[2]) > 1 or now-last > 100_000_000):
                anchor = now, q, width
            last = now
            if now-anchor[0] >= 200_000_000:
                return q, width
    raise TimeoutError("未收到连续、完整、停稳的 B 臂反馈")


def empty(width, force):
    if (not (0 <= width <= reset.OPEN_MAX+2 and math.isfinite(force))
            or (48 <= width <= 60 and abs(force) >= reset.GRASP_FORCE_THRESHOLD_N)):
        raise ValueError("夹爪可能持盒或反馈无效。请先核对空爪状态")


def read_arm(arm, *, stationary=False, enabled=True):
    arm.poll()
    if arm.controller_fault() or arm.arm_status.teach_status not in (0,2):
        raise ValueError("控制器状态异常或示教尚未结束")
    if enabled and arm.motion_block():
        raise ValueError(arm.motion_block())
    arm.observed()
    if stationary and not arm.joints_still():
        raise ValueError("六轴未保持静止")
    q = np.asarray(arm.joints.msg, dtype=float)
    width = arm.gripper_width_mm()
    force = arm.grip.msg.force
    status = arm.gripper_status
    if (arm.grip.msg.mode != "width" or not 0 <= width <= 92 or not math.isfinite(force)
            or q.shape != (6,) or not np.isfinite(q).all() or status.driver_error_status
            or status.driver_overcurrent or status.voltage_too_low or status.driver_overheating
            or status.motor_overheating or status.sensor_status):
        raise ValueError("夹爪未处于开度模式、存在故障或反馈无效")
    return q, width, force


def stable_start(arm, start, gap, *, enabled=True):
    q, width, force = read_arm(arm, stationary=True, enabled=enabled)
    empty(width, force)
    if np.max(abs(q-start)) > .005 or abs(width-gap) > 1:
        raise ValueError("起始位置或开度在预检后发生变化，请重新预检")
    return q, width


def follow(arm, target, start, end, gap):
    steps = reset.reference(start, end)
    last = start
    arm.write_command(arm.robot.set_speed_percent, 10)
    for step in steps:
        deadline = time.monotonic()+4
        while True:
            check_cancel()
            tick = time.monotonic()
            q, width, force = read_arm(arm)
            empty(width, force)
            if np.max(abs(last-q)) > .04 or abs(width-gap) > 2:
                raise ValueError("空爪复位路径跟随或夹爪反馈异常")
            if np.max(abs(step-q)) <= reset.LEAD:
                arm.send_joints(step.tolist())
                last = step
                time.sleep(max(0., tick+1/reset.RATE-time.monotonic()))
                break
            if tick >= deadline:
                raise TimeoutError("关节跟随超时")
            time.sleep(.01)
    arm.still_since = None
    deadline = time.monotonic()+5
    while time.monotonic() < deadline:
        check_cancel()
        q, width, force = read_arm(arm)
        empty(width, force)
        dist, angle = target.error(q)
        if arm.joints_still() and arm.ready_for_next() and reset.within_tolerance(dist, angle):
            return
        time.sleep(.01)
    reason = "停稳或控制器就绪未确认" if reset.within_tolerance(dist, angle) else "位姿超限"
    raise TimeoutError(f"P5 未确认到位（{reason}），误差 {dist:.3f} mm、{angle:.3f}°。要求{reset.tolerance_text()}")


def move(vp, arm, task, planner, target, end, origin, gap, guard, *, previous=None):
    # ExpertStop holds actual joint feedback even on cancellation or a motion error.
    control = vp.ExpertStop(check_transport=guard)
    try:
        with control.attached(arm):
            if previous is None:
                stable_start(arm, origin, gap, enabled=False)
                check_cancel()
                vp.box_cycle.ready_for_cycle(arm, live.CHANNEL)
            start, width = stable_start(arm, origin, gap)
            if previous is not None:
                # Only trim the already-held empty arm, never retake control or change IK branch.
                previous.check(start)
                if np.max(np.abs(end-start)) > .15:
                    raise ValueError("微调关节跨度过大，请核对当前位姿")
            planner.screen(start, end, width)
            arm.wait_for_feedback(live.CHANNEL)
            vp.box_cycle.verify_box_binding(task)
            current, _ = stable_start(arm, start, width)
            if previous is not None:
                previous.check(current)
                if not arm.ready_for_next():
                    raise ValueError("微调前未确认控制器就绪")
            check_cancel()
            follow(arm, target, start, end, width)
            control.request()
    except vp.ExpertStopped:
        if not (control.report or {}).get("confirmed"):
            raise RuntimeError("原位保持未确认")
    if not (control.report or {}).get("confirmed"):
        raise ValueError("未确认六轴停稳和保持")
    target.check(control.report["feedback_rad"])
    arm.wait_for_feedback(live.CHANNEL)


class Loading:
    """Permit explicit pose trims while empty. Lock all motion except grasp before loading."""
    def __init__(self, arm, planner, target, guard, *, task=None):
        self.task = task
        self.trims = []
        self.arm, self.planner, self.target, self.guard = arm, planner, target, guard

    def read(self):
        self.guard()
        q, width, force = read_arm(self.arm, stationary=True)
        self.target.check(q)
        return q, width, force

    def adjust(self, width_mm, *, grasp=False):
        if (type(width_mm) is not int or not reset.OPEN_MIN <= width_mm <= reset.OPEN_MAX
                or (grasp and width_mm != reset.GRASP)):
            raise ValueError("不允许的夹爪目标")
        q, start, force = self.read()
        if grasp and start < reset.LOAD_MIN:
            raise ValueError("装盒开度不足")
        self.planner.check_width(q, start, width_mm)
        _, gap, force = self.read()
        if abs(start-gap) > 1:
            raise ValueError("调爪前开度发生变化")
        if not grasp:
            empty(gap, force)
        check_cancel()
        self.guard()
        # Command only the gripper. Width is supplied in mm, the driver takes metres.
        self.arm.gripper.move_gripper_m(value=width_mm/1000, force=1.0)
        issued = time.time()
        deadline = time.monotonic()+5
        since = None
        while time.monotonic() < deadline:
            check_cancel()
            q, gap, force = self.read()
            stamp = self.arm.grip.timestamp
            if grasp:
                if stamp > issued:
                    notify("sample", gap=gap, force_n=force)
                ready = 51 <= gap <= 57.5 and force < -reset.GRASP_FORCE_THRESHOLD_N
            else:
                ready = abs(width_mm-gap) <= 1.0
            if stamp > issued and ready and self.arm.gripper_status.driver_enable_status:
                if since is None or abs(gap-anchor) > .4:
                    since, anchor = stamp, gap
                if stamp-since >= .2:
                    return q, gap
            else:
                since = None
            time.sleep(.02)
        raise TimeoutError("未确认持盒，保持支承并检查实物" if grasp else "未确认夹爪开度停稳")

    def arrival(self, state, **details):
        q, width, force = self.read()
        empty(width, force)
        delta, dist, angle = self.target.measure(q)
        sample = dict(joints_rad=q.tolist(), delta_xyz_mm=delta.tolist(),
                      error_mm=dist, error_deg=angle, **details)
        notify(state, gap=width, mm=dist, deg=angle, delta_xyz_mm=sample["delta_xyz_mm"], **details)
        return sample

    def trim(self, angles, position=None):
        angles = reset.trim_angles(angles)
        planned = reset.planned_position(self.target.number)
        last_xyz = tuple(self.trims[-1]["offset_xyz_mm"]) if self.trims else planned
        last_angles = tuple(self.trims[-1]["trim_deg"]) if self.trims else reset.NO_TRIM
        if position is None and last_xyz != planned:
            raise ValueError("已调位置，微调指令必须包含当前 ΔXYZ 目标")
        xyz = planned if position is None else reset.position_mm(position)
        if self.task is None or (xyz, angles) == (last_xyz, last_angles):
            raise ValueError("微调未绑定当前工位或目标未改变")
        target = reset.trimmed_goal(self.target.number, angles, xyz)
        end = self.planner.solve(target)
        check_cancel()
        start, width, force = self.read()
        empty(width, force)
        move(self.planner.vp, self.arm, self.task, self.planner, target, end, start, width,
             self.guard, previous=self.target)
        check_cancel()
        self.target = target
        self.trims.append(self.arrival("trimmed", trim_deg=list(angles), offset_xyz_mm=list(xyz),
                                       sequence=len(self.trims)+1))

    def run(self, request):
        # Keep the first empty-arm measurement relative to the unmodified plan.
        arrival = self.arrival("arrived")
        target_width = None
        locked = False
        next_update = 0.
        while True:
            q, gap, force = self.read()
            if time.monotonic() >= next_update:
                notify("sample", gap=gap)
                next_update = time.monotonic()+.25
            if target_width is not None and abs(gap-target_width) > 1.5:
                raise ValueError("夹爪偏离指定装盒开度")
            if not select.select([0], [], [], .04)[0]:
                continue
            if locked:
                receive(request, ["GRASP"])
                q, gap = self.adjust(reset.GRASP, grasp=True)
                dist, angle = self.target.check(q)
                details = (dict(trim_deg=self.trims[-1]["trim_deg"], trim_history=self.trims,
                                offset_xyz_mm=self.trims[-1]["offset_xyz_mm"]) if self.trims else {})
                return dict(kind="reset", request=request, plan_id=p5.PLAN_ID, trial=self.target.number,
                            can_port=live.CHANNEL, hold_confirmed=True, loaded=True,
                            target_xyz_mm=self.target.xyz.tolist(), target_quat_xyzw=self.target.rotation.as_quat().tolist(),
                            arrival=arrival, position_tolerance_mm=reset.MAX_MM, orientation_tolerance_deg=reset.MAX_DEG,
                            held_joints_rad=q.tolist(), gap_mm=gap, loading_width_mm=target_width,
                            grasp_command_mm=reset.GRASP, grasp_force_threshold_n=reset.GRASP_FORCE_THRESHOLD_N,
                            error_mm=dist, error_deg=angle, **details)
            widths = [f"WIDTH {w}" for w in range(reset.OPEN_MIN, reset.OPEN_MAX+1)]
            action = receive(request, ["LOCK", *widths], trim_sequence=len(self.trims)+1)
            if isinstance(action, tuple):
                if len(action) == 6:
                    self.trim(action[3:], position=action[:3])
                else:
                    self.trim(action)
            elif action == "LOCK":
                if (target_width is None or target_width < reset.LOAD_MIN or gap < reset.LOAD_MIN
                        or not self.arm.gripper_status.driver_enable_status):
                    raise ValueError("尚未确认装盒开度")
                locked = True
                notify("locked", gap=gap)
            else:
                target_width = int(action.split()[1])
                _, gap = self.adjust(target_width)
                notify("adjusted", gap=gap, width=target_width)


def session(vp, planner, target, end, request):
    from tube_box_transfer.hardware.piper_can import connected_piper, driver_lease
    import record_real as station
    with live.lease(external_driver=True), driver_lease():
        live.resolve()
        task = vp.load_task("place_on_table")
        verify = vp.box_cycle.bind_box_station(task, cameras=False)
        if task["can_port"] != live.CHANNEL or task["can_transport"]["serial"] != signals.ADAPTER:
            raise ValueError("未绑定 B 臂 can1")
        specs = station.camera_specs("B", None)
        if {v["serial"] for v in specs.values()} != set(signals.SERIALS.values()):
            raise ValueError("工位三相机配置不符")
        station.verify_cameras(specs)
        guard = vp.box_cycle.box_write_guard(task)
        origin, gap = passive_start()
        planner.screen(origin, end, gap)
        verify(task)
        notify("ready", gap=gap, seconds=len(reset.reference(origin,end))/reset.RATE)
        receive(request, ["GO"])
        check_cancel()
        verify(task)
        with connected_piper(live.CHANNEL, verify_binding=lambda:verify(task)) as arm:
            move(vp, arm, task, planner, target, end, origin, gap, guard)
            check_cancel()
            data = Loading(arm, planner, target, guard, task=task).run(request)
            verify(task)
            reset.validate_handover(data, target.number, request)
    return data


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--trial", type=int, required=True, choices=range(19,55))
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--request", type=lambda s:UUID(s).hex)
    cli.add_argument("--grasp-mm", type=int)
    args = cli.parse_args()
    # An already open GUI can still display the previous command after an update.
    if not args.offline and args.grasp_mm != reset.GRASP:
        raise ValueError("工作台与复位程序的夹持目标不一致，请关闭并重新打开工作台")
    target = reset.goal(args.trial)
    vp = load_backend()
    planner = reset.Planner(vp)
    end = planner.solve(target)
    if args.offline:
        planner.screen(np.zeros(6), end, 90)
        notify("offline_ok", xyz_mm=target.xyz.tolist(), joints=end.tolist())
        return
    data = session(vp, planner, target, end, args.request)
    notify("released", evidence=data)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        notify("error", reason=str(exc) or type(exc).__name__)
        raise SystemExit(1)
