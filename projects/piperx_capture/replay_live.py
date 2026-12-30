"""Opt-in B-arm SDK transport. No automatic homing, enabling, takeover or release."""
import select
import signal
import sys
import time

import numpy as np

from . import live
from .episode import Take
from .pickup_worker import load_backend
from .replay_control import State, finalize, force_ok, play
from .reset import GRASP_FORCE_THRESHOLD_N
from .reset_worker import read_arm
from .signals import ADAPTER, GRIP, NS, joints_at_frame


def check_floor(plan, vp):
    """Same ground-plane margin as P5 reset. Does not model boxes or obstacles."""
    model, hulls = vp.box_cycle.collision_model()
    minimum = np.inf
    for i, (q, mm) in enumerate(zip(plan.q, plan.gap, strict=True)):
        frames = model.transforms([*q, mm*.001])
        for link in hulls:
            if link in ("base_link", "link1"):
                continue
            z = vp.box_cycle.world_vertices(link, frames, hulls)[:, 2].min()
            if not np.isfinite(z) or z < .010:
                raise ValueError(f"第 {i} 步 {link} 底面净空不足或几何异常")
            minimum = min(minimum, z)
    return float(minimum)


class ArmPort:
    now = staticmethod(time.monotonic_ns)

    def __init__(self, rig, arm, take):
        self.rig, self.arm, self.take = rig, arm, take

    def wait_until(self, deadline):
        time.sleep(max(0., (deadline-self.now())/NS))

    def check(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            raise RuntimeError("操作者请求停止或终端断开")
        if self.take.error:
            raise self.take.error
        _, latest, reason = self.rig.snapshot()
        if reason:
            raise RuntimeError(reason)
        return latest

    def read(self):
        read_arm(self.arm)
        data = self.check()
        grip = data[GRIP]
        return State(np.asarray(joints_at_frame(data)), grip.values[0]*1000,
                     grip.values[3], grip.stamp)

    def joints(self, q):
        self.check()
        self.arm.send_joints(q.tolist())

    def gripper(self, gap, drive):
        if self.take.reference:
            raise RuntimeError("参考采集不允许写入夹爪")
        self.check()
        if not (0 <= gap <= 90 and .2 <= drive <= 1):
            raise ValueError("开度或驱动力超出回放范围")
        self.arm.write_command(self.arm.gripper.move_gripper_m, value=gap/1000, force=drive)


def check_start(plan, q, mm, force):
    if np.max(abs(q-plan.q[0])) > .005 or abs(mm-plan.gap[0]) > 1.5:
        raise ValueError("当前关节或夹爪与示教起点不符，不自动移动到起点")
    if plan.contact[0]:
        if not force_ok(force, plan.contact[0]):
            raise ValueError("起点持盒力与示教不符")
    elif abs(force) >= GRASP_FORCE_THRESHOLD_N:
        raise ValueError("示教从空爪开始，当前可能持物")


def drive(vp, arm, rig, guard, plan, config, folder):
    control = vp.ExpertStop(check_transport=guard)
    take = Take(folder, config, replay=True, reference=plan.reference, reserve_training=False)
    port = ArmPort(rig, arm, take)
    trace, completed = [], False
    try:
        rig.attach(take)
        try:
            with control.attached(arm):
                time.sleep(.3)
                check_start(plan, *read_arm(arm, stationary=True))
                port.check()
                arm.write_command(arm.robot.set_speed_percent, 10)
                play(plan, port, trace)
                control.request()
        except vp.ExpertStopped:
            if not (control.report or {}).get("confirmed"):
                raise RuntimeError("回放结束时未确认原位保持")
        if not (control.report or {}).get("confirmed"):
            raise RuntimeError("回放结束时未确认原位保持")
        time.sleep(.3)
        state = port.read()
        if (np.max(abs(state.q-plan.q[-1])) > .005 or abs(state.gap-plan.gap[-1]) > 1.5
                or (plan.reference and abs(state.force) >= GRASP_FORCE_THRESHOLD_N)
                or (plan.contact[-1] and not force_ok(state.force, plan.contact[-1]))):
            raise ValueError("保持后实际终点与示教不符")
        completed = True
    finally:
        rig.detach()
        if control.dispatched and not (control.report or {}).get("confirmed"):
            print("未确认原位保持，请立即检查现场。", file=sys.stderr, flush=True)
        report = finalize(take, plan, trace, completed=completed and not rig.error,
                          hold=control.report)
    if rig.error:
        raise rig.error
    return report


def execute(plan, folder, config):
    if plan.simulated or config.get("sim") is not False or config.get("adapter") != ADAPTER:
        raise ValueError("实机需要 B 臂真实示教和工位标定")
    if not sys.stdin.isatty():
        raise ValueError("实机回放必须在现场交互终端确认")
    vp = load_backend()
    from tube_box_transfer.hardware.piper_can import connected_piper, driver_lease
    if plan.reference:
        from .d455_match import check_geometry
        import h5py
        import json
        with h5py.File(plan.source) as f:
            check_geometry(json.loads(f.attrs["calibration"]), config)
        print("D455 空爪参考。请清空运动范围内的物件，保持相机和背景固定。不下发夹爪指令。")
    print(f"来源 {plan.source}，起点 {plan.q[0]} rad。请检查工作区、防护和急停。")
    print("实机将驱动 B 臂并同步录像。运行时按回车请求停止，软件停止不能替代急停。")
    # No motion while waiting at the prompt. The arm must already be enabled in CAN mode.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    with driver_lease(), live.open_rig(config, replay=True, top_only=plan.reference) as rig:
        task = vp.load_task("place_on_table")
        verify = vp.box_cycle.bind_box_station(task, cameras=False)
        if task["can_port"] != live.CHANNEL or task["can_transport"]["serial"] != ADAPTER:
            raise ValueError("工位未绑定 B 臂 can1")
        guard = vp.box_cycle.box_write_guard(task)
        end = time.monotonic()+8
        while True:
            _, latest, reason = rig.snapshot()
            if not reason:
                break
            if time.monotonic() > end:
                raise RuntimeError(reason)
            time.sleep(.05)
        width, _, _, force = latest[GRIP].values
        if plan.reference:
            if not 0 <= width <= .090:
                raise ValueError("当前空爪宽度超出范围")
            plan.gap[:] = width*1000
        check_start(plan, np.array(joints_at_frame(latest)), width*1000, force)
        minimum = check_floor(plan, vp)
        print(f"当前开度 {width*1000:.2f} mm，模型最低净空 {minimum*1000:.1f} mm。"
              "仅检查基座底面，未验证周边碰撞。")
        token = "D455 B" if plan.reference else "REPLAY B"
        if input(f"确认工位安全并执行请输入 {token}，其他输入取消。\n") != token:
            raise RuntimeError("已取消")
        verify(task)
        with connected_piper(live.CHANNEL, verify_binding=lambda:verify(task)) as arm:
            check_start(plan, *read_arm(arm, stationary=True))
            return drive(vp, arm, rig, guard, plan, config, folder)
