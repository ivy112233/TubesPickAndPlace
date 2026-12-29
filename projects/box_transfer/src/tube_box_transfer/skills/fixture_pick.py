"""Fixture pickup and handover for the fixed Piper X fixture, in base_link coordinates."""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Literal

from scipy.spatial.transform import Rotation

from common.diagnostics import TaskError

from ..diagnostics import get_logger
from ..motion.fixture_kinematics import (
    ORIENTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M, TCP_OFFSET,
    fixture_ik, fixture_line, offset_pose, tcp_pose,
)
from ..motion.teaching import Point
from . import ArmState

logger = get_logger(__name__)
DEFAULT_APPROACH_MM_BY_SIDE = {"right": 100.0, "left": 95.0}
P0_RISE_M = 0.050
P5_RISE_M = 0.050
LEFT_BOX_Y_OFFSET_M = 0.190
BoxSide = Literal["right", "left"]


@dataclass(frozen=True)
class FixturePlan:
    overhead: Point
    approach: Point
    insert: Point
    lift: Point
    handover: Point
    overhead_joints_rad: tuple[float, ...]


def offline_joint_limits():
    from pyAgxArm import PiperFW, create_agx_arm_config

    config = create_agx_arm_config(
        robot="piper_x", comm="can", channel="can0", firmeware_version=PiperFW.V189
    )
    return config["joint_limits"]


def solve_waypoint(solver, point, seed):
    try:
        return tuple(solver.solve(offset_pose(tcp_pose(point), -TCP_OFFSET[2]), [seed]).tolist())
    except TaskError as exc:
        if exc.code != "eaik_no_solution":
            raise
        raise ValueError(
            f"{point.name} 无法求得满足 Piper X 关节限位的逆解。"
            "请核实预抓取点净空，并用 --approach-offset-mm 指定合适的后退距离。"
        ) from exc


def check_fixture_lines(plan: FixturePlan):
    """Preflight the nominal P1, P2, P4 and P5 paths before connecting to hardware."""
    solver = fixture_ik(offline_joint_limits())
    descent = fixture_line(solver, plan.overhead, plan.approach, plan.overhead_joints_rad)
    insertion = fixture_line(solver, plan.approach, plan.insert, descent.joints_rad[-1])
    lift = fixture_line(solver, plan.insert, plan.lift, insertion.joints_rad[-1])
    handover = fixture_line(solver, plan.lift, plan.handover, lift.joints_rad[-1])
    return descent, insertion, lift, handover


def plan_pick(
    path: Path, *, approach_offset_mm: float | None = None,
    side: BoxSide = "right",
) -> FixturePlan:
    if side not in DEFAULT_APPROACH_MM_BY_SIDE:
        raise ValueError("盒位必须是 right 或 left")
    if approach_offset_mm is None:
        approach_offset_mm = DEFAULT_APPROACH_MM_BY_SIDE[side]
    if not math.isfinite(approach_offset_mm) or approach_offset_mm <= 0:
        raise ValueError("P1 后退距离应为正数（mm）")
    record = json.loads(path.read_text())
    expected = (1, "piper_x", "base_link", "piper_x", "/box_arm")
    keys = ("schema_version", "backend", "frame", "tool", "namespace")
    if tuple(record.get(k) for k in keys) != expected:
        raise ValueError("需要 /box_arm 的 Piper X 真机 base_link 示教文件")
    if len(record["points"]) != 2:
        raise ValueError("需要同一次采集的伸入夹紧点和提升点")
    first, second = (Point(**row) for row in record["points"])
    x, y, z = first.xyz_m
    bx, by, bz = second.xyz_m
    midpoint_y = by + LEFT_BOX_Y_OFFSET_M / 2
    if side == "left":
        y += LEFT_BOX_Y_OFFSET_M
        by += LEFT_BOX_Y_OFFSET_M
    if bz <= z:
        raise ValueError("第二个示教点应高于第一个点")
    approach = Point("P1", (x - approach_offset_mm / 1000, y, z), first.quat_xyzw)
    overhead = Point("P0", (*approach.xyz_m[:2], z + P0_RISE_M), first.quat_xyzw)
    feedback = record["feedback"][0]
    samples = dict(zip(feedback["joint_names"], feedback["positions"]))
    limits = offline_joint_limits()
    solver = fixture_ik(limits)
    seed = [samples[name] for name in limits]
    approach_joints = solve_waypoint(solver, approach, seed)
    overhead_joints = solve_waypoint(solver, overhead, approach_joints)
    lift = Point("P4", (bx, by, bz + 0.030), second.quat_xyzw)
    return FixturePlan(
        overhead,
        approach,
        Point("P2", (x, y, z), first.quat_xyzw),
        lift,
        replace(lift, name="P5", xyz_m=(bx, midpoint_y, lift.xyz_m[2] + P5_RISE_M)),
        overhead_joints,
    )


class FixturePickup:
    def __init__(self, arm, plan: FixturePlan, *, confirm_holding=None, on_stage=None):
        self.arm = arm
        self.plan = plan
        self.on_stage = on_stage
        self.confirm_holding = confirm_holding

    def wait(self, label, predicate, timeout=30.0, *, remaining_error=None):
        best_error = remaining_error() if remaining_error is not None else None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.arm.poll()
            block = self.arm.motion_block()
            if block:
                raise ValueError(f"{label} · {block}")
            if predicate():
                return
            if remaining_error is not None:
                error = remaining_error()
                if best_error - error >= 1:
                    best_error = error
                    deadline = time.monotonic() + timeout
            time.sleep(0.01)
        point = self.arm.observed()
        raise TimeoutError(
            f"{label} 超时，实测 XYZ(m)={point.xyz_m}，"
            f"夹爪={self.arm.gripper_width_mm():.1f} mm，后续阶段已取消"
        )

    def gripper_enabled(self):
        self.arm.gripper_width_mm()  # Validate feedback freshness.
        status = self.arm.gripper_status
        faults = {
            "driver_error_status": "驱动错误",
            "driver_overcurrent": "驱动过流",
            "voltage_too_low": "电压过低",
            "driver_overheating": "驱动过热",
            "motor_overheating": "电机过热",
        }
        active = [label for flag, label in faults.items() if getattr(status, flag)]
        if active:
            raise ValueError("夹爪故障：" + "、".join(active))
        return status.driver_enable_status

    def check_gripper(self):
        if not self.gripper_enabled():
            raise ValueError("夹爪未使能")

    def move(self, point, grip_ok=None, *, joints_rad=None):
        if self.on_stage:
            self.on_stage(point.name)
        target_rotation = Rotation.from_quat(point.quat_xyzw)

        def orientation_error(actual):
            return (target_rotation.inv() * Rotation.from_quat(actual.quat_xyzw)).magnitude()

        report_progress = point.name in ("P4", "P5")
        phase = "持盒斜向抬升" if point.name == "P5" else "直线抬升"
        next_report = 0.0

        def report_pose(label):
            actual = self.arm.observed()
            xyz = ", ".join(f"{v * 1000:.1f}" for v in actual.xyz_m)
            distance_mm = 1000 * math.dist(actual.xyz_m, point.xyz_m)
            angle_deg = math.degrees(orientation_error(actual))
            logger.debug("%s · %s · 实测 TCP XYZ(mm)=(%s)，距 %s %.1f mm，姿态误差 %.2f°，关节静止=%s",
                         point.name, label, xyz, point.name, distance_mm, angle_deg, self.arm.joints_still())

        def check_feedback():
            nonlocal next_report
            self.check_gripper()
            if grip_ok is not None and not grip_ok():
                raise ValueError(f"{point.name} · 夹爪开度偏离预期")

            if report_progress:
                now = time.monotonic()
                if now >= next_report:
                    report_pose(phase)
                    next_report = now + 1.0

        start = self.arm.observed()
        if report_progress:
            report_pose("准备直线路径")
        target_mm = tuple(round(v * 1000, 2) for v in point.xyz_m)
        if joints_rad is None:
            logger.info("%s · EAIK 直线运动至 TCP XYZ(mm)=%s", point.name, target_mm)
            self.arm.follow_linear(point, check_feedback)
        else:
            self.arm.command_joints(point, joints_rad)
            logger.info("%s · 已发送 MoveJ 目标 TCP XYZ(mm)=%s", point.name, target_mm)

        phase = "确认到位与停稳"
        next_report = 0.0

        def remaining_error():
            # Count progress in units of the existing arrival tolerances so
            # feedback jitter alone cannot extend the deadline repeatedly.
            actual = self.arm.observed()
            return max(
                math.dist(actual.xyz_m, point.xyz_m) / POSITION_TOLERANCE_M,
                orientation_error(actual) / ORIENTATION_TOLERANCE_RAD,
            )

        def arrived():
            check_feedback()
            if remaining_error() > 1 or not self.arm.joints_still():
                return False
            if self.arm.target is not None:
                return self.arm.accept_feedback()
            return True

        try:
            self.wait(point.name, arrived, remaining_error=remaining_error)
        except TimeoutError as exc:
            actual = self.arm.observed()
            displacement_mm = math.dist(start.xyz_m, actual.xyz_m) * 1000
            remaining_mm = math.dist(actual.xyz_m, point.xyz_m) * 1000
            status = self.arm.arm_status
            raise TimeoutError(
                f"{exc}。TCP 相对起点位移 {displacement_mm:.1f} mm，"
                f"距目标 {remaining_mm:.1f} mm，姿态误差 {math.degrees(orientation_error(actual)):.2f}°，"
                f"关节静止={self.arm.joints_still()}，"
                f"arm_status={status.arm_status}，motion_status={status.motion_status}"
            ) from exc

        if report_progress:
            report_pose("已停稳，进入 P5" if point.name == "P4" else "交接位已停稳")

    def pick_from_fixture(self, start: ArmState, fixture_id: str) -> ArmState:
        if fixture_id != "base" or start.holding != "empty":
            raise ValueError("本轨迹需要空爪且盒座为 base")
        if self.on_stage:
            self.on_stage("prepare_pick")
        self.arm.ensure_can_control()
        if not self.arm.ready_for_next() or not self.arm.joints_still():
            raise ValueError("请先停稳机械臂")
        logger.info("P0 · 张开至 90 mm")
        self.arm.set_gripper_width(90)

        def opened():
            if not self.gripper_enabled():
                return False
            return abs(self.arm.gripper_width_mm() - 90) <= 2

        self.wait("张开夹爪", opened)
        self.move(self.plan.overhead, opened, joints_rad=self.plan.overhead_joints_rad)
        self.move(self.plan.approach, opened)
        self.move(self.plan.insert, opened)
        logger.info("P3 · 原位夹紧至 50 mm")
        if self.on_stage:
            self.on_stage("P3")
        self.arm.set_gripper_width(50)
        lift_after = time.monotonic() + 0.5

        def dwell_complete():
            self.check_gripper()
            self.arm.observed()
            return time.monotonic() >= lift_after and self.arm.ready_for_next()

        self.wait("P4 起步等待（夹紧停留和关节就绪）", dwell_complete)
        self.move(self.plan.lift)
        self.move(self.plan.handover)
        result = measured_state(self.arm, "unknown")
        if self.confirm_holding and self.confirm_holding():
            return replace(result, holding="held")
        return result


def measured_state(arm, holding) -> ArmState:
    p = arm.observed()
    f = arm.feedback()
    joints = dict(zip(f["joint_names"], f["positions"]))
    return ArmState(
        tuple(tcp_pose(p)),
        tuple(joints[f"joint{i}"] for i in range(1, 7)),
        arm.gripper_width_mm() / 1000,
        holding,
        f["pose_stamp_s"],
    )
