"""Continuous automatic or stepped manual insertion from a measured central upright hold, without reloading."""

import json
from pathlib import Path
import select
import sys
import termios
import time
from dataclasses import replace

import numpy as np

from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from ..recording.central_pick import (CONTACT_INTERVAL_S, CONTACT_MIN_N, CONTACT_SAMPLES,
                                      CentralPickEvidence)
from ..recording.motor_telemetry import InsertionTelemetry
from ..recording.storage import atomic_json
from tube_sorting.common.kinematics.kinematics import rotation_error_rad, vertical_pose, vertical_tilt_rad
from tube_sorting.common.kinematics.model import PiperModel
from tube_sorting.common.motion.service import Transport
from .central_auto import (OPEN_WIDTH_M, RELEASE_WIDTH_M, RELEASE_Z_M, VERTICAL_Z_TOL_M,
                           check_station, check_width, insertion_speeds)
from .central_heights import ALIGN_Z_M, BASE_RISE_MM, GRIP_Z_MM, SERVO_Z_M
from .central_hover import _linear_plan
from .central_upright import load_hover, physical_tcp
from .errors import ExecutionCancelled
from .types import RobotSnapshot, finite_vector

# Manual stepping and endpoint tolerance are independent of continuous automatic insertion.
STEP_M = .002
ARRIVAL_M = .001
SPEED_PERCENT = 3
PRESS_Z_M = .236
LIFT_CLEARANCE_M = .015
LIFT_COMMAND_M = .017
EMPTY_RESET_RECHECK_S = .5
# Use the driver's existing 0.6 s stationary observation window to detect lack of progress.
PROGRESS_WINDOW_S = .6
PROGRESS_M = .001
STOP_SAMPLES = 3


def _release_z_ok(z, *, reference=RELEASE_Z_M):
    # Allow a short descent, never extend the original lower bound.
    return reference - ARRIVAL_M - 1e-12 <= z <= reference + VERTICAL_Z_TOL_M + 1e-12


def _arrived(xyz, goal, *, vertical, inserting):
    delta = np.asarray(xyz[:3]) - goal[:3]
    if not vertical:
        return np.linalg.norm(delta) <= ARRIVAL_M
    z_ok = _release_z_ok(xyz[2]) if inserting else abs(delta[2]) <= VERTICAL_Z_TOL_M + 1e-12
    return z_ok and np.linalg.norm(delta[:2]) <= ARRIVAL_M + 1e-12


class _InsertionMonitor:
    """Watch net descent until a fresh controller stop, never authorize release."""

    def __init__(self, start_z, goal, stable_delta):
        self.start_z = self.progress_z = start_z
        self.progress_time = None
        self.goal = np.asarray(goal[:3])
        self.stable_delta = stable_delta
        self.started = False
        self.stopped = []
        self.diagnostic = {}

    def observe(self, row):
        xyz = np.asarray(row["flange_pose"][:3])
        now = row["captured_at"]
        status = row.get("motion") or {}
        valid = (row["fresh"] and status.get("status_fresh") and status.get("status_advanced")
                 and status.get("arm_status") == status.get("err_code") == 0)
        motion = status.get("motion_status") if valid else None
        if motion == 1 or self.start_z - xyz[2] >= PROGRESS_M:
            self.started = True
        if self.progress_time is None or self.progress_z - xyz[2] >= PROGRESS_M:
            self.progress_z, self.progress_time = xyz[2], now

        # Ignore initial idle frames. A resumed move keeps the original progress clock.
        if self.started and motion == 0:
            self._observe_stop(xyz)
            return
        self.stopped.clear()
        elapsed = now - self.progress_time
        self.diagnostic = dict(state="descending" if self.started else "starting",
                               progress_elapsed_s=elapsed, progress_z_m=self.progress_z)
        if elapsed >= PROGRESS_WINDOW_S:
            self.diagnostic["state"] = "descent_stalled"
            raise ValueError("连续插管下降停滞，保持夹持")

    def _observe_stop(self, xyz):
        if any(np.linalg.norm(xyz - old) > self.stable_delta for old in self.stopped):
            self.stopped.clear()
        self.stopped.append(xyz.copy())
        self.stopped = self.stopped[-STOP_SAMPLES:]
        delta = xyz - self.goal
        error = float(np.linalg.norm(delta))
        self.diagnostic = dict(state="settling", stopped_samples=len(self.stopped),
                               xy_error_mm=float(np.linalg.norm(delta[:2]) * 1000),
                               z_error_mm=float(delta[2] * 1000), position_error_mm=error * 1000)
        if len(self.stopped) < STOP_SAMPLES:
            return
        if not _arrived(xyz, self.goal, vertical=True, inserting=True):
            self.diagnostic["state"] = "stopped_short"
            raise ValueError(f"连续插管停稳后未到位，三维误差 {error * 1000:.3f} mm，保持夹持")
        self.diagnostic["state"] = "stopped_in_tolerance"



def _check_axis(pose, ctx):
    p = finite_vector(pose, 6, "insertion flange")
    tcp = physical_tcp(p, ctx["offset"])
    if (vertical_tilt_rad(p) > ctx["angle_tol"]
            or rotation_error_rad(p[3:], ctx["axis"][3:]) > ctx["angle_tol"]
            or np.linalg.norm(tcp[:2] - ctx["xy"]) > ctx["pos_tol"]
            or not ctx["floor"] <= p[2] <= ctx.get("ceiling", ALIGN_Z_M + ctx["pos_tol"])):
        raise ValueError("插管位姿偏离对中轴线或超出高度范围，停止")


def load_upright(config, root: Path, *, automatic: dict | None = None) -> tuple[dict, dict, RobotSnapshot]:
    root = root.resolve()
    record = json.loads((root / "run_report.json").read_text())
    if (record["mode"] != "execute" or record["status"] != "completed"
            or record["phase"] != "upright_complete_hold" or not record["motion_requested"]
            or not record["hardware_operated"] or record["base_rise_mm"] != BASE_RISE_MM
            or not record["final_hold"]["requested"] or record["placement_executed"]
            or record["release_command_started"] or record["gripper_command_sent"]
            or (root / "release_started.json").exists()):
        raise ValueError("只能从本次实机下降对中成功且未松爪的记录继续")
    source = checked_reference(record["source"], root)
    if record.get("automatic") != automatic:
        raise ValueError("对中记录与本次运行模式不一致")
    dest, settings, hover = load_hover(source.parent.parent, config, automatic=automatic)
    if (source != source.parent.parent / "pick/run_report.json"
            or record["slot"] != dest["slot"] or record["aligned_pose"] != dest["aligned_pose"]
            or record["hover_mode"] != dest["hover_mode"]):
        raise ValueError("悬停、对中或目标槽记录不一致")
    checked_reference(record["image"], root)
    refinement = record.get("refinement") or {}
    if (refinement.get("status") != "refined" or refinement.get("box_id") != 2
            or refinement.get("slot") != dest["slot"]):
        raise ValueError("持管近景未能复核盒 2 目标槽，保持夹持，不启动插管")
    if automatic and automatic.get("loaded_servo"):
        from .central_upright import ALIGN_XY_TOL_M
        review = record["loaded_verification"]
        if (record["loaded_alignment"] != dest["loaded_alignment"] or review["slot"] != dest["slot"]
                or review["reference"] != dest["loaded_alignment"]["reference"]
                or not review["verify"] or not review["passed"]
                or np.linalg.norm(finite_vector(review["residual_xy_m"], 2, "loaded XY")) > ALIGN_XY_TOL_M):
            raise ValueError("持管视觉对中未通过，不插管")
        checked_reference(review["measurement"], root)
        if automatic.get("tube_slot"):
            from tube_sorting.visual_servo.workflow.tube_slot import restore_target
            xy = restore_target(record, root, dest, automatic, ALIGN_XY_TOL_M)
            dest["physical_tcp_xyz_m"][:2] = xy.tolist()
    pick = json.loads(source.read_text())["settings"]
    if pick["grip_flange_z_m"] != GRIP_Z_MM / 1000 or pick["target_flange_z_m"] != SERVO_Z_M:
        raise ValueError("抓取高度与当前中央码配置不一致")
    saved = RobotSnapshot(**record["final_feedback"])
    width = pick["grasp"]["align_width_m"]
    if width != OPEN_WIDTH_M or not 0 < saved.gripper_m < width - settings["gripper_tolerance_m"]:
        raise ValueError("夹爪记录与本次持管及张爪开度不符")
    arm = config["arm"]
    tol = arm["motion_position_tolerance_m"]
    offset = dest["tcp_offset_flange_m"]
    grid_z = finite_vector(dest["prior"]["base_xyz_m"], 3, "slot")[2]
    # Never command below the pick level. Also keep the nominal tool point
    # above the surveyed divider, with a full motion tolerance on each bound.
    floor = max(GRIP_Z_MM / 1000, grid_z + offset[2] + tol)
    clearance = float(record["estimated_clearance_mm" if automatic else "measured_clearance_mm"]) / 1000
    entry_z = dest["estimated_entry_z_m"] if automatic else hover.tcp_pose[2] - clearance
    if automatic and "rack_batch" in automatic:
        # The upper entry bound protects the approach, the lower one protects release.
        entry_z = min(entry_z, automatic["release_entry_lower_m"])
    if automatic and (not floor + tol <= RELEASE_Z_M < entry_z - tol - VERTICAL_Z_TOL_M
                      or not abs(saved.gripper_m - automatic["held_width_m"]) <= automatic["width_tol_m"]):
        raise ValueError("自动松爪高度或持管开度超限")
    if (not np.isfinite(clearance) or not 0 < record["clearance_required_mm"] / 1000 < clearance
            or abs(saved.tcp_pose[2] - ALIGN_Z_M) > tol
            or not floor + tol < entry_z < saved.tcp_pose[2]):
        raise ValueError("净空或高度记录不支持分步插管")
    axis = vertical_pose(saved.tcp_pose)
    ctx = dict(slot=dest["slot"], axis=axis, xy=np.asarray(dest["physical_tcp_xyz_m"][:2]),
               offset=offset, floor=floor, min_target=floor + tol, entry_z=entry_z,
               pos_tol=tol, angle_tol=arm["motion_orientation_tolerance_rad"],
               joint_tol=arm["joint_tolerance_rad"], width_tol=settings["gripper_tolerance_m"],
               open_width=width, held_width=saved.gripper_m, force=settings["gripper_force_n"],
               source_sha=record["source"]["sha256"])
    if automatic:
        ctx.update(automatic=automatic, min_target=RELEASE_Z_M, open_width=RELEASE_WIDTH_M)
    _check_axis(saved.tcp_pose, ctx)
    return ctx, settings, saved


def _plan(transport, start, ctx, z):
    goal = ctx["axis"].copy()
    goal[2] = z
    if not ctx["min_target"] <= z <= ctx.get("high_target", ctx["axis"][2]):
        raise ValueError("插管目标超出预检高度")
    plan = _linear_plan(transport, start.tcp_pose, start.joint_rad, goal, keep_vertical=True)
    for p in plan["tcp_path"]:
        _check_axis(p, ctx)
    return plan


def _read_action(devices, prompt):
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    print(prompt, flush=True)
    while True:
        devices.check()
        if select.select([sys.stdin], [], [], .1)[0]:
            return sys.stdin.readline().strip().upper()


def _verify(devices, previous, ctx, width):
    now = devices.verify_pose(previous.tcp_pose, width)
    _check_axis(now.tcp_pose, ctx)
    if (np.max(np.abs(now.joint_rad - previous.joint_rad)) > ctx["joint_tol"]
            or np.linalg.norm(now.tcp_pose[:3] - previous.tcp_pose[:3]) > ARRIVAL_M
            or abs(now.gripper_m - width) > ctx["width_tol"]):
        raise ValueError("与上次停稳位姿或夹爪开度不符，禁止续跑")
    return now


def _move(devices, transport, ctx, start, z, width, evidence, name, output, *, timeout_s=None):
    plan = _plan(transport, start, ctx, z)
    goal = np.array(plan["tcp_path"][-1])
    inserting = bool(ctx.get("automatic")) and name.startswith("down_")
    vertical = inserting or (bool(ctx.get("automatic")) and name in ("lift_after_release", "press_retreat", "retreat"))
    # The driver accepts one radius. Always enforce the tighter axis limits on feedback below.
    driver_tol = float(np.hypot(ARRIVAL_M, VERTICAL_Z_TOL_M)) + 1e-12 if vertical else ARRIVAL_M
    if vertical:
        plan.update(arrival_xy_m=ARRIVAL_M, arrival_z_m=VERTICAL_Z_TOL_M,
                    arrival_z_below_m=ARRIVAL_M if inserting else VERTICAL_Z_TOL_M)
    speed = SPEED_PERCENT
    if ctx.get("automatic"):
        key = "insert_descent_speed_percent" if inserting else "post_release_speed_percent"
        speed = insertion_speeds(ctx["automatic"])[key]
    if timeout_s is None:
        key = "place_approach_timeout_s" if z < start.tcp_pose[2] else "motion_timeout_s"
        timeout_s = transport.config["arm"][key]
    plan.update(speed_percent=speed, timeout_s=timeout_s)
    atomic_json(output / f"{name}_plan.json", plan)
    low, high = sorted((start.tcp_pose[2], z))

    best_z = start.tcp_pose[2]
    monitor = _InsertionMonitor(best_z, goal, transport.config["arm"]["motion_stable_delta_m"]) if inserting else None

    def progress():
        nonlocal best_z
        evidence.record(name, target_z_m=z)
        row = evidence.samples[-1]
        pose = row["flange_pose"]
        _check_axis(pose, ctx)
        if name == "press_down" and pose[2] < PRESS_Z_M - ARRIVAL_M:
            raise ValueError("低于按压目标高度容差")
        if inserting:
            check_width(row, ctx["automatic"])
            force = row["force_n"]
            if not row["fresh"] or force is None or not np.isfinite(force) or abs(force) < CONTACT_MIN_N:
                raise ValueError("连续插管夹持反馈失效或夹持力不足")
            if pose[2] < RELEASE_Z_M - ARRIVAL_M:
                raise ValueError("低于自动松爪高度容差")
            best_z = min(best_z, pose[2])
            if pose[2] > best_z + ARRIVAL_M:
                raise ValueError("连续插管发生反向位移，停止")
            monitor.observe(row)
        if not abs(row["width_m"] - width) <= ctx["width_tol"]:
            raise ValueError("运动中夹爪开度偏离本步起始开度")
        if not low - ARRIVAL_M <= pose[2] <= high + ARRIVAL_M:
            raise ValueError("超出本步 Z 行程")

    try:
        transport.execute_prepared(plan, speed, tolerance_m=driver_tol,
                                   timeout_s=timeout_s, progress_callback=progress)
    except Exception as error:
        rows = [row for row in evidence.samples if row["phase"] == name]
        atomic_json(output / "motion_failure.json", dict(
            step=name, target_z_m=z, start_z_m=start.tcp_pose[2], driver_tolerance_m=driver_tol,
            arrival_xy_m=plan.get("arrival_xy_m"), arrival_z_m=plan.get("arrival_z_m"),
            arrival_z_below_m=plan.get("arrival_z_below_m"),
            insertion_monitor=monitor.diagnostic if monitor else None,
            latest_feedback=rows[-1] if rows else None, error=str(error)))
        raise
    actual = devices.verify_pose(goal, width)
    _check_axis(actual.tcp_pose, ctx)
    if not _arrived(actual.tcp_pose, goal, vertical=vertical, inserting=inserting):
        raise ValueError("未到达本步目标，停止")
    # The automatic descent has a single full checkpoint immediately before release,
    # after the actual endpoint has passed return-path preflight.
    if not inserting:
        evidence.checkpoint(name, goal, width)
        if ctx.get("automatic") and width != 0.:
            check_station(evidence.samples, name, ctx["automatic"], open_width_m=width)
    settled = _verify(devices, actual, ctx, width)
    if not _arrived(settled.tcp_pose, goal, vertical=vertical, inserting=inserting):
        raise ValueError("停稳后偏离本步目标，停止")
    return settled


def _press_context(transport, ctx, released, *, output=None):
    """Precheck all three vertical segments from the actual release, before closing."""
    from ..pressing.placement_press import press_plan

    if (not ctx["floor"] + ctx["pos_tol"] <= PRESS_Z_M < released.tcp_pose[2]
            or not _release_z_ok(released.tcp_pose[2])):
        raise ValueError("按压高度或松爪实测高度超限")
    # Command relative to the measured release. Keep the original +17 mm upper bound.
    options = dict(flange_z_m=PRESS_Z_M, lift_m=LIFT_COMMAND_M)
    axis = vertical_pose(released.tcp_pose)
    poses = press_plan(axis, released.tcp_pose, options)
    high = float(poses[0][1][2])
    post = dict(ctx, axis=axis, high_target=high, ceiling=high, min_target=PRESS_Z_M)
    plans = {}
    start = released
    for name, goal in poses:
        segment = _plan(transport, start, post, float(goal[2]))
        plans[name] = segment
        start = replace(start, tcp_pose=segment["tcp_path"][-1], joint_rad=segment["joint_path"][-1])
    if output is not None:
        atomic_json(output / "press_precheck.json", plans)
    return post


class EmptyResetTimeout(ValueError):
    """Fresh feedback was available but did not settle within the reset window."""


def _wait_for_empty_reset(evidence, target, profile, report, *, name="reopen_after_press"):
    """Extend only the post-press empty window, without resending the jaw command."""
    # Check pose now. Verify jaw width again in _verify after the rolling window.
    evidence.checkpoint(name, target)
    rows = evidence.samples[-CONTACT_SAMPLES:]
    if len(rows) != CONTACT_SAMPLES:
        raise ValueError("空爪复位反馈数量不足")
    start = time.monotonic()
    deadline = start + EMPTY_RESET_RECHECK_S
    stats = report["empty_reset"] = dict(extra_samples=0, consecutive=0, recheck_s=0.)

    def observe(row):
        width, force = row["width_m"], row["force_n"]
        if (row["phase"] != name or not row["fresh"] or width is None or force is None
                or not np.isfinite(width) or not np.isfinite(force)):
            raise ValueError("空爪复位缺少新鲜有效反馈，停止批次")
        passed = abs(width - OPEN_WIDTH_M) <= profile["width_tol_m"] and abs(force) < CONTACT_MIN_N
        stats["consecutive"] = stats["consecutive"] + 1 if passed else 0

    for row in rows:
        observe(row)
    while stats["consecutive"] < CONTACT_SAMPLES:
        evidence.devices.check()
        if time.monotonic() + CONTACT_INTERVAL_S > deadline:
            break
        time.sleep(CONTACT_INTERVAL_S)
        evidence.devices.check()
        if time.monotonic() > deadline:
            break
        evidence.record(name, target_z_m=target[2])
        stats["extra_samples"] += 1
        if time.monotonic() > deadline:
            break
        observe(evidence.samples[-1])
    stats["recheck_s"] = time.monotonic() - start
    if stats["consecutive"] < CONTACT_SAMPLES:
        raise EmptyResetTimeout(f"按压回撤后空爪复位超时，未连续 {CONTACT_SAMPLES} 帧满足开度与接触力要求")


def _press_once(devices, transport, ctx, released, evidence, report, output):
    post = _press_context(transport, ctx, released, output=output)
    high = post["high_target"]
    width = ctx["open_width"]

    def phase(name):
        report["phase"] = name
        atomic_json(output / "run_report.json", report)

    def check_lift(actual):
        rise = float(actual.tcp_pose[2] - released.tcp_pose[2])
        if rise < LIFT_CLEARANCE_M:
            raise ValueError("实际抬升不足 15 mm，禁止继续")
        if not abs(actual.tcp_pose[2] - high) <= VERTICAL_Z_TOL_M + 1e-12:
            raise ValueError("抬升或复位 Z 到位误差超限")
        return rise

    report.update(press_target_z_m=PRESS_Z_M, lift_target_z_m=high, lift_command_m=LIFT_COMMAND_M,
                  press_executed=False)
    phase("lift_after_release")
    raised = _move(devices, transport, post, released, high, width, evidence, "lift_after_release", output)
    raised = _verify(devices, raised, post, width)
    report["lift_actual_m"] = check_lift(raised)
    phase("close_for_press")
    devices.arm.move_gripper(0., ctx["force"], tolerance_m=ctx["width_tol"])
    evidence.checkpoint("close_for_press", raised.tcp_pose, 0.)
    closed = _verify(devices, raised, post, 0.)
    check_lift(closed)
    report["closed_feedback"] = closed
    phase("press_down")
    low = _move(devices, transport, post, closed, PRESS_Z_M, 0., evidence, "press_down", output)
    report.update(press_feedback=low, press_executed=True)
    phase("press_retreat")
    raised = _move(devices, transport, post, low, high, 0., evidence, "press_retreat", output)
    check_lift(raised)
    # Release and empty reset use different jaw widths.
    width = OPEN_WIDTH_M
    phase("reopen_after_press")
    devices.arm.move_gripper(width, ctx["force"], tolerance_m=ctx["width_tol"])
    _wait_for_empty_reset(evidence, raised.tcp_pose, ctx["automatic"], report)
    reset = _verify(devices, raised, post, width)
    check_lift(reset)
    return reset


def _execute(devices, transport, ctx, saved, evidence, report, output, claim):
    slot = ctx["slot"]
    width = ctx["held_width"]
    current = _verify(devices, saved, ctx, width)
    evidence.checkpoint("before_insert", saved.tcp_pose, width)
    automatic = ctx.get("automatic")
    if automatic:
        check_station(evidence.samples, "before_insert", automatic)
        print(f"盒2 {slot} 自动连续插管，松爪目标法兰 Z={RELEASE_Z_M*1000:g} mm。")
    else:
        print(f"盒2 {slot} 分步插管。每步最多 {STEP_M*1000:g} mm，无自动触底或卡阻检测。"
              "先从侧面确认试管夹稳、沿轴线、正对空槽且架体未移动。"
              "人员和量具退出后再操作。受阻或无法确认时回车停止，运动中 Ctrl+C。")
    while True:
        z = current.tcp_pose[2]
        if automatic:
            if z <= RELEASE_Z_M:
                raise ValueError("提前到达下降下限，保持夹持")
        else:
            next_z = max(ctx["min_target"], z - STEP_M)
            down = z - next_z > ARRIVAL_M
            can_open = bool(report["steps"]) and z < ctx["entry_z"] - ctx["pos_tol"]
            actions = [f"法兰反馈 Z={z*1000:.2f} mm。"]
            if down:
                actions.append(f"确认下一步无干涉，输入 {slot} DOWN 下降至 {next_z*1000:.2f} mm。")
            if can_open:
                actions.append(f"仅在试管已入槽、可独立支撑且张爪无干涉时输入 {slot} OPEN 原位张至 10 mm。")
            if not down and not can_open:
                raise ValueError("已达下降下限，无法确认入槽，保持夹持")
            report["phase"] = "confirm_step"
            atomic_json(output / "run_report.json", report)
            answer = _read_action(devices, " ".join(actions) + " 其他输入停止。")
            current = _verify(devices, current, ctx, width)
            if can_open and answer == f"{slot} OPEN" and current.tcp_pose[2] < ctx["entry_z"] - ctx["pos_tol"]:
                break
            if not down or answer != f"{slot} DOWN":
                raise ExecutionCancelled("取消插管，未松爪")
        if not report["steps"]:
            # One claim per source hover, even if its upright record is copied.
            claim.parent.mkdir(parents=True, exist_ok=True)
            with claim.open("x") as stream:
                stream.write(str(output))
        report.update(phase="inserting", motion_requested=True)
        next_z = RELEASE_Z_M if automatic else max(ctx["min_target"], current.tcp_pose[2] - STEP_M)
        if not automatic and current.tcp_pose[2] - next_z <= ARRIVAL_M:
            raise ValueError("下一步不足到位容差，停止")
        current = _move(devices, transport, ctx, current, next_z, width, evidence,
                        f"down_{len(report['steps'])+1:02d}", output)
        report["steps"].append(dict(target_z_m=next_z, feedback=current,
                                    descent_m=float(z - current.tcp_pose[2])))
        if automatic:
            atomic_json(output / "run_report.json", report)
            if (current.tcp_pose[2] >= ctx["entry_z"] - ctx["pos_tol"]
                    or not _release_z_ok(current.tcp_pose[2])):
                raise ValueError("未到达自动松爪高度，保持夹持")
            break

    # Recheck the return branch from the measured depth before committing to release.
    press = automatic and automatic.get("press")
    if press:
        _press_context(transport, ctx, current)
    else:
        _plan(transport, current, ctx, ctx["axis"][2])
    if automatic:
        evidence.checkpoint("before_release", current.tcp_pose, width)
        check_station(evidence.samples, "before_release", automatic)
        current = _verify(devices, current, ctx, width)
        endpoint = ctx["axis"].copy()
        endpoint[2] = RELEASE_Z_M
        if (not _arrived(current.tcp_pose, endpoint, vertical=True, inserting=True)
                or current.tcp_pose[2] >= ctx["entry_z"] - ctx["pos_tol"]):
            raise ValueError("松爪前位置漂移，保持夹持")
    report.update(phase="release", release_command_started=True, operator_confirmed_seated=not automatic,
                  before_release=current)
    atomic_json(output / "run_report.json", report)
    atomic_json(output / "release_started.json", dict(slot=slot, before=current))
    devices.arm.move_gripper(ctx["open_width"], ctx["force"], tolerance_m=ctx["width_tol"])
    report["gripper_command_sent"] = True
    width = ctx["open_width"]
    evidence.checkpoint("after_release", current.tcp_pose, width)
    current = _verify(devices, current, ctx, width)
    report.update(phase="verify_release" if automatic else "confirm_retreat", release_feedback=current)
    if automatic:
        check_station(evidence.samples, "after_release", automatic, open_width_m=width)
    report["release_open_verified"] = True
    atomic_json(output / "run_report.json", report)
    if not automatic and _read_action(devices, f"确认试管留在 {slot}、已脱离两指且上方无干涉，输入 {slot} UP 竖直抬升。"
                             "其他输入原位停止，夹爪保持张开。") != f"{slot} UP":
        raise ExecutionCancelled("已张爪，未抬升")
    current = _verify(devices, current, ctx, width)
    report.update(phase="retreat", placement_executed=True, operator_confirmed_released=not automatic)
    if press:
        report["final_feedback"] = _press_once(devices, transport, ctx, current, evidence, report, output)
    else:
        report["final_feedback"] = _move(devices, transport, ctx, current, ctx["axis"][2],
                                         width, evidence, "retreat", output)
    report["final_hold"] = devices.hold()
    if not report["final_hold"]["requested"]:
        raise RuntimeError("未确认抬升后保持")
    report.update(status="completed", phase=("insert_release_press_retreat_complete" if press
                                             else "insert_release_retreat_complete"))


def run(config, root: Path, output: Path, *, execute=False, devices_factory=None,
        automatic: dict | None = None) -> dict:
    root, output = root.resolve(), output.resolve()
    ctx, settings, saved = load_upright(config, root, automatic=automatic)
    claim = config.path("output/runs/central_insert/started") / ctx["source_sha"]
    if execute and claim.exists():
        raise ValueError("该持管记录已启动过插管，禁止重复执行")
    model = Transport(PiperModel(config), config)
    down = _plan(model, saved, ctx, ctx["min_target"])
    bottom = RobotSnapshot(down["joint_path"][-1], down["tcp_path"][-1], saved.gripper_m, 0.)
    up = _plan(model, bottom, ctx, ctx["axis"][2])
    if automatic and automatic.get("press"):
        _press_context(model, ctx, bottom)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "precheck.json", dict(down=down, retreat=up))
    report = dict(source=file_reference(root / "run_report.json"), slot=ctx["slot"], output=str(output),
                  phase="offline_precheck", status="completed", hardware_operated=False,
                  motion_requested=False, release_command_started=False, gripper_command_sent=False,
                  placement_executed=False, steps=[], minimum_command_z_mm=ctx["min_target"] * 1000,
                  start_z_mm=saved.tcp_pose[2] * 1000, step_mm=None if automatic else STEP_M * 1000,
                  release_width_m=ctx["open_width"], continuous_insertion=bool(automatic),
                  minimum_joint_limit_margin_deg=np.degrees(min(p["minimum_joint_limit_margin_rad"]
                                                               for p in (down, up))))
    if automatic:
        report.update(automatic=automatic, **insertion_speeds(automatic),
                      release_basis="flange_z_and_gripper_feedback",
                      seating_verified=False)
    devices = evidence = None
    try:
        if not execute:
            return report
        report.update(status="running", phase="startup")
        if not automatic and not sys.stdin.isatty():
            raise ValueError("插管需要交互终端")
        calibration = json.loads(config.path(settings["handeye_path"]).read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("需要已验收的手眼标定")
        if devices_factory is None:
            from ..hardware.grasp_only import GraspDevices
            devices_factory = GraspDevices
        devices = devices_factory(config, settings)
        report["hardware_operated"] = True
        devices.open(calibration)
        driver = getattr(devices.arm, "driver", None)
        telemetry = InsertionTelemetry(getattr(driver, "robot", None))
        evidence = CentralPickEvidence(devices, output, saved.gripper_m, telemetry=telemetry)
        report["insertion_telemetry"] = telemetry.summary
        with devices.monitor():
            _execute(devices, Transport(devices.arm, config), ctx, saved, evidence, report, output, claim)
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="interrupted" if isinstance(error, (ExecutionCancelled, KeyboardInterrupt))
                      else "failed", error=f"{type(error).__name__} {error}")
        if devices is not None and report["motion_requested"]:
            try:
                report["failure_hold"] = devices.hold()
            except Exception as hold_error:
                report["hold_error"] = str(hold_error)
    finally:
        report["cleanup"] = []
        for item in (evidence, devices):
            if item is not None:
                try:
                    report["cleanup"].extend(item.close() or [])
                except Exception as error:
                    report["cleanup"].append(str(error))
        if report["cleanup"] and report["status"] == "completed":
            report["status"] = "cleanup_failed"
        atomic_json(output / "run_report.json", report)
    return report
