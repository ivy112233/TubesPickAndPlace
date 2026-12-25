"""Repeated labelled descent trials with optional fixed-height keyboard XY teaching."""

from contextlib import contextmanager
from math import ceil
import os
from pathlib import Path
import select
import sys
import termios
import time
import tty
from typing import Any, Callable, Iterator

import numpy as np

from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.kinematics.kinematics import rotation_error_rad, vertical_pose
from tube_sorting.common.kinematics.eaik_servo import EaikServoIK
from tube_sorting.common.motion.service import Transport
from .placement_teaching import XYTeaching
from tube_sorting.common.workflow.types import finite_vector

HIGH_Z_M = .250
JOG_Z_M = .210
END_Z_M = .201
XY_CROSS_SPACING_MM = .5
# Reuse the existing teaching resolution, near-target step cap and servo travel bound.
CROSS_XY_TOLERANCE_M = .0001
CROSS_XY_RESPONSE_M = .0001
CROSS_XY_MAX_STEP_M = .001
CROSS_XY_EXTRA_OFFSET_STEPS = 2
CROSS_XY_MAX_TRAVEL_M = .020
CROSS_XY_ENVELOPE_M = .030
# Use the driver's established response deadline only while no motion is seen.
CROSS_XY_RESPONSE_WAIT_S = 1.5
CROSS_XY_STABLE_S = .3


def send_cross_xy(devices: Any, goal: np.ndarray, speed: int, *, linear: bool = False,
                  preserve_current_plane: bool = True,
                  before_send: Callable[[], Any] | None = None) -> dict:
    """Send one local EAIK+MoveJ using the existing servo path and watchdog checks."""
    before = devices.snapshot()
    if linear:
        transport = Transport(devices.arm, devices.config)
        poses, joints = transport.ik.path(before.tcp_pose, goal, before.joint_rad)
        segment = {"start_tcp": before.tcp_pose, "tcp_path": poses, "joint_path": joints,
                   "motion": "movel", "keep_vertical": True}
        if before_send is not None:
            before_send()
        transport.execute_prepared(segment, speed, timeout_s=devices.config["arm"]["motion_timeout_s"])
        return segment
    goal = finite_vector(goal, 6, "XY target").copy()
    height_tolerance = (CROSS_XY_TOLERANCE_M if preserve_current_plane else
                        devices.config["arm"]["motion_position_tolerance_m"])
    if (abs(goal[2] - before.tcp_pose[2]) > height_tolerance
            or rotation_error_rad(goal[3:], before.tcp_pose[3:])
            > devices.config["arm"]["motion_orientation_tolerance_rad"]):
        raise ValueError("XY指令不得改变当前高度或姿态")
    # Ordinary plane-preserving jogs rebase to fresh feedback. Manual insertion
    # jogs retain their locked Z/RPY target so residuals do not accumulate.
    if preserve_current_plane:
        goal[2:] = before.tcp_pose[2:]
    prepared = EaikServoIK(devices.config, devices.arm.fk).prepare(
        before, goal, xy_height_tolerance_m=(CROSS_XY_TOLERANCE_M if preserve_current_plane else None))
    latest = devices.snapshot()
    if (np.linalg.norm(latest.tcp_pose[:3] - before.tcp_pose[:3]) > CROSS_XY_TOLERANCE_M
            or rotation_error_rad(latest.tcp_pose[3:], before.tcp_pose[3:])
            > devices.config["arm"]["motion_orientation_tolerance_rad"]):
        raise RuntimeError("XY路径检查后机械臂位置发生变化，未发送命令")
    if before_send is not None:
        before_send()
    devices.arm.driver.robot.set_speed_percent(speed)
    if before_send is not None:
        before_send()
    devices.arm.driver.command_joint_target_nowait(prepared["joint_target_rad"])
    return prepared


def inside_xy_offset_band(tcp_pose: np.ndarray, offset_band: tuple[np.ndarray, float, float]) -> bool:
    reference_xy, minimum_m, maximum_m = offset_band
    radius_m = np.linalg.norm(tcp_pose[:2]-reference_xy)
    return minimum_m-1e-12 <= radius_m <= maximum_m+1e-12


def reach_cross_xy(devices: Any, goal: np.ndarray, center: np.ndarray,
                   output: Path, speed: int, width_m: float, *,
                   confirm_each_step: bool = False, fixed_z_m: float = HIGH_Z_M,
                   linear: bool = False, arrival_tolerance_m: float = CROSS_XY_TOLERANCE_M,
                   offset_band: tuple[np.ndarray, float, float] | None = None,
                   enforce_nominal_z: bool = True) -> Any:
    """Correct actual XY, boosting only after two unresponsive settled commands."""
    goal, center = vertical_pose(goal), vertical_pose(center)
    if not np.isfinite(arrival_tolerance_m) or arrival_tolerance_m <= 0:
        raise ValueError("XY到位容差必须为有限正值")
    if (not np.isfinite(fixed_z_m) or not JOG_Z_M <= fixed_z_m <= HIGH_Z_M
            or abs(goal[2]-fixed_z_m) > 1e-9
            or np.linalg.norm(goal[:2]-center[:2]) > CROSS_XY_ENVELOPE_M):
        raise ValueError("XY校正只允许在指定固定高度和中心30mm范围内执行，默认250mm高位")
    report = {"status": "running", "target_flange_pose_m_rad": goal.tolist(),
              "fixed_flange_z_m": fixed_z_m, "motion": "movel" if linear else "movej",
              "nominal_z_tolerance_enforced": enforce_nominal_z,
              "xy_tolerance_m": arrival_tolerance_m, "minimum_response_m": CROSS_XY_RESPONSE_M,
              "maximum_command_step_m": CROSS_XY_MAX_STEP_M,
              "maximum_command_travel_m": CROSS_XY_MAX_TRAVEL_M,
              "wait_policy": "measured_response_then_still",
              "response_timeout_s": CROSS_XY_RESPONSE_WAIT_S,
              "minimum_command_budget_s": CROSS_XY_RESPONSE_WAIT_S+CROSS_XY_STABLE_S,
              "stable_duration_s": CROSS_XY_STABLE_S,
              "stable_translation_span_m": CROSS_XY_TOLERANCE_M,
              "no_response_before_boost": 2, "attempts": []}
    started = time.monotonic()
    timeout = devices.config["arm"]["motion_timeout_s"]
    scale, no_response, travel = 1., 0, 0.
    operator_wait_s, non_improving_crossings = 0., 0
    best_error = float("inf")
    report["confirm_each_step"] = confirm_each_step
    if offset_band is not None:
        reference_xy, minimum_m, maximum_m = offset_band
        minimum_step_m = min(maximum_m-minimum_m, CROSS_XY_MAX_STEP_M)
        maximum_offset_commands = ceil(maximum_m/CROSS_XY_MAX_STEP_M)+CROSS_XY_EXTRA_OFFSET_STEPS
        report.update(offset_reference_xy_m=reference_xy.tolist(), offset_range_m=[minimum_m, maximum_m],
                      minimum_command_step_m=minimum_step_m, maximum_offset_commands=maximum_offset_commands)

    def arrived(pose):
        return (np.linalg.norm(goal[:2]-pose[:2]) <= arrival_tolerance_m
                and (offset_band is None or inside_xy_offset_band(pose, offset_band)))

    def active_elapsed():
        return time.monotonic()-started-operator_wait_s

    def checked():
        actual = devices.snapshot()
        guard_goal = goal.copy()
        guard_goal[:2] = actual.tcp_pose[:2]
        if not enforce_nominal_z:
            guard_goal[2] = actual.tcp_pose[2]
        actual = devices.verify(guard_goal, width_m)
        if np.linalg.norm(actual.tcp_pose[:2]-center[:2]) > CROSS_XY_ENVELOPE_M:
            raise RuntimeError("实际XY超出十字探索中心30mm范围")
        return actual

    def require_command_budget():
        remaining = timeout-active_elapsed()
        if remaining <= CROSS_XY_RESPONSE_WAIT_S+CROSS_XY_STABLE_S:
            raise RuntimeError("XY校正剩余预算不足响应等待与停稳检查，未发送下一条命令，停止采集")
        return remaining

    def settle(before=None):
        remaining = timeout-active_elapsed()
        if remaining <= CROSS_XY_STABLE_S:
            raise RuntimeError("十字探索XY到位校正超时，停止采集")
        response = {} if before is None else {
            "response_before_tcp": before.tcp_pose,
            "response_minimum_m": CROSS_XY_RESPONSE_M,
            "response_timeout_s": CROSS_XY_RESPONSE_WAIT_S}
        devices.arm.driver.wait_for_tcp_still(
            stable_duration_s=CROSS_XY_STABLE_S,
            translation_span_m=CROSS_XY_TOLERANCE_M,
            timeout_s=min(5., remaining), **response)
        return checked()

    try:
        while active_elapsed() < timeout:
            before = checked()
            error = goal[:2]-before.tcp_pose[:2]
            if arrived(before.tcp_pose):
                actual = settle()
                if arrived(actual.tcp_pose):
                    report.update(status="arrived", actual_flange_pose_m_rad=actual.tcp_pose.tolist(),
                                  final_xy_error_m=float(np.linalg.norm(goal[:2]-actual.tcp_pose[:2])))
                    return actual
                before = actual
                error = goal[:2]-before.tcp_pose[:2]
            norm = float(np.linalg.norm(error))
            best_error = min(best_error, norm)
            size = min(norm*scale, CROSS_XY_MAX_STEP_M)
            if offset_band is not None:
                if len(report["attempts"]) >= maximum_offset_commands:
                    raise RuntimeError(
                        f"随机偏移已达{maximum_offset_commands}条XY指令上限，实测位置未进入目标范围，停止采集")
                size = max(size, minimum_step_m)
            command = goal.copy()
            # Preserve the actual suspended plane and attitude for both motion
            # backends; do not turn a lateral key press into Z/RPY correction.
            command[2:] = before.tcp_pose[2:]
            command[:2] = before.tcp_pose[:2]+error/norm*size
            if np.linalg.norm(command[:2]-center[:2]) > CROSS_XY_ENVELOPE_M:
                raise RuntimeError("补偿命令超出十字探索中心30mm范围")
            if travel+size > CROSS_XY_MAX_TRAVEL_M:
                raise RuntimeError("XY校正累计指令行程超过20mm，停止采集")
            remaining = require_command_budget()
            attempt = {"index": len(report["attempts"])+1,
                       "before_flange_pose_m_rad": before.tcp_pose.tolist(),
                       "command_flange_pose_m_rad": command.tolist(), "step_m": size,
                       "remaining_budget_before_prepare_s": remaining,
                       "scale": scale, "command_sent": False}
            report["attempts"].append(attempt)
            atomic_json(output, json_value(report))

            def check_before_send():
                attempt["remaining_budget_before_send_s"] = require_command_budget()

            attempt["ik_motion"] = send_cross_xy(devices, command, speed, linear=linear,
                                                 before_send=check_before_send)
            attempt["command_sent"] = True
            travel += size
            wait_started = time.monotonic()
            try:
                actual = settle(before)
            finally:
                attempt["wait_elapsed_s"] = time.monotonic()-wait_started
            delta = actual.tcp_pose[:2]-before.tcp_pose[:2]
            along = float(delta @ (error/norm))
            responded = along >= CROSS_XY_RESPONSE_M
            attempt.update(actual_flange_pose_m_rad=actual.tcp_pose.tolist(),
                           response_along_m=along, responded=responded,
                           remaining_xy_error_m=float(np.linalg.norm(goal[:2]-actual.tcp_pose[:2])))
            remaining_error = attempt["remaining_xy_error_m"]
            reached = arrived(actual.tcp_pose)
            crossed = float(error @ (goal[:2]-actual.tcp_pose[:2])) < 0
            if remaining_error < best_error-CROSS_XY_TOLERANCE_M:
                best_error, non_improving_crossings = remaining_error, 0
            elif crossed and not reached:
                non_improving_crossings += 1
            attempt.update(crossed_target=crossed,
                           non_improving_crossings=non_improving_crossings)
            if responded or reached:
                # Return to the original target immediately; do not retain the boosted goal.
                scale, no_response = 1., 0
            else:
                no_response += 1
                if no_response >= 2:
                    if min(norm*scale*2, CROSS_XY_MAX_STEP_M) <= size+1e-12:
                        raise RuntimeError("达到1mm单步上限后仍连续两次无响应，停止采集")
                    scale *= 2
                    no_response = 0
            attempt.update(next_scale=scale, consecutive_no_response=no_response)
            print(f"XY校正 {attempt['index']}：步长={size*1000:.3f}mm，"
                  f"响应={along*1000:.3f}mm，目标误差={attempt['remaining_xy_error_m']*1000:.3f}mm，"
                  f"下一次补偿倍数={scale:g}", flush=True)
            if confirm_each_step:
                print(f"目标XY(mm)={np.round(goal[:2]*1000, 4).tolist()}，"
                      f"反馈XY(mm)={np.round(actual.tcp_pose[:2]*1000, 4).tolist()}，"
                      f"XY误差(mm)={np.round((actual.tcp_pose[:2]-goal[:2])*1000, 4).tolist()}",
                      flush=True)
            atomic_json(output, json_value(report))
            if confirm_each_step:
                waiting_started = time.monotonic()
                try:
                    while True:
                        answer = read_line(
                            "本次XY调整已结束，请核对位置。Enter继续校正/到位检查，q结束：", checked)
                        if answer in ("", "q", "quit"):
                            break
                    if answer:
                        raise KeyboardInterrupt("用户结束XY校正")
                    attempt["operator_confirmed"] = True
                finally:
                    operator_wait_s += time.monotonic()-waiting_started
                    atomic_json(output, json_value(report))
            if non_improving_crossings >= 2:
                if offset_band is not None:
                    raise RuntimeError("随机偏移连续两次跨过目标，实测位置仍未满足采集条件，停止采集")
                raise RuntimeError(
                    f"XY连续两次跨过目标且误差未改善至{arrival_tolerance_m*1000:g}mm内"
                    f"（当前{remaining_error*1000:.3f}mm）；"
                    "疑似小步无响应导致往返摆动，停止采集。Enter确认不替代反馈到位检查")
            if reached:
                report.update(status="arrived", actual_flange_pose_m_rad=actual.tcp_pose.tolist(),
                              final_xy_error_m=remaining_error)
                return actual
        raise RuntimeError("十字探索XY到位校正超时，停止采集")
    except BaseException as error:
        report.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["elapsed_s"] = time.monotonic()-started
        report["operator_wait_s"] = operator_wait_s
        report["active_elapsed_s"] = active_elapsed()
        atomic_json(output, json_value(report))


def cross_points(center: np.ndarray, spacing_mm: float = XY_CROSS_SPACING_MM) -> list[dict]:
    """Build five absolute base-frame targets from one accepted center."""
    center = vertical_pose(center)
    center[2] = HIGH_Z_M
    points = []
    spacing = float(spacing_mm)
    if not np.isfinite(spacing) or not 0 < spacing <= CROSS_XY_ENVELOPE_M*1000:
        raise ValueError("十字探索间距必须为正且不超过30mm")
    for name, offset in (("center", (0., 0.)), ("x_plus", (spacing, 0.)),
                         ("x_minus", (-spacing, 0.)), ("y_plus", (0., spacing)),
                         ("y_minus", (0., -spacing))):
        goal = center.copy()
        goal[:2] += np.asarray(offset) / 1000
        points.append({"name": name, "offset_xy_mm": list(offset),
                       "target_flange_pose_m_rad": goal.tolist()})
    return points


def run_cross_collection(devices: Any, args: Any, target: np.ndarray, output: Path,
                         report: dict, go_high: Callable, record_round: Callable,
                         finish_round: Callable, *, center=None,
                         spacing_mm=XY_CROSS_SPACING_MM, automatic=False,
                         obstruction_stops=False) -> None:
    """Teach once, then record five descents, translating only at high Z."""
    output = Path(output)
    report.update(rounds=[], xy_adjustment_enabled=True)
    step_mm = report.get("center_jog_step_mm", XY_CROSS_SPACING_MM)
    if center is None:
        go_high(target)
        move_vertical(devices, JOG_Z_M, args.descent_speed_percent, target[:2])
        print(f"十字探索：请微调中心XY，间距{spacing_mm:g}mm；每点高位到位后按Enter才采集。", flush=True)
        center, step_mm = jog_xy(devices, target, output, XY_CROSS_SPACING_MM)
    if center is None:
        report.update(status="interrupted", collection_end_reason="center_cancelled")
        return
    points = cross_points(center, spacing_mm)
    report.update(center_xy_m=center[:2].tolist(), center_jog_step_mm=step_mm,
                  cross_spacing_mm=spacing_mm, cross_points=points,
                  center_adjustment_record=report.get("center_adjustment_record", str(output / "accepted_xy.json")))
    atomic_json(output / "cross_plan.json", json_value(report))
    move_vertical(devices, HIGH_Z_M, args.descent_speed_percent)
    for index, point in enumerate(points, 1):
        devices.snapshot()
        goal = np.asarray(point["target_flange_pose_m_rad"], float)
        # Previous trial has already returned vertically to HIGH_Z_M.
        point.update(operator_confirmed=False, automatic_start=automatic, positioning_records=[])
        if report.get("trial_group"):
            point["collection_group"] = report["trial_group"]
        while True:
            position_log = output / f"xy_position_{point['name']}_{len(point['positioning_records'])+1:03d}.json"
            point["positioning_records"].append(str(position_log))
            atomic_json(output / "cross_plan.json", json_value(report))
            confirm_options = ({"confirm_each_step": True}
                               if getattr(args, "confirm_xy_adjustments", False) else {})
            actual = reach_cross_xy(devices, goal, center, position_log,
                                    args.descent_speed_percent, args.grip_width_mm / 1000,
                                    **confirm_options)
            print(f"十字探索 {index}/5：{point['name']}，目标XY(mm)="
                  f"{np.round(goal[:2]*1000, 4).tolist()}，实际XY(mm)="
                  f"{np.round(actual.tcp_pose[:2]*1000, 4).tolist()}", flush=True)
            answer = ""
            if not automatic:
                while True:
                    answer = read_line("已到250mm高位且XY误差≤0.1mm。Enter开始本点采集，q结束：",
                                       lambda: devices.verify(goal, args.grip_width_mm / 1000))
                    if answer in ("", "q", "quit"):
                        break
            if answer:
                report.update(status="interrupted", collection_end_reason="operator_cancelled_before_trial")
                atomic_json(output / "collection_progress.json", json_value(report))
                return
            actual = devices.verify(goal, args.grip_width_mm / 1000)
            if np.linalg.norm(actual.tcp_pose[:2]-goal[:2]) <= CROSS_XY_TOLERANCE_M:
                point["operator_confirmed"] = not automatic
                break
            print("XY偏离到位容差，重新校正。" if automatic else
                  "等待期间XY偏离到位容差，重新校正后需再次按Enter。", flush=True)
        point["actual_high_flange_pose_m_rad"] = actual.tcp_pose.tolist()
        point["actual_offset_xy_mm"] = ((actual.tcp_pose[:2] - center[:2])*1000).tolist()
        point["high_xy_error_mm"] = ((actual.tcp_pose[:2] - goal[:2])*1000).tolist()
        atomic_json(output / "cross_plan.json", json_value(report))
        trial = record_round(index, actual, True, point=point)
        entry = {"index": index, "point": point["name"], "output": str(trial["output"]),
                 "status": trial["report"]["status"]}
        report["rounds"].append(entry)
        allowed_ends = {"goal_reached", "obstruction_detected"} if obstruction_stops else {"goal_reached"}
        end_reason = trial["report"].get("record_end_reason")
        invalid_monitor = (obstruction_stops and end_reason == "goal_reached"
                           and trial["report"].get("obstruction_detection", {}).get("result") != "no_trigger")
        if end_reason not in allowed_ends or invalid_monitor:
            state = "failed" if end_reason == "monitor_unavailable" or invalid_monitor else "interrupted"
            entry["status"] = trial["report"]["status"] = state
            report.update(status=state, collection_end_reason="trial_stopped_early")
            finish_round(trial)
            atomic_json(output / "collection_progress.json", json_value(report))
            print("本轮提前停止，保持当前位置并结束十字探索。", flush=True)
            return
        try:
            if end_reason == "obstruction_detected":
                if not trial["report"].get("automatic_stop_hold", {}).get("requested"):
                    raise RuntimeError("未确认下降停止保持，禁止抬升及继续探索")
                devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
                devices.snapshot()
            # Lift at the measured XY first; never combine retreat with a lateral move.
            move_vertical(devices, HIGH_Z_M, args.descent_speed_percent)
        finally:
            finish_round(trial)
        atomic_json(output / "collection_progress.json", json_value(report))
    report["collection_end_reason"] = "five_points_completed"


def read_line(prompt: str, check: Callable[[], Any]) -> str:
    """Read a new operator line while health checks remain active."""
    if not sys.stdin.isatty():
        raise RuntimeError("循环采集需要交互终端")
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    print(prompt, flush=True)
    while True:
        check()
        if select.select([sys.stdin], [], [], .05)[0]:
            line = sys.stdin.readline()
            if not line:
                raise RuntimeError("终端关闭")
            check()
            return line.strip().lower()


def choose_adjustment(check: Callable[[], Any]) -> bool | None:
    """Choose the session's adjustment behavior once, after manual loading."""
    while True:
        answer = read_line("是否每轮微调目标XY？y=微调，n=一直不微调，q=结束：", check)
        if answer in ("y", "yes", "是"):
            return True
        if answer in ("n", "no", "否"):
            return False
        if answer in ("q", "quit"):
            return None


@contextmanager
def keyboard_mode() -> Iterator[int]:
    """Restore the terminal even on Ctrl+C, faults or operator exit."""
    fd = sys.stdin.fileno()
    before = termios.tcgetattr(fd)
    termios.tcflush(fd, termios.TCIFLUSH)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, before)
        termios.tcflush(fd, termios.TCIFLUSH)


def discard_pending_keys() -> None:
    """Drop keys typed during a blocking move instead of queuing more motion."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)


def read_key(fd: int) -> str | None:
    if not select.select([fd], [], [], .05)[0]:
        return None
    key = os.read(fd, 1).decode("utf-8", errors="ignore")
    if key == "":
        raise RuntimeError("终端关闭")
    if key == "\x1b" and select.select([fd], [], [], .02)[0]:
        suffix = os.read(fd, 2)
        return {b"[A": "w", b"[B": "s", b"[C": "d", b"[D": "a"}.get(suffix)
    return key.lower()


def changed_step_mm(current: float, key: str) -> float:
    """Use the GUI teaching step range of 0.1..5 mm."""
    if key in ("+", "="):
        return min(5., current*2)
    if key in ("-", "_"):
        return max(.1, current/2)
    return current


def jog_xy(devices: Any, target: np.ndarray, output: Path, step_mm: float = .5) -> tuple[np.ndarray | None, float]:
    """Reuse GUI XYTeaching at Z=210 mm; Enter accepts actual feedback XY."""
    target = vertical_pose(target)
    target[2] = JOG_Z_M
    settings = {"gripper_width_m": devices.snapshot().gripper_m,
                "gripper_tolerance_m": .001}
    teacher = XYTeaching(devices.config, settings, devices,
                         {"target_flange_pose_m_rad": target}, output,
                         step_m=step_mm/1000, speed_percent=3)
    print("微调：W/↑=X+，S/↓=X−，A/←=Y+，D/→=Y−；+/-增减步长；Enter确认，Q退出。", flush=True)
    print(f"基座坐标，法兰目标Z=210mm；步长={step_mm:g}mm。", flush=True)
    with keyboard_mode() as fd:
        while True:
            teacher.checked_snapshot()
            key = read_key(fd)
            if key is None:
                continue
            if key in ("q", "\x1b"):
                return None, step_mm
            if key in ("\n", "\r"):
                devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
                actual = teacher.checked_snapshot()
                accepted = target.copy()
                accepted[:2] = actual.tcp_pose[:2]
                atomic_json(Path(output) / "accepted_xy.json", json_value({
                    "target_flange_pose_m_rad": accepted, "actual_flange_pose_m_rad": actual.tcp_pose,
                    "step_mm": step_mm, "coordinate_frame": "base"}))
                return accepted, step_mm
            changed = changed_step_mm(step_mm, key)
            if changed != step_mm:
                step_mm = changed
                teacher.set_step_mm(step_mm)
                print(f"步长={step_mm:g}mm", flush=True)
                continue
            direction = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1)}.get(key)
            if direction:
                event = teacher.move(*direction)
                if event["moved"]:
                    devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
                else:
                    print(event["reason"], flush=True)
                # One key means one move. Do not queue repeats during motion.
                termios.tcflush(fd, termios.TCIFLUSH)
                actual = teacher.checked_snapshot()
                print(f"实际XY(mm)={np.round(actual.tcp_pose[:2]*1000, 3).tolist()}", flush=True)


def move_vertical(devices: Any, z_m: float, speed: int, xy_m=None) -> Any:
    """Use the same vertical MoveL executor as GUI placement, outside recording."""
    before = devices.snapshot()
    goal = vertical_pose(before.tcp_pose)
    if xy_m is not None:
        goal[:2] = xy_m
    goal[2] = z_m
    transport = Transport(devices.arm, devices.config)
    poses, joints = transport.ik.path(before.tcp_pose, goal, before.joint_rad)
    segment = {"start_tcp": before.tcp_pose, "tcp_path": poses, "joint_path": joints,
               "motion": "movel", "keep_vertical": True}
    transport.execute_prepared(segment, speed, timeout_s=devices.config["arm"]["joint_timeout_s"])
    return devices.verify(goal, before.gripper_m)


def run_collection(devices: Any, args: Any, target: np.ndarray, output: Path, report: dict,
                   go_high: Callable, record_round: Callable, finish_round: Callable) -> None:
    """Load once, choose once, then repeat trials without restarting the program."""
    adjust = choose_adjustment(devices.snapshot)
    report["xy_adjustment_enabled"] = adjust
    if adjust is None:
        report["rounds"] = []
        return
    output = Path(output)
    target = vertical_pose(target)
    target[2] = HIGH_Z_M
    report["rounds"] = []
    # Direct MoveJ to the saved high XY is the GUI's loaded-transfer behavior.
    go_high(target)
    if adjust:
        move_vertical(devices, JOG_Z_M, args.descent_speed_percent, target[:2])
    step_mm = .5
    index = 0
    while True:
        if adjust:
            jog_dir = output / f"adjustment_{index+1:03d}"
            jog_dir.mkdir(parents=True, exist_ok=False)
            # Keep the same original teaching envelope for the whole session.
            accepted, step_mm = jog_xy(devices, target, jog_dir, step_mm)
            if accepted is None:
                break
            move_vertical(devices, HIGH_Z_M, args.descent_speed_percent, accepted[:2])
        else:
            accepted = target.copy()
        answer = read_line("已到Z=250高位。Enter开始下一次记录，q结束本次采集：", devices.snapshot)
        if answer in ("q", "quit"):
            break
        while answer not in ("", "q", "quit"):
            answer = read_line("Enter开始下一次记录，q结束：", devices.snapshot)
        if answer in ("q", "quit"):
            break
        index += 1
        actual = devices.snapshot()
        trial = record_round(index, actual, adjust)
        report["rounds"].append({"index": index, "output": str(trial["output"]),
                                 "status": trial["report"]["status"]})
        # An early stop in auto-stop mode is a request to stop motion, not
        # permission to descend from an intermediate height back to 210 mm.
        if (getattr(args, "record_mode", "descent") == "descent"
                and trial["report"].get("record_end_reason") != "goal_reached"):
            finish_round(trial)
            print("本轮提前停止，保持当前位置并结束采集；没有继续下降或自动重新开始。", flush=True)
            break
        try:
            move_vertical(devices, JOG_Z_M if adjust else HIGH_Z_M,
                          args.descent_speed_percent, accepted[:2])
        finally:
            finish_round(trial)
        report["last_accepted_xy_m"] = accepted[:2].tolist()
        atomic_json(output / "collection_progress.json", json_value(report))
        if adjust:
            print("已回Z=210，准备重新微调；无需再次装管。", flush=True)
        else:
            print("已回Z=250高位，准备下一轮；本次采集保持不微调。", flush=True)
