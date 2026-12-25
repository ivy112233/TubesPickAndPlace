"""Kinematic preflight and central-rack hover. No release commands."""

import json
from pathlib import Path
import select
import sys
import termios

import numpy as np
from scipy.spatial.transform import Rotation

from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from ..recording.storage import atomic_json, json_value
from tube_sorting.common.kinematics.kinematics import vertical_pose, vertical_tilt_rad
from tube_sorting.common.motion.service import linear_samples
from .central_auto import (TRANSFER_Y_TOL_M, check_occupancy, check_station, check_vertical_z,
                           check_width, confirm_pick)
from .central_heights import ALIGN_Z_M, BASE_RISE_MM, HOVER_Z_MM, MIN_TRANSFER_Z_M, XY_ALIGN_Z_M
from .errors import ExecutionCancelled, TaskError
from .types import finite_vector

TRANSFER_TILT_DEG = 4.


def loaded_transfer_speed_percent(config) -> int:
    """Keep the original 10% for older profiles without a transfer setting."""
    speed = config.values.get("central_grasp", {}).get("loaded_transfer_speed_percent", 10)
    if type(speed) is not int or not 1 <= speed <= 100:
        raise ValueError("loaded_transfer_speed_percent 必须为 1 至 100 的整数")
    return speed


def transfer_height_m(config) -> float:
    """Reserve the configured arrival tolerance above the minimum transfer height."""
    return MIN_TRANSFER_Z_M + config["arm"]["motion_position_tolerance_m"]


def _check_height(pose) -> None:
    if not np.isfinite(pose[2]) or pose[2] < MIN_TRANSFER_Z_M:
        raise ValueError(f"持管转运法兰 Z={pose[2]*1000:.3f} mm，未达到 {HOVER_Z_MM} mm 下限，停止转运")


def _linear_plan(transport, start, joints, goal, *, keep_vertical: bool) -> dict:
    """Check all sampled poses for a continuous IK branch before sending one MoveL."""
    config = transport.config
    limits = np.asarray(config["arm"]["joint_limits_rad"])
    poses, solutions = [], []
    for pose in linear_samples(start, goal, config["transport"]["path_step_m"]):
        # Interpolation takes the shortest path across +/-pi. The Piper SDK
        # requires the equivalent wrapped roll/yaw even for the final command.
        pose[[3, 5]] = (pose[[3, 5]] + np.pi) % (2 * np.pi) - np.pi
        joints = transport.ik.solve(pose, [joints], continuity_seed=joints)
        poses.append(pose)
        solutions.append(joints)
    poses[-1] = goal
    qs = np.asarray(solutions)
    return json_value({"start_tcp": start, "motion": "movel", "keep_vertical": keep_vertical,
                       "tcp_path": poses, "joint_path": solutions, "collision_certified": False,
                       "minimum_joint_limit_margin_rad": np.minimum(qs - limits[:, 0], limits[:, 1] - qs).min()})


def plan_loaded_lift(transport, pick: dict) -> dict:
    """Sample the entire vertical lift in addition to checking its endpoint."""
    start, goal = pick["descent_target"], pick["lift_target"]
    if not np.allclose(start[:2], goal[:2]) or not np.isclose(goal[2], transfer_height_m(transport.config)):
        raise ValueError("持管抬升需要在抓取点竖直达到转运高度")
    return _linear_plan(transport, start, pick["descent"]["joint_path"][-1], goal, keep_vertical=True)


def plan_vertical_drop(transport, start, joints) -> dict:
    """Lock flange XY and yaw to the actual stop. Never chase the nominal XY below it."""
    goal = vertical_pose(start)
    goal[2] = ALIGN_Z_M
    if start[2] <= goal[2]:
        raise ValueError("竖直段起点必须高于对中终点")
    return _linear_plan(transport, start, joints, goal, keep_vertical=True)


def plan_descent(transport, start, joints, destination: dict) -> tuple[dict, dict]:
    """Preflight both MoveLs on the same IK branch, including the exact corner."""
    if start[2] <= XY_ALIGN_Z_M:
        raise ValueError("悬停位必须高于 XY 对中位")
    corner = _hover_goal(dict(destination, staged=False, tilt_enabled=False), XY_ALIGN_Z_M)
    vertical = not destination.get("tilt_enabled")
    if not vertical:
        corner[3] = np.copysign(np.pi, start[3])
    approach = _linear_plan(transport, start, joints, corner, keep_vertical=vertical)
    drop = plan_vertical_drop(transport, corner, approach["joint_path"][-1])
    return approach, drop


def _hover_goal(destination: dict, height_m: float) -> np.ndarray:
    """Select the aligned TCP, inward staging point or explicit tilted hover."""
    aligned = finite_vector(destination["flange_pose_m_rad"], 6, "empty alignment")
    goal = vertical_pose(aligned)
    goal[2] = height_m
    offset = finite_vector(destination["tcp_offset_flange_m"], 3, "physical TCP offset")
    tcp = aligned[:3] + Rotation.from_euler("xyz", aligned[3:]).apply(offset)
    if not destination.get("tilt_enabled") and not destination.get("staged"):
        goal[:2] = tcp[:2] - Rotation.from_euler("xyz", goal[3:]).apply(offset)[:2]
        return goal
    if np.linalg.norm(tcp[:2]) == 0:
        raise ValueError("无法确定目标径向方向")
    outward = np.r_[tcp[:2] / np.linalg.norm(tcp[:2]), 0.]
    axis = np.cross([0., 0., -1.], outward)
    rot = Rotation.from_rotvec(axis * np.deg2rad(TRANSFER_TILT_DEG)) * Rotation.from_euler("xyz", goal[3:])
    goal[:2] = (tcp - rot.apply(offset))[:2]
    # The vertical staging point uses the old compensated flange XY, but
    # keeps the tool vertical. Close the remaining XY before the vertical drop.
    if destination.get("tilt_enabled"):
        goal[3:] = rot.as_euler("xyz")
    return goal


def plan_hover(transport, start, joints, destination: dict) -> dict:
    """Reject any transfer whose start or path is below the clearance floor."""
    speed = loaded_transfer_speed_percent(transport.config)
    _check_height(start)
    if destination["hover_z_m"] != MIN_TRANSFER_Z_M:
        raise ValueError(f"持管转运高度下限必须为 {HOVER_Z_MM} mm")
    height = transfer_height_m(transport.config)
    tilted = destination.get("tilt_enabled", False)
    mode = "tilted" if tilted else "vertical_direct"
    goal = _hover_goal(destination, height)
    try:
        plan = _linear_plan(transport, start, joints, goal, keep_vertical=not tilted)
    except TaskError as error:
        if tilted or error.code != "eaik_no_solution":
            raise
        mode = "vertical_staged"
        goal = _hover_goal(dict(destination, staged=True), height)
        plan = _linear_plan(transport, start, joints, goal, keep_vertical=True)
    aligned = _hover_goal(dict(destination, tilt_enabled=False, staged=False), ALIGN_Z_M)
    approach, drop = plan_descent(transport, goal, plan["joint_path"][-1], destination)
    plan["xy_align_flange_m_rad"] = approach["tcp_path"][-1]
    plan["descent_ik_margin_rad"] = min(s["minimum_joint_limit_margin_rad"] for s in (approach, drop))
    plan.update(hover_mode=mode, base_rise_mm=BASE_RISE_MM, speed_percent=speed,
                remaining_xy_mm=((aligned[:2] - goal[:2]) * 1000).tolist())
    tilt = np.deg2rad(TRANSFER_TILT_DEG) if tilted else 0.
    limit = tilt + transport.config["arm"]["motion_orientation_tolerance_rad"]
    for pose in plan["tcp_path"]:
        _check_height(pose)
        if vertical_tilt_rad(pose) > limit:
            raise ValueError("转运计划倾角超限")
    plan["minimum_transfer_z_m"] = MIN_TRANSFER_Z_M
    plan["target_tilt_deg"] = TRANSFER_TILT_DEG if tilted else 0.
    plan["maximum_tilt_rad"] = limit
    plan["tcp_offset_flange_m"] = destination.get("tcp_offset_flange_m")
    return plan


def confirm_clearance(devices, slot: str, start, goal) -> None:
    """Ignore any input entered before lift; require an explicit slot name."""
    if not sys.stdin.isatty():
        raise ExecutionCancelled("悬停转运需要交互终端")
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    print(f"已抬升，实测法兰 Z={start[2]*1000:.2f} mm。计划直线移动至盒2 {slot} 上方 "
          f"Z={goal[2]*1000:.2f} mm，目标倾角 {np.rad2deg(vertical_tilt_rad(goal)):.1f}°。\n"
          "仅悬停，偏置预备位尚未对中。不插管或松爪。\n"
          "开度和力反馈仅记录，程序不会自动判断滑脱。\n"
          "确认夹持稳定、试管完全离槽、管底和夹具全程高于沿途所有障碍，目标槽仍为空。\n"
          f"确认后输入 {slot} 并回车，其他输入或 Ctrl+C 停止并保持夹持：", flush=True)
    while True:
        devices.check()
        if select.select([sys.stdin], [], [], .1)[0]:
            if sys.stdin.readline().strip().upper() != slot:
                raise ExecutionCancelled("未确认净空，不执行持管转运")
            return


def _check_transfer_y(pose, start, goal, *, at_goal=False):
    # Compare moving feedback with the closest point of the planned MoveL segment.
    expected_y = goal[1]
    if not at_goal:
        delta = np.subtract(goal[:3], start[:3])
        length_sq = delta @ delta
        if length_sq > 0:
            fraction = np.clip(np.subtract(pose[:3], start[:3]) @ delta / length_sq, 0., 1.)
            expected_y = start[1] + fraction * delta[1]
    error = pose[1] - expected_y
    if not abs(error) <= TRANSFER_Y_TOL_M + 1e-12:
        stage = "终点" if at_goal else "途中"
        raise ValueError(f"持管转运{stage} Y 偏差 {error * 1000:+.3f} mm 超限")


def hover_after_lift(devices, transport, destination: dict, pick: dict, evidence,
                     assessment: dict, output: Path, phase, *, grip=None) -> dict:
    if not assessment.get("motion_feedback_valid"):
        raise ValueError(f"抬升运动反馈异常（{assessment['reason']}），停止转运")
    phase("check_loaded_clearance")
    automatic = destination.get("automatic")

    def verify_lift(target):
        snapshot = devices.verify_pose(target)
        if automatic:
            check_vertical_z(snapshot.tcp_pose, pick["lift_target"])
        return snapshot

    start = verify_lift(pick["lift_target"])
    plan = plan_hover(transport, start.tcp_pose, start.joint_rad, destination)
    goal = plan["tcp_path"][-1]
    atomic_json(output / "hover_plan.json", plan)
    if plan["hover_mode"] == "vertical_staged":
        dx, dy = plan["remaining_xy_mm"]
        print(f"高位正上方无竖直解，先停在竖直预备位。后续对中还需 X {dx:+.2f}、Y {dy:+.2f} mm。")
    if not automatic:
        confirm_clearance(devices, destination["slot"], start.tcp_pose, goal)
    verify_lift(pick["lift_target"])
    # Keep the stationary image and raw feedback for review after the manual check.
    evidence.checkpoint("before_transfer", pick["lift_target"])
    if grip:
        grip.record_hold("before_transfer")
    if automatic:
        assessment["contact_check"] = confirm_pick(evidence, automatic)
    current = verify_lift(start.tcp_pose)
    confirmed_mode = plan["hover_mode"]
    plan = plan_hover(transport, current.tcp_pose, current.joint_rad, destination)
    if plan["hover_mode"] != confirmed_mode:
        raise ValueError("等待期间悬停路径已变化，停止转运")
    goal = plan["tcp_path"][-1]
    plan["operator_confirmed"] = not automatic
    atomic_json(output / "hover_plan.json", plan)
    phase("loaded_transfer_to_hover")

    def check_transfer(pose, *, at_goal=False):
        _check_height(pose)
        if automatic:
            _check_transfer_y(pose, plan["start_tcp"], goal, at_goal=at_goal)
        if vertical_tilt_rad(pose) > plan["maximum_tilt_rad"]:
            raise ValueError("持管转运实际倾角超限，停止转运")

    def monitor_transfer_pose():
        evidence.record("hover_transfer")
        if automatic:
            check_width(evidence.samples[-1], automatic)
        check_transfer(evidence.samples[-1]["flange_pose"])

    check_transfer(verify_lift(current.tcp_pose).tcp_pose)
    transport.execute_prepared(plan, plan["speed_percent"], progress_callback=monitor_transfer_pose)
    check_transfer(devices.verify_pose(goal).tcp_pose, at_goal=True)
    hold = devices.hold()
    if not hold.get("requested"):
        raise ValueError("无法确认悬停保持指令")
    phase("capture_loaded_hover")
    evidence.checkpoint("at_hover", goal)

    def capture(view, station):
        projection = devices.mark_target(destination["prior"], view)
        if not automatic:
            return projection, None
        from tube_sorting.common.vision.observation.close_rack import refine_target_view
        check_transfer(evidence.samples[-1]["flange_pose"], at_goal=True)
        check_station(evidence.samples, station, automatic)
        _, refinement = refine_target_view(view)
        if (refinement.get("status") != "refined" or refinement.get("box_id") != 2
                or refinement.get("slot") != destination["slot"]):
            raise ValueError("高位悬停未能复核目标槽，停止下降")
        return projection, refinement

    view = output / "hover_view"
    projection, refinement = capture(view, "at_hover")
    correction = {}
    if automatic and automatic.get("loaded_servo"):
        from .loaded_alignment import confirm_hover

        def recapture(path):
            evidence.checkpoint(path.name, goal)
            capture(path, path.name)

        root = checked_reference(destination["aligned_pose"], output).parent
        correction["loaded_alignment"] = confirm_hover(
            root, view, destination["prior"], destination["tcp_offset_flange_m"],
            automatic["loaded_hover_limit_m"], recapture)
    return {"slot": destination["slot"], "hold": hold, "projection": projection, **correction,
            **({"automatic": automatic, "refinement": refinement,
                "estimated_entry_z_m": assessment["contact_check"]["estimated_entry_z_m"]} if automatic else {}),
            "base_rise_mm": BASE_RISE_MM, "hover_mode": plan["hover_mode"],
            "remaining_xy_mm": plan["remaining_xy_mm"], "speed_percent": plan["speed_percent"],
            "image": file_reference(output / "hover_view/current/wrist_original.png"),
            "operator_confirmed_before_transfer": not automatic, "placement_executed": False}


def prepare_destination(root: Path, source: str, target: str, reference: Path, hover_z_m: float,
                        base_forward_75mm: bool = False, *, automatic: bool = False) -> dict:
    """Obtain a new empty-jaw alignment and survey before the source pick."""
    from tube_sorting.visual_servo.interface.slot_approach_cli import main as align

    if not automatic and not sys.stdin.isatty():
        raise ValueError("悬停检查需要交互终端")
    status = align(["--execute", "--central-placement", "--slot", target, "--align-only",
                    "--reference", str(reference), "--output", str(root),
                    *(["--base-forward-75mm"] if base_forward_75mm else [])],
                   **({"auto_source": source} if automatic else {}))
    if status != 0:
        raise ValueError("空爪对准失败，不抓取")
    report = json.loads((root / "run_report.json").read_text())
    if (report["status"] != "completed" or report["operation"] != "central_placement_align"
            or report["slot"] != target or not report["alignment"]["passed"]
            or not report["servo_executed"] or report["placement_executed"]):
        raise ValueError("没有本次目标槽的空爪对准证据")
    check_occupancy(root, source, target)
    pose = json.loads(checked_reference(report["aligned_pose"], root).read_text())
    prior = json.loads((root / "target_prior.json").read_text())
    if (pose["slot"] != target or prior["slot"] != target or not pose["alignment_confirmation"]["passed"]
            or pose["nominal_alignment_flange_z_m"] != ALIGN_Z_M or hover_z_m != MIN_TRANSFER_Z_M):
        raise ValueError("对准位姿与目标不符")
    return {"slot": target, "flange_pose_m_rad": pose["flange_pose_m_rad"], "hover_z_m": hover_z_m,
            "aligned_pose": report["aligned_pose"], "prior": prior}
