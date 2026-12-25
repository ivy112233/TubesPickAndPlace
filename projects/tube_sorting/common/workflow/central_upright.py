"""Align above the neighbours, verify the stop, then descend vertically. No release."""

import json
from pathlib import Path
import select
import sys
import termios

import numpy as np
from scipy.spatial.transform import Rotation

from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from tube_sorting.common.vision.observation.close_rack import refine_target_view
from ..recording.central_pick import CentralPickEvidence
from ..recording.storage import atomic_json, json_value
from tube_sorting.common.kinematics.kinematics import rotation_error_rad, vertical_pose, vertical_tilt_rad
from tube_sorting.common.kinematics.model import PiperModel
from tube_sorting.common.motion.service import Transport
from .central_auto import TRANSFER_Y_TOL_M, check_station, check_vertical_z, check_width
from .central_heights import ALIGN_Z_M, BASE_RISE_MM, MIN_TRANSFER_Z_M, XY_ALIGN_Z_M
from .central_hover import _hover_goal, _linear_plan, plan_descent, plan_vertical_drop, transfer_height_m
from .errors import ExecutionCancelled
from .slot_approach_common import load_settings
from .types import RobotSnapshot, finite_vector, slot_indices

# Match PiperDriver's placement_approach XY arrival tolerance.
ALIGN_XY_TOL_M = .001


def load_hover(root: Path, config, *, automatic: dict | None = None) -> tuple[dict, dict, RobotSnapshot]:
    """Bind the previous high hold to the measured alignment from that same run."""
    root = root.resolve()
    pick = root / "pick"
    report = json.loads((pick / "run_report.json").read_text())
    if (report["status"] != "completed" or report["phase"] != "hover_complete_hold"
            or not report["grasp_executed"] or report["placement_executed"]
            or report["release_command_started"] or (pick / "release_started.json").exists()
            or not report["final_hold"]["requested"]
            or report["hover"].get("automatic") != automatic
            or report["hover"]["operator_confirmed_before_transfer"] is not (not automatic)):
        raise ValueError("只能从已完成、未松爪的高位悬停记录继续")
    mode = report["hover"].get("hover_mode")
    if (report["hover"].get("base_rise_mm") != BASE_RISE_MM
            or mode not in ("vertical_staged", "vertical_direct", "tilted")):
        raise ValueError("基座高度或悬停模式不匹配，不能续用改装前的悬停记录")
    path = checked_reference(report["prepared_destination"], pick)
    if path != root / "destination/aligned_pose.json":
        raise ValueError("空爪对准记录与悬停目录不一致")
    pose = json.loads(path.read_text())
    slot = report["hover_slot"]
    slot_indices(slot)
    prior = json.loads((root / "destination/target_prior.json").read_text())
    if (slot != pose["slot"] or slot != prior["slot"] or slot != report["hover"]["slot"]
            or pose["box_id"] != 2 or prior["box_id"] != 2 or not pose["alignment_confirmation"]["passed"]
            or pose["nominal_alignment_flange_z_m"] != ALIGN_Z_M or pose["command_reference"] != "piper_flange"
            or pose["position_frame"] != "base" or pose["position_unit"] != "metres"
            or pose["angle_unit"] != "radians" or not np.allclose(pose["sdk_tcp_offset_m_rad"], 0)):
        raise ValueError("目标槽、空爪示教高度或坐标系不一致")
    settings = load_settings(config.path("config/slot_approach.yaml"))
    settings["speed_percent"] = 10
    offset = settings["tcp_offset_flange_m"]
    if (not np.allclose(report["settings"]["tcp_offset_flange_m"], offset)
            or not np.allclose(offset, [0., 0., .113])
            or not np.allclose(physical_tcp(pose["flange_pose_m_rad"], offset), pose["physical_tcp_xyz_m"])):
        raise ValueError("物理夹持点偏置与悬停记录不一致")
    geometry = json.loads(config.path("data/geometry/central_aruco/rack_geometry_m.json").read_text())
    mouth_height = float(geometry["racks"]["2"]["tube_mouth_height_m"])
    if not np.isfinite(mouth_height) or mouth_height <= 0:
        raise ValueError("盒 2 管口高度无效")
    destination = dict(pose, prior=prior, tcp_offset_flange_m=offset, tilt_enabled=mode == "tilted",
                       mouth_height_m=mouth_height,
                       staged=mode == "vertical_staged", hover_mode=mode,
                       aligned_pose=report["prepared_destination"])
    if automatic:
        entry = report["hover"]["estimated_entry_z_m"]
        if not automatic["entry_z_m"] <= entry < automatic["entry_limit_m"]:
            raise ValueError("自动转运净空记录异常")
        destination["estimated_entry_z_m"] = entry
        if automatic.get("loaded_servo"):
            from .loaded_alignment import cross_check_hover, hover_decision
            result = report["hover"]["loaded_alignment"]
            limit_m = automatic["loaded_hover_limit_m"]
            checks = None
            if len(result.get("frames", [])) == 5:
                checks = cross_check_hover(root / "destination", pick / "hover_view", prior, offset,
                                      limit_m, result["frames"])
            if (result["slot"] != slot or not result.get("frames")
                    or result != hover_decision(result["frames"], limit_m, checks)):
                raise ValueError("持管纠偏记录无效")
            shift = finite_vector(result["shift_xy_m"], 2, "loaded correction")
            checked_reference(result["reference"], pick)
            for frame in result["frames"]:
                checked_reference(frame["measurement"], pick)
            destination["loaded_alignment"] = result
            destination["empty_flange_pose"] = pose["flange_pose_m_rad"]
            # Translate the destination only. The existing staged hover must not move.
            for key in ("flange_pose_m_rad", "physical_tcp_xyz_m"):
                updated = np.array(pose[key], float)
                updated[:2] += shift
                destination[key] = updated.tolist()
    saved = RobotSnapshot(**report["final_feedback"])
    return destination, settings, saved


def physical_tcp(pose, offset):
    return np.asarray(pose[:3]) + Rotation.from_euler("xyz", pose[3:]).apply(offset)


def plan_upright(transport, actual, destination: dict) -> dict:
    """Validate both segments and clearance before moving from the measured hover."""
    config = transport.config
    arm = config["arm"]
    start = finite_vector(actual.tcp_pose, 6, "actual hover pose")
    start_dest = dict(destination)
    if "empty_flange_pose" in destination:
        start_dest["flange_pose_m_rad"] = destination["empty_flange_pose"]
    expected = _hover_goal(start_dest, transfer_height_m(config))
    pos_tol = arm["motion_position_tolerance_m"]
    angle_tol = arm["motion_orientation_tolerance_rad"]
    if (start[2] < MIN_TRANSFER_Z_M or np.linalg.norm(start[:3] - expected[:3]) > pos_tol
            or rotation_error_rad(start[3:], expected[3:]) > angle_tol):
        raise ValueError("当前位置与保存的悬停点不符，不自动移动至起点")
    offset = destination["tcp_offset_flange_m"]
    aligned = finite_vector(destination["physical_tcp_xyz_m"], 3, "aligned TCP")
    tcp0 = physical_tcp(start, offset)
    approach, drop = plan_descent(transport, start, actual.joint_rad, destination)
    goal = np.asarray(drop["tcp_path"][-1])
    plan = dict(start_tcp=start, approach=approach, vertical_drop=drop,
                keep_vertical=approach["keep_vertical"], collision_certified=False,
                tcp_path=approach["tcp_path"] + drop["tcp_path"],
                joint_path=approach["joint_path"] + drop["joint_path"],
                minimum_joint_limit_margin_rad=min(approach["minimum_joint_limit_margin_rad"],
                                                   drop["minimum_joint_limit_margin_rad"]))
    expected_tcp = physical_tcp(expected, offset)
    poses = np.vstack([start, plan["tcp_path"]])
    tilt = np.array([vertical_tilt_rad(p) for p in poses])
    tcp = np.array([physical_tcp(p, offset) for p in poses])
    expected_xy = np.tile(aligned[:2], (len(poses), 1))
    n = len(approach["tcp_path"]) + 1
    expected_xy[:n] = np.linspace(tcp0[:2], aligned[:2], n)
    deviation = np.linalg.norm(tcp[:, :2] - expected_xy, axis=1)
    if (np.any(np.diff(poses[:, 2]) >= 0) or np.any(np.diff(tilt) > 1e-9)
            or np.any(poses[:, 2] < ALIGN_Z_M) or max(deviation) > pos_tol
            or np.linalg.norm(tcp0[:2] - expected_tcp[:2]) > pos_tol):
        raise ValueError("下降回正轨迹或夹持点 XY 偏差超限")
    # Conservative vertical sweep for an axial tube above a positive-Z divider:
    # its length from the flange cannot exceed start_Z / cos(initial tilt).
    extra_drop = start[2] * (1 / np.cos(tilt[0]) - 1)
    # Reserve arrival error during the lateral sweep as well as at the final stop.
    mouth = destination["mouth_height_m"]
    required = start[2] - min(ALIGN_Z_M, XY_ALIGN_Z_M - mouth) + pos_tol + extra_drop
    plan.update(slot=destination["slot"], speed_percent=10, goal_flange=goal,
                xy_align_flange_m_rad=approach["tcp_path"][-1],
                mouth_height_mm=mouth * 1000, extra_drop_mm=extra_drop * 1000,
                hover_mode=destination["hover_mode"], base_rise_mm=BASE_RISE_MM,
                start_tilt_deg=np.degrees(tilt[0]), target_tcp_xy_m=aligned[:2],
                start_tcp_xy_error_mm=(tcp0[:2] - aligned[:2]) * 1000,
                flange_delta_mm=(goal[:3] - start[:3]) * 1000,
                predicted_physical_tcp_path_m=tcp, predicted_tilt_deg=np.degrees(tilt),
                max_xy_interpolation_error_mm=max(deviation) * 1000,
                clearance_required_mm=required * 1000,
                position_tolerance_m=pos_tol, angle_tolerance_rad=angle_tol, tcp_offset_flange_m=offset)
    return json_value(plan)


def _read_confirmation(devices, prompt: str) -> list[str]:
    if not sys.stdin.isatty():
        raise ExecutionCancelled("下降测试需要交互终端")
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    print(prompt, flush=True)
    while True:
        devices.check()
        if select.select([sys.stdin], [], [], .1)[0]:
            return sys.stdin.readline().upper().split()


def confirm_clearance(devices, plan: dict) -> float:
    """Require a measured gap, not a default approval or buffered keystroke."""
    dx, dy, _ = plan["flange_delta_mm"]
    parts = _read_confirmation(devices, (
        f"盒2 {plan['slot']} 先下降至法兰 Z={XY_ALIGN_Z_M*1000:g} mm，完成 X {dx:+.2f}、"
        f"Y {dy:+.2f} mm 补偿。停稳复核后再竖直下降至 {ALIGN_Z_M*1000:g} mm。"
        f"管底与分格板上表面的垂直净空必须大于 {plan['clearance_required_mm']:.3f} mm。\n"
        "从侧面核对夹持稳定、管轴竖直、目标槽为空、架体未移动，整段路径避开邻管和分格板。"
        "人员和量具退出后，输入槽号及扣除测量误差的实测净空毫米数，用空格分隔。回车停止。"))
    if len(parts) != 2 or parts[0] != plan["slot"]:
        raise ExecutionCancelled("未确认对中条件，不下降")
    return float(parts[1])


def check_clearance(gap_mm: float, plan: dict) -> None:
    # The tip is below the gripper TCP and the divider is above base Z=0.
    upper_mm = plan["predicted_physical_tcp_path_m"][0][2] * 1000
    if not np.isfinite(gap_mm) or not plan["clearance_required_mm"] < gap_mm < upper_mm:
        raise ValueError("实测净空不足或无效，保持高位，不下降")


def _aligned_xy(delta):
    return abs(delta[0]) <= ALIGN_XY_TOL_M + 1e-12 and abs(delta[1]) <= TRANSFER_Y_TOL_M + 1e-12


def check_progress(pose, plan: dict, *, vertical: bool = False) -> None:
    """Check the active segment only, including physical TCP and flange-axis drift."""
    p = finite_vector(pose, 6, "upright feedback")
    segment = plan["vertical_drop"] if vertical else plan["approach"]
    start, end = np.asarray(segment["start_tcp"]), np.asarray(segment["tcp_path"][-1])
    tol = plan["position_tolerance_m"]
    if not end[2] - tol <= p[2] <= start[2] + tol:
        raise ValueError("下降高度超限")
    # Project onto the 3D chord. Using only Z amplifies noise on the short first leg.
    delta = end[:3] - start[:3]
    f = np.clip((p[:3] - start[:3]) @ delta / (delta @ delta), 0., 1.)
    expected = start[3:] + f * ((end[3:] - start[3:] + np.pi) % (2 * np.pi) - np.pi)
    if segment["keep_vertical"] and vertical_tilt_rad(p) > plan["angle_tolerance_rad"]:
        raise ValueError("竖直下降倾角超限")
    if rotation_error_rad(p[3:], expected) > plan["angle_tolerance_rad"]:
        raise ValueError("回正姿态偏离下降轨迹")
    tcp = physical_tcp(p, plan["tcp_offset_flange_m"])
    xy = np.asarray(plan["target_tcp_xy_m"])
    if vertical:
        if (not _aligned_xy(p[:2] - start[:2])
                or not _aligned_xy(tcp[:2] - xy)):
            raise ValueError("竖直段 XY 偏离对中轴线")
    else:
        xy = xy + (1 - f) * np.array(plan["start_tcp_xy_error_mm"]) / 1000
        if (np.linalg.norm(tcp[:2] - xy) > tol
                or np.linalg.norm(p[:3] - start[:3] - f * delta) > tol):
            raise ValueError("夹持点 XY 或高度偏离补偿轨迹")


def _verify_corner(devices, plan: dict) -> tuple[RobotSnapshot, dict]:
    corner = np.asarray(plan["xy_align_flange_m_rad"])
    actual = devices.verify_pose(corner)
    p = actual.tcp_pose
    check_progress(p, plan)
    tcp = physical_tcp(p, plan["tcp_offset_flange_m"])
    error = tcp[:2] - plan["target_tcp_xy_m"]
    tilt = vertical_tilt_rad(p)
    check_vertical_z(p, corner)
    if (not _aligned_xy(error) or not _aligned_xy(p[:2] - corner[:2])
            or tilt > plan["angle_tolerance_rad"]):
        raise ValueError("高位对中 XY 或倾角超限，不进入竖直段")
    gap = plan["estimated_clearance_mm"] if "estimated_clearance_mm" in plan else plan["measured_clearance_mm"]
    remaining = (gap - plan["extra_drop_mm"]
                 - (plan["start_tcp"][2] - p[2]) * 1000)
    mouth_gap = remaining - plan["mouth_height_mm"]
    if mouth_gap <= 0 or remaining <= (p[2] - ALIGN_Z_M + plan["position_tolerance_m"]) * 1000:
        raise ValueError("中间位剩余净空不足，不进入竖直段")
    return actual, dict(feedback=json_value(actual), tcp_xy_error_mm=error * 1000,
                        tilt_deg=np.degrees(tilt), estimated_gap_to_mouth_mm=mouth_gap,
                        estimated_gap_to_grid_mm=remaining)


def _align_tube(devices, transport, destination, live, output, evidence, report, profile, move):
    from tube_sorting.visual_servo.workflow import tube_slot
    from .loaded_alignment import measure_loaded

    root = checked_reference(destination["aligned_pose"], output).parent
    limit = profile["loaded_hover_limit_m"]
    offset = live["tcp_offset_flange_m"]
    log = report["tube_slot"] = {}

    def capture(name):
        report["phase"] = name
        view = output / name
        devices.mark_target(destination["prior"], view)
        refine_target_view(view)
        reg = measure_loaded(root, view, destination["prior"], offset, ALIGN_XY_TOL_M, verify=True)
        m = tube_slot.measure(root, view, destination, profile, reg, high=True)
        log[name] = file_reference(view / "tube_slot.json")
        log[name + "_registration"] = file_reference(view / "loaded_alignment.json")
        evidence.checkpoint(name, live["xy_align_flange_m_rad"])
        check_station(evidence.samples, name, profile)
        actual, stop = _verify_corner(devices, live)
        if (stop["estimated_gap_to_mouth_mm"] <= 1000 * live["position_tolerance_m"]
                or np.linalg.norm(actual.tcp_pose[:3] - np.array(m["flange"])[:3, 3]) > tube_slot.MIN_STEP_M):
            raise ValueError("管槽采样后位姿变化或邻管净空不足")
        return m, actual

    first, current = capture("tube_slot_before")
    initial = np.array(destination["loaded_alignment"]["shift_xy_m"])
    delta = tube_slot.bounded_step(first, initial, limit, ALIGN_XY_TOL_M)
    log["step_xy_m"] = delta.tolist()
    print(f"274 mm 管槽修正 {delta * 1000} mm", flush=True)
    last = first
    if np.linalg.norm(delta):
        target = np.array(live["target_tcp_xy_m"]) - initial + first["measured_tcp_delta_m"] + delta
        start = np.asarray(current.tcp_pose)
        goal = vertical_pose(start)
        goal[:2] = target
        # Account for actual TCP eccentricity when returning roll/pitch to vertical.
        if not 0 < np.linalg.norm(goal[:2] - start[:2]) <= ALIGN_XY_TOL_M:
            raise ValueError("管槽法兰补偿步长无效或超限")
        approach = _linear_plan(transport, start, current.joint_rad, goal, keep_vertical=True)
        plan_vertical_drop(transport, goal, approach["joint_path"][-1])
        live.update(approach=approach, target_tcp_xy_m=target.tolist(), xy_align_flange_m_rad=goal.tolist(),
                    start_tcp_xy_error_mm=((physical_tcp(start, offset)[:2] - target) * 1000).tolist())
        for p in [start, *approach["tcp_path"]]:
            check_progress(p, live)
        atomic_json(output / "tube_slot_plan.json", approach)
        move(approach, "tube_slot_adjust")
        devices.arm.driver.wait_for_tcp_still()
        _verify_corner(devices, live)
        last, _ = capture("tube_slot_after")
        tube_slot.verify(last, first, ALIGN_XY_TOL_M, report=log)
    log["target_tcp_xy_m"] = live["target_tcp_xy_m"]
    return last


def execute_upright(devices, transport, destination, saved, output, evidence, report,
                    *, automatic: dict | None = None) -> None:
    """Never recover to the archived pose. Only descend if still there."""
    def current_plan():
        current = devices.verify_pose(saved.tcp_pose)
        if np.max(np.abs(current.joint_rad - saved.joint_rad)) > transport.config["arm"]["joint_tolerance_rad"]:
            raise ValueError("当前关节与保存的悬停位不符，不下降")
        return plan_upright(transport, current, destination)

    report["phase"] = "check_hover"
    plan = current_plan()
    evidence.checkpoint("before_upright", plan["start_tcp"])
    report["phase"] = "confirm_clearance"
    plan = current_plan()
    if automatic:
        check_station(evidence.samples, "before_upright", automatic)
        live = current_plan()
        gap = (live["start_tcp"][2] - destination["estimated_entry_z_m"]) * 1000
        clearance = dict(estimated_clearance_mm=gap, automatic=automatic)
    else:
        gap = confirm_clearance(devices, plan)
        check_clearance(gap, plan)
        live = current_plan()
        clearance = dict(measured_clearance_mm=gap)
    check_clearance(gap, live)
    live.update(**clearance, operator_confirmed=not automatic)
    atomic_json(output / "upright_plan.json", live)

    def move(segment, phase, *, vertical=False):
        def progress():
            evidence.record(phase)
            if automatic:
                check_width(evidence.samples[-1], automatic)
            check_progress(evidence.samples[-1]["flange_pose"], live, vertical=vertical)
            if phase == "tube_slot_adjust":
                check_vertical_z(evidence.samples[-1]["flange_pose"], [0, 0, XY_ALIGN_Z_M])

        report.update(phase=phase, motion_requested=True)
        atomic_json(output / "run_report.json", report)
        transport.execute_prepared(segment, live["speed_percent"], progress_callback=progress)

    report.update(**clearance,
                  clearance_required_mm=live["clearance_required_mm"], flange_delta_mm=live["flange_delta_mm"],
                  start_tilt_deg=live["start_tilt_deg"],
                  minimum_joint_limit_margin_deg=np.degrees(live["minimum_joint_limit_margin_rad"]))
    move(live["approach"], "early_xy_alignment")
    report["phase"] = "verify_xy_alignment"
    devices.arm.driver.wait_for_tcp_still()
    evidence.checkpoint("at_xy_alignment", live["xy_align_flange_m_rad"])
    actual, stop = _verify_corner(devices, live)
    report.update(phase="confirm_vertical_drop", xy_alignment=stop)
    atomic_json(output / "run_report.json", report)
    tube_previous = None
    if automatic:
        check_station(evidence.samples, "at_xy_alignment", automatic)
        if automatic.get("tube_slot"):
            tube_previous = _align_tube(devices, transport, destination, live, output, evidence,
                                        report, automatic, move)
    else:
        dx, dy = stop["tcp_xy_error_mm"]
        answer = _read_confirmation(devices, (
            f"已停稳，法兰 Z={actual.tcp_pose[2]*1000:.2f} mm，夹持点 XY 误差 ({dx:+.2f}, {dy:+.2f}) mm，"
            f"倾角 {stop['tilt_deg']:.2f}°，估算管底高于邻管口 {stop['estimated_gap_to_mouth_mm']:.2f} mm。"
            f"从侧面确认管底已对准、未滑移且下方无干涉，人员退出后输入 {live['slot']} Z "
            f"竖直下降至 {ALIGN_Z_M*1000:g} mm。其他输入停止并保持。"))
        if answer != [live["slot"], "Z"]:
            raise ExecutionCancelled("未确认竖直下降，保持夹持")
    devices.arm.driver.wait_for_tcp_still()
    actual, report["xy_alignment"] = _verify_corner(devices, live)
    drop = plan_vertical_drop(transport, actual.tcp_pose, actual.joint_rad)
    live["vertical_drop"] = drop
    for p in [drop["start_tcp"], *drop["tcp_path"]]:
        check_progress(p, live, vertical=True)
    atomic_json(output / "vertical_drop_plan.json", drop)
    report["minimum_joint_limit_margin_deg"] = np.degrees(min(
        live["approach"]["minimum_joint_limit_margin_rad"], drop["minimum_joint_limit_margin_rad"]))
    goal = drop["tcp_path"][-1]
    move(drop, "vertical_drop", vertical=True)
    actual = devices.verify_pose(goal)
    check_progress(actual.tcp_pose, live, vertical=True)
    check_vertical_z(actual.tcp_pose, goal)
    report["final_hold"] = devices.hold()
    if not report["final_hold"].get("requested"):
        raise RuntimeError("未能确认回正后关节保持")
    report["phase"] = "capture_upright"
    evidence.checkpoint("at_upright", goal)
    if automatic:
        check_station(evidence.samples, "at_upright", automatic)
    view = output / "upright_view"
    devices.mark_target(destination["prior"], view)
    actual = devices.verify_pose(goal)
    check_progress(actual.tcp_pose, live, vertical=True)
    check_vertical_z(actual.tcp_pose, goal)
    tcp = physical_tcp(actual.tcp_pose, live["tcp_offset_flange_m"])
    report.update(final_feedback=json_value(actual), final_flange_z_mm=actual.tcp_pose[2] * 1000,
                  final_tilt_deg=np.degrees(vertical_tilt_rad(actual.tcp_pose)),
                  final_tcp_xy_error_mm=(tcp[:2] - live["target_tcp_xy_m"]) * 1000,
                  image=file_reference(view / "current/wrist_original.png"))
    # A refined rack projection still cannot prove that the tube tip is centred.
    try:
        _, report["refinement"] = refine_target_view(view)
    except (ValueError, OSError, KeyError) as error:
        report["refinement"] = {"status": "unverified", "error": str(error)}
    if automatic and (report["refinement"].get("status") != "refined"
                      or report["refinement"].get("box_id") != 2
                      or report["refinement"].get("slot") != destination["slot"]):
        raise ValueError("持管近景未能复核目标槽，停止插管")
    if automatic and automatic.get("loaded_servo"):
        from .loaded_alignment import measure_loaded
        root = checked_reference(destination["aligned_pose"], output).parent
        report["loaded_alignment"] = destination["loaded_alignment"]
        report["loaded_verification"] = measure_loaded(
            root, view, destination["prior"], destination["tcp_offset_flange_m"], ALIGN_XY_TOL_M, verify=True)
        if tube_previous is not None:
            from tube_sorting.visual_servo.workflow import tube_slot
            report["phase"] = "verify_tube_slot"
            frames = []
            review = report["loaded_verification"]
            for index, name in enumerate(tube_slot.LOW_VIEWS):
                if index:
                    view = output / name
                    devices.mark_target(destination["prior"], view)
                    refine_target_view(view)
                    review = measure_loaded(root, view, destination["prior"], destination["tcp_offset_flange_m"],
                                            ALIGN_XY_TOL_M, verify=True)
                m = tube_slot.measure(root, view, destination, automatic, review, high=False,
                                      reference=tube_previous)
                frames.append(m)
                report["tube_slot"][name] = file_reference(view / "tube_slot.json")
                report["tube_slot"][name + "_registration"] = file_reference(view / "loaded_alignment.json")
            tube_slot.verify_low(frames, tube_previous, ALIGN_XY_TOL_M)
            # Check the held pose and contact again after the extra acquisitions.
            evidence.checkpoint("after_tube_slot", goal)
            check_station(evidence.samples, "after_tube_slot", automatic)
            actual = devices.verify_pose(goal)
            check_progress(actual.tcp_pose, live, vertical=True)
            check_vertical_z(actual.tcp_pose, goal)
            tcp = physical_tcp(actual.tcp_pose, live["tcp_offset_flange_m"])
            report.update(final_feedback=json_value(actual), final_flange_z_mm=actual.tcp_pose[2] * 1000,
                          final_tilt_deg=np.degrees(vertical_tilt_rad(actual.tcp_pose)),
                          final_tcp_xy_error_mm=(tcp[:2] - live["target_tcp_xy_m"]) * 1000)
            residual = np.median([m["correction_xy_m"] for m in frames], axis=0)
            report["tube_slot"]["median_residual_mm"] = (residual * 1000).tolist()
            print(f"257 mm 管帽及管槽 {len(frames)} 帧复核通过，残差中位数 {residual * 1000} mm")
    report["phase"] = "upright_complete_hold"


def run(config, root: Path, output: Path, *, execute: bool = False, devices_factory=None,
        automatic: dict | None = None) -> dict:
    """Offline by default. Reuse only the initial hover evidence, never its commands."""
    destination, settings, saved = load_hover(root, config, automatic=automatic)
    preview = plan_upright(Transport(PiperModel(config), config), saved, destination)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "precheck.json", preview)
    report = dict(source=file_reference(root / "pick/run_report.json"), output=str(output),
                  aligned_pose=destination["aligned_pose"], slot=destination["slot"],
                  base_rise_mm=BASE_RISE_MM, hover_mode=destination["hover_mode"],
                  mode="execute" if execute else "offline", phase="precheck", status="running",
                  hardware_operated=False, motion_requested=False, gripper_command_sent=False,
                  placement_executed=False, release_command_started=False, cleanup=[],
                  clearance_required_mm=preview["clearance_required_mm"],
                  flange_delta_mm=preview["flange_delta_mm"], start_tilt_deg=preview["start_tilt_deg"],
                  minimum_joint_limit_margin_deg=np.degrees(preview["minimum_joint_limit_margin_rad"]))
    devices = evidence = None
    try:
        if not execute:
            report.update(status="completed", phase="offline_precheck")
            return report
        if not automatic and not sys.stdin.isatty():
            raise ValueError("实机回正需要交互终端")
        calibration = json.loads(config.path(settings["handeye_path"]).read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("需要已验收的手眼标定")
        if devices_factory is None:
            from ..hardware.grasp_only import GraspDevices
            devices_factory = GraspDevices
        devices = devices_factory(config, settings)
        report.update(hardware_operated=True, phase="startup")
        devices.open(calibration)
        evidence = CentralPickEvidence(devices, output, saved.gripper_m)
        with devices.monitor():
            execute_upright(devices, Transport(devices.arm, config), destination, saved, output, evidence, report,
                            automatic=automatic)
        report["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, ExecutionCancelled)) else "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        if report["motion_requested"]:
            try:
                report["failure_hold"] = devices.hold()
            except Exception as hold_error:
                report["cleanup"].append({"hold": str(hold_error)})
    finally:
        for resource in (evidence, devices):
            if resource is not None:
                try:
                    report["cleanup"].extend(resource.close() or [])
                except Exception as error:
                    report["cleanup"].append({"close": str(error)})
        if report["cleanup"]:
            report["status"] = "failed"
        atomic_json(output / "run_report.json", report)
    return report
