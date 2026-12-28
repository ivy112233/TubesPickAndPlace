"""Checks for one upright central-rack transfer with a measured clearance reference."""

import json
from pathlib import Path

import numpy as np
import yaml

from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from ..recording.central_pick import CONTACT_MIN_N, CONTACT_SAMPLES, WIDTH_BAND_M, assess_pick
from .central_heights import ALIGN_Z_M, GRASP_VIEW_X_SHIFT_MM, MIN_TRANSFER_Z_M, XY_ALIGN_Z_M
from .types import finite_vector

TRANSFER_Y_TOL_M = .0015
VERTICAL_Z_TOL_M = .0015
RELEASE_Z_M = .243
OPEN_WIDTH_M = .010  # Grasp alignment and empty reset after pressing.
RELEASE_WIDTH_M = .012


def check_vertical_z(pose, goal):
    error = pose[2] - goal[2]
    if not abs(error) <= VERTICAL_Z_TOL_M + 1e-12:
        raise ValueError(f"竖直运动 Z 到位误差 {error * 1000:+.3f} mm 超限")


def insertion_speeds(options: dict) -> dict:
    """Keep 3% for missing values in old automatic profiles."""
    speeds = {}
    for key in ("insert_descent_speed_percent", "post_release_speed_percent"):
        value = options.get(key, 3)
        if type(value) is not int or not 1 <= value <= 100:
            raise ValueError(f"{key} 必须为 1 至 100 的整数")
        speeds[key] = value
    return speeds


def load_profile(config, root: Path, slot: str, reference: Path) -> dict:
    """Read only geometry and grip conditions. Never resume or replay a motion."""
    from dataclasses import replace
    from tube_sorting.common.kinematics.model import PiperModel
    from tube_sorting.common.motion.service import Transport
    from .central_insert import _plan, load_upright
    from .central_upright import load_hover

    root = root.resolve()
    ctx, _, saved = load_upright(config, root)
    record = json.loads((root / "run_report.json").read_text())
    pick_path = checked_reference(record["source"], root)
    dest, _, hover = load_hover(pick_path.parent.parent, config)
    profile = hover_profile(config, pick_path, dest, hover, slot, reference,
                            clearance_mm=record["measured_clearance_mm"], held_width=saved.gripper_m,
                            width_tol=ctx["width_tol"], min_target=ctx["min_target"])
    profile["clearance_source"] = file_reference(root / "run_report.json")
    model = Transport(PiperModel(config), config)
    down = _plan(model, saved, ctx, RELEASE_Z_M)
    bottom = replace(saved, tcp_pose=down["tcp_path"][-1], joint_rad=down["joint_path"][-1])
    _plan(model, bottom, ctx, saved.tcp_pose[2])
    return profile


def hover_profile(config, pick_path: Path, dest: dict, hover, slot: str, reference: Path, *,
                  clearance_mm: float, held_width: float, width_tol: float, min_target: float,
                  fixed_batch: bool = False) -> dict:
    """Combine a verified hover with the clearance specified for its height."""
    root = pick_path.parent.parent
    tol = config["arm"]["motion_position_tolerance_m"]
    entry = float(hover.tcp_pose[2]) - clearance_mm / 1000
    if not np.isfinite(entry) or not 0 < held_width < OPEN_WIDTH_M - width_tol:
        raise ValueError("净空或持管反馈无效")
    pick = json.loads(pick_path.read_text())["settings"]
    survey = json.loads((pick_path.parent.parent / "destination/run_report.json").read_text())
    if (slot != dest["slot"] or dest["tilt_enabled"]
            or survey["servo_reference"]["profile"] != file_reference(reference)
            or pick["observation_x_shift_mm"] != GRASP_VIEW_X_SHIFT_MM):
        raise ValueError("净空记录的目标槽、姿态、示教或底座位置不匹配")
    sources = dest["prior"]["sources"]
    for key in ("geometry", "handeye"):
        checked_reference(sources[key], root)
    checked_reference(pick["grasp_reference"]["profile"], root)
    close_file = pick_path.parent / "pick_evidence/after_close.json"
    close_z = json.loads(close_file.read_text())["verified_feedback"]["tcp_pose"][2]
    if not abs(close_z - pick["grip_flange_z_m"]) <= tol:
        raise ValueError("净空参考的闭爪高度异常")
    mouth = dest["mouth_height_m"]
    if (not min_target <= RELEASE_Z_M
            or RELEASE_Z_M + VERTICAL_Z_TOL_M >= entry - tol
            or entry + tol >= min(ALIGN_Z_M, XY_ALIGN_Z_M - mouth)
            or entry + mouth >= MIN_TRANSFER_Z_M):
        raise ValueError("净空记录不支持自动转运或 243 mm 松爪")
    # Freeze the limits and insertion speed in the cycle profile. Later stages use separate Config instances.
    from .loaded_alignment import hover_limit_m
    options = yaml.safe_load(config.path("config/central_grasp.yaml").read_text())
    reference_width = pick["grasp"]["grip_width_m"]
    if fixed_batch:
        # Keep historical feedback separate from the new closed-loop pick.
        from .central_grip import force_settings
        grip = force_settings(options)
        if (pick["grip_force_n"] != 1.5 or reference_width != .0053
                or grip["grip_width_m"] not in (.0051, .0053)):
            raise ValueError("五组闭爪目标与悬停参考不匹配")
    else:
        # Measured clearance still requires a matching live grip mode.
        grip = dict(grip_width_m=reference_width, grip_force_n=pick["grip_force_n"])
        if "grip_min_width_m" in pick:
            grip["grip_min_width_m"] = pick["grip_min_width_m"]
    return dict(loaded_servo=True, loaded_hover_limit_m=hover_limit_m(options),
                **insertion_speeds(options),
                slot=slot,
                reference_hover_z_m=float(hover.tcp_pose[2]), clearance_mm=clearance_mm,
                reference_close_z_m=close_z, close_source=file_reference(close_file),
                entry_limit_m=min(ALIGN_Z_M, XY_ALIGN_Z_M - mouth) - tol,
                entry_z_m=float(entry), release_z_m=RELEASE_Z_M, held_width_m=held_width,
                width_tol_m=width_tol, position_tol_m=tol,
                flange_xy_m=dest["flange_pose_m_rad"][:2], grasp_profile=pick["grasp_reference"]["profile"],
                **grip, reference_grip_width_m=reference_width, reference_grip_force_n=pick["grip_force_n"],
                geometry=sources["geometry"], handeye=sources["handeye"])


def preflight_press(config, root: Path) -> None:
    """Test reachability on the reference branch without opening any devices."""
    from dataclasses import replace
    from tube_sorting.common.kinematics.model import PiperModel
    from tube_sorting.common.motion.service import Transport
    from .central_insert import _plan, _press_context, load_upright

    ctx, _, saved = load_upright(config, root)
    model = Transport(PiperModel(config), config)
    path = _plan(model, saved, ctx, RELEASE_Z_M)
    released = replace(saved, tcp_pose=path["tcp_path"][-1], joint_rad=path["joint_path"][-1])
    _press_context(model, ctx, released)


def check_destination(profile: dict, dest: dict) -> None:
    prior = dest["prior"]
    xy = finite_vector(dest["flange_pose_m_rad"][:2], 2, "aligned flange XY")
    if (dest["slot"] != profile["slot"] or dest["tilt_enabled"]
            or any(prior["sources"][key] != profile[key] for key in ("geometry", "handeye"))):
        raise ValueError("空爪对准的槽位、姿态或标定与预检不符，不抓取")
    # Fixed-batch XY predictions are only for nominal, offline reachability.
    if profile.get("clearance_basis") != "fixed_batch":
        error = np.linalg.norm(xy - profile["flange_xy_m"])
        if not error <= profile["position_tol_m"]:
            raise ValueError("本次空爪定位与净空记录不一致，不抓取")


def check_grasp(profile: dict, settings: dict) -> None:
    width = settings["grasp"]["grip_width_m"]
    if width != profile["grip_width_m"]:
        if profile.get("clearance_basis") == "fixed_batch":
            raise ValueError("实际闭爪目标与五组预检参数不一致")
        raise ValueError(f"抓取设置与净空记录不匹配，闭爪目标 {width * 1000:g} mm，"
                         f"净空记录 {profile['grip_width_m'] * 1000:g} mm，请指定匹配的实测净空目录")
    if (settings["grasp_reference"]["profile"] != profile["grasp_profile"]
            or settings["grip_force_n"] != profile["grip_force_n"]
            or settings.get("grip_min_width_m") != profile.get("grip_min_width_m")
            or ("grip_min_width_m" in settings and profile.get("lift_admittance"))
            or settings["grasp"]["align_width_m"] != OPEN_WIDTH_M
            or settings.get("observation_x_shift_mm") != GRASP_VIEW_X_SHIFT_MM):
        raise ValueError("抓取设置与净空记录不匹配")


def check_occupancy(root: Path, source: str, target: str) -> None:
    for box, slot, required in (("1", source, True), ("2", target, False)):
        table = json.loads((root / "occupancy" / f"box{box}" / "occupancy.json").read_text())
        if table["occupancy"].get(slot) is not required or slot in table["summary"]["review_slots"]:
            raise ValueError(f"盒{box} {slot} 占用状态不符或待复核，不抓取")


def check_width(row: dict, profile: dict) -> None:
    if not abs(row["width_m"] - profile["held_width_m"]) <= profile["width_tol_m"]:
        raise ValueError("持管开度偏离参考，停止运动")


def fixed_width_grip(profile: dict) -> bool:
    tool = profile.get("tool", {})
    return tool.get("policy") == "rgb3i" and "fixed_close_m" in tool


def check_fixed_hold(row: dict, profile: dict) -> None:
    """Infer contact from jaw travel, keeping sensor faults distinct from low effort."""
    check_width(row, profile)
    width = row["width_m"]
    if not profile["tool"]["fixed_close_m"] + WIDTH_BAND_M < width < profile["open_width_m"]:
        raise ValueError(f"持管开度 {width*1000:.3f} mm 接近空夹或张开，停止运动")
    force = row["force_n"]
    if force is None or not np.isfinite(force):
        raise ValueError("夹持力反馈缺失或无效，停止运动")
    if force > 0 or force < -3.:
        reason = "方向异常" if force > 0 else "超出量程"
        raise ValueError(f"夹持力反馈{reason}，原始值 {force:+.4f} N，停止运动")


def check_station(samples: list[dict], name: str, profile: dict, *, open_width_m: float | None = None) -> None:
    rows = samples[-CONTACT_SAMPLES:]
    median_contact = open_width_m is None and profile.get("median_contact")
    if len(rows) != CONTACT_SAMPLES:
        raise ValueError(f"{name} 反馈数量不足")
    for row in rows:
        force = row["force_n"]
        if (row["phase"] != name or not row["fresh"] or force is None or not np.isfinite(force)):
            raise ValueError(f"{name} 缺少新鲜夹持反馈")
        if open_width_m is not None:
            if not abs(row["width_m"] - open_width_m) <= profile["width_tol_m"]:
                raise ValueError(f"{name} 松爪后开度异常，停止")
            # At the release pose, record force without gating the start of the lift.
            if name != "after_release" and abs(force) >= CONTACT_MIN_N:
                raise ValueError(f"{name} 抬升后接触力异常，停止")
        elif fixed_width_grip(profile):
            check_fixed_hold(row, profile)
        else:
            check_width(row, profile)
            if median_contact:
                if not -3. <= force < 0.:
                    raise ValueError(f"{name} 夹持力丢失、方向异常或超出量程")
            elif abs(force) < CONTACT_MIN_N:
                raise ValueError(f"{name} 夹持力不足，停止")
    if median_contact and np.median([-r["force_n"] for r in rows]) < CONTACT_MIN_N:
        raise ValueError(f"{name} 夹持力中位数不足，停止")


def confirm_pick(evidence, profile: dict, *, visual_lift: bool = False) -> dict:
    if "rack_batch" in profile and not profile["rack_batch"].get("live_checked"):
        raise ValueError("跨槽净空未通过本轮定位检查，禁止转运")
    if fixed_width_grip(profile):
        motion = assess_pick(evidence.samples, evidence.target_m, motion_only=True)
        if not visual_lift or not motion["motion_feedback_valid"]:
            raise ValueError("缺少视觉提离或上升轨迹证据，不转运")
        for phase in ("after_close", "after_lift"):
            check_station([r for r in evidence.samples if r["phase"] == phase], phase, profile)
        for row in evidence.samples:
            if row["phase"] == "lift":
                check_fixed_hold(row, profile)
        result = dict(outcome="likely_held", basis="fixed_width_and_visual_lift",
                      command_width_m=evidence.target_m, lift_samples=motion["lift_samples"])
    else:
        # Preserve the historical weak-contact width threshold for the tighter grip.
        result = assess_pick(evidence.samples, evidence.target_m,
                             reference_width_m=profile.get("reference_grip_width_m"),
                             median_contact=profile.get("median_contact", False))
        if result["outcome"] != "likely_held":
            raise ValueError(f"闭爪或抬升夹持证据不足 {result['reason']}")
    check_station(evidence.samples, "before_transfer", profile)
    # A higher grip on the same tube leaves more tube below the fingers.
    # Never credit extra clearance for a lower grip.
    close = [r["flange_pose"][2] for r in evidence.samples if r["phase"] == "after_close"]
    if not np.isfinite(close).all():
        raise ValueError("缺少闭爪高度")
    extra = max(0., max(close) - profile["reference_close_z_m"])
    entry = profile["entry_z_m"] + extra
    if not entry < profile["entry_limit_m"]:
        raise ValueError("本次闭爪偏高，剩余净空不足，不转运")
    result.update(close_z_m=max(close), clearance_reduction_mm=1000 * extra, estimated_entry_z_m=entry)
    return result
