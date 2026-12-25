"""Explicit cross-slot estimates for the fixed five transfers on the same racks."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import rigid
from tube_sorting.common.kinematics.model import PiperModel
from tube_sorting.common.motion.service import Transport
from .central_auto import OPEN_WIDTH_M, RELEASE_Z_M, VERTICAL_Z_TOL_M, hover_profile, load_profile
from .central_heights import ALIGN_Z_M, GRIP_Z_MM, MIN_TRANSFER_Z_M, SERVO_Z_M
from .central_hover import _linear_plan, plan_descent, plan_hover, transfer_height_m
from .central_insert import _plan, _press_context
from .central_upright import check_clearance, load_hover, plan_upright
from .types import RobotSnapshot, finite_vector

BATCH_CLEARANCE_MM = 25.0
# Only the completed high hover supplies the reference pose and 5.3 mm grip feedback.
BATCH_HOVER = "output/runs/central_hover/20261215_184153_878026_H3_D9"

PAIRS = (("G4", "E4"), ("F5", "D5"), ("F6", "E6"), ("G7", "D7"), ("H7", "E8"))


def _bounds(profile, source_dz, target_dz, *, measured=None):
    # Positive target rise or lower source reduces the available gap. Never
    # credit a predicted increase. Check insertion depth against the other end.
    batch = profile["rack_batch"]
    if not np.isfinite([source_dz, target_dz]).all():
        raise ValueError("非有限的跨槽高度差")
    sources = [0., source_dz, batch.get("source_dz_m", 0.)]
    targets = [0., target_dz, batch.get("target_dz_m", 0.)]
    if measured is not None:
        if not np.isfinite(measured).all():
            raise ValueError("本轮源槽或目标槽高度无效")
        sources.append(measured[0])
        targets.append(measured[1])
    upper = batch["reference_entry_m"] - min(sources) + max(targets)
    lower = batch["reference_entry_m"] - max(sources) + min(targets)
    upper_limit = batch.get("entry_upper_limit_m", profile["entry_limit_m"])
    if not (RELEASE_Z_M + VERTICAL_Z_TOL_M + profile["position_tol_m"] < lower
            <= upper < upper_limit):
        raise ValueError("跨槽高度差导致净空或入槽深度不足，禁止抓取")
    profile.update(entry_z_m=float(upper), release_entry_lower_m=float(lower))
    if measured is not None:
        batch.update(live_source_dz_m=float(source_dz), live_target_dz_m=float(target_dz),
                     survey_source_dz_m=float(measured[0]), survey_target_dz_m=float(measured[1]))
    else:
        batch.update(source_dz_m=float(source_dz), target_dz_m=float(target_dz))


def _displacement(prior, local_delta):
    return rigid(prior["T_base_rack"])[:3, :3] @ np.asarray(local_delta)


def _fixed_clearance_profile(config, reference: Path) -> tuple[dict, Path]:
    from ..recording.central_pick import assess_pick

    root = config.path(BATCH_HOVER)
    dest, settings, hover = load_hover(root, config)
    pick_file = root / "pick/run_report.json"
    record = json.loads(pick_file.read_text())
    pick = record["settings"]
    if (not record["hardware_operated"] or record["cleanup"]
            or pick["grip_flange_z_m"] != GRIP_Z_MM / 1000 or pick["target_flange_z_m"] != SERVO_Z_M
            or pick["grasp"]["align_width_m"] != OPEN_WIDTH_M):
        raise ValueError("五组悬停参考与当前抓取工位不匹配")
    feedback = root / "pick/pick_evidence/feedback.jsonl"
    samples = [json.loads(row) for row in feedback.read_text().splitlines()]
    if assess_pick(samples, pick["grasp"]["grip_width_m"])["outcome"] != "likely_held":
        raise ValueError("五组悬停参考缺少稳定夹持证据")
    model = Transport(PiperModel(config), config)
    check_clearance(BATCH_CLEARANCE_MM, plan_upright(model, hover, dest))
    tol = config["arm"]["motion_position_tolerance_m"]
    grid_z = finite_vector(dest["prior"]["base_xyz_m"], 3, "target grid")[2]
    floor = max(GRIP_Z_MM / 1000, grid_z + dest["tcp_offset_flange_m"][2] + tol)
    profile = hover_profile(config, pick_file, dest, hover, "D9", reference,
                            clearance_mm=BATCH_CLEARANCE_MM, held_width=hover.gripper_m,
                            width_tol=settings["gripper_tolerance_m"], min_target=floor + tol, fixed_batch=True)
    profile.update(clearance_basis="fixed_batch", hover_source=file_reference(pick_file),
                   grip_feedback_source=file_reference(feedback))
    return profile, pick_file


def rack_profile(config, root: Path | None, source: str, target: str, reference: Path) -> dict:
    """Use a common 25 mm basis. Explicit legacy references must agree with it."""
    if (source, target) not in PAIRS:
        raise ValueError("仅支持本批次指定的五组源槽和目标槽")
    if root is None:
        profile, pick_file = _fixed_clearance_profile(config, reference)
    else:
        root = root.resolve()
        profile = load_profile(config, root, "D9", reference)
        if profile["clearance_mm"] != BATCH_CLEARANCE_MM:
            raise ValueError("五组模式仅接受 25 mm 净空基准")
        record = json.loads((root / "run_report.json").read_text())
        pick_file = checked_reference(record["source"], root)
    root = pick_file.parent.parent
    if profile["insert_descent_speed_percent"] != 10 or profile["post_release_speed_percent"] != 10:
        raise ValueError("五组模式要求插管及松爪后速度均为 10%")
    pick = json.loads(pick_file.read_text())
    src_file = pick_file.parent / "source/source_prior.json"
    dst_file = pick_file.parent.parent / "destination/target_prior.json"
    src, dst = (json.loads(path.read_text()) for path in (src_file, dst_file))
    if (pick["slot"] != "H3" or src["slot"] != "H3" or src["box_id"] != 1
            or dst["slot"] != "D9" or dst["box_id"] != 2
            or any(src[k] != profile[k] for k in ("geometry", "handeye"))
            or src["camera_signature"] != dst["camera_signature"]):
        raise ValueError("需要同一标定下的 H3 至 D9 实测基准")
    racks = json.loads(checked_reference(profile["geometry"], root).read_text())["racks"]
    first, second = racks["1"]["slots_m"], racks["2"]["slots_m"]
    src_delta = np.subtract(first[source], first["H3"])
    dst_delta = np.subtract(second[target], second["D9"])
    ds, dt = _displacement(src, src_delta), _displacement(dst, dst_delta)
    profile["rack_batch"] = dict(
        source=source, reference_source="H3", reference_target="D9",
        reference_entry_m=profile["entry_z_m"], reference_xy_m=profile["flange_xy_m"],
        source_prior=file_reference(src_file), target_prior=file_reference(dst_file),
        offset=pick["settings"]["tcp_offset_flange_m"],
        reference_source_z_m=src["tube_top_base_xyz_m"][2],
        reference_target_z_m=dst["base_xyz_m"][2],
        source_delta_m=src_delta.tolist(), target_delta_m=dst_delta.tolist(),
        source_top_m=(np.array(src["tube_top_base_xyz_m"]) + ds).tolist(),
        target_grid_m=(np.array(dst["base_xyz_m"]) + dt).tolist(),
        camera_signature=dst["camera_signature"], target_rack_m=second[target],
        source_rack_xy_m=first[source][:2])
    profile.update(slot=target, flange_xy_m=(np.array(profile["flange_xy_m"]) + dt[:2]).tolist())
    _bounds(profile, ds[2], dt[2])
    return profile


def check_previous_pair(directory: Path, source: str, target: str):
    """After the first transfer verify the previous pair in the new survey."""
    index = PAIRS.index((source, target))
    if not index:
        return
    previous = PAIRS[index - 1]
    for box, slot, occupied in ((1, previous[0], False), (2, previous[1], True)):
        record = json.loads((directory / "occupancy" / f"box{box}" / "occupancy.json").read_text())
        if record["occupancy"].get(slot) is not occupied or slot in record["summary"]["review_slots"]:
            raise ValueError(f"上一组盒 {box} {slot} 占用变化未确认，停止批次")


def check_live_rack(profile, src, dest, *, report_drift_only: bool = False) -> None:
    """Use both fresh surveys before the approach to the source tube."""
    batch = profile["rack_batch"]
    dst = dest["prior"]
    tol = profile["position_tol_m"]
    if (src["slot"] != batch["source"] or src["box_id"] != 1
            or dst["slot"] != profile["slot"] or dst["box_id"] != 2
            or dest["slot"] != profile["slot"] or dest["tilt_enabled"]
            or any(x["camera_signature"] != batch["camera_signature"] for x in (src, dst))
            or any(src[k] != profile[k] or dst["sources"][k] != profile[k] for k in ("geometry", "handeye"))
            or not np.allclose(src["tube_top_rack_xyz_m"][:2], batch["source_rack_xy_m"])
            or not np.allclose(dst["rack_xyz_m"], batch["target_rack_m"])):
        raise ValueError("本轮槽位或标定与批次预检不符")
    ds = _displacement(src, batch["source_delta_m"])
    dt = _displacement(dst, batch["target_delta_m"])
    top = finite_vector(src["tube_top_base_xyz_m"], 3, "source tube top")
    grid = finite_vector(dst["base_xyz_m"], 3, "target grid")
    xy = finite_vector(dest["flange_pose_m_rad"][:2], 2, "aligned flange XY")
    if profile.get("clearance_basis") != "fixed_batch":
        expected = np.asarray(batch["reference_xy_m"]) + dt[:2]
        for point, ref in ((top[:2], batch["source_top_m"][:2]),
                           (grid[:2], batch["target_grid_m"][:2]), (xy, expected)):
            if not np.linalg.norm(point - ref) <= tol:
                raise ValueError("本轮架体定位超出净空参考位置容差，不抓取")
    source_z = batch["source_top_m"][2]
    if not report_drift_only and not source_z - tol <= top[2] <= source_z + tol:
        raise ValueError(f"源槽管口 Z 高度偏差 {(top[2] - source_z) * 1000:+.3f} mm 超出净空容差，不抓取")
    grid_z = batch["target_grid_m"][2]
    grid_tol = profile.get("target_grid_z_tol_m", tol)
    grid_dz = float(grid[2] - grid_z)
    if not report_drift_only and grid_tol is not None and not grid_z - grid_tol <= grid[2] <= grid_z + grid_tol:
        raise ValueError(f"目标槽格板 Z 高度偏差 {grid_dz * 1000:+.3f} mm 超出净空容差，不抓取")
    # Always use both measured heights for clearance and insertion depth.
    measured = (top[2] - batch["reference_source_z_m"], grid[2] - batch["reference_target_z_m"])
    _bounds(profile, ds[2], dt[2], measured=measured)
    batch["source_top_z_error_m"] = float(top[2] - source_z)
    batch["target_grid_z_error_m"] = grid_dz
    batch["live_checked"] = True


def check_press_branch(arm, hover, dest):
    """Continue from this target's planned high pose through the actual press planner."""
    offset = np.array(dest["tcp_offset_flange_m"])
    _, drop = plan_descent(arm, np.array(hover["tcp_path"][-1]), hover["joint_path"][-1], dest)
    axis = np.array(drop["tcp_path"][-1])
    start = RobotSnapshot(drop["joint_path"][-1], axis, 0., 0.)
    opts = arm.config["arm"]
    tol = opts["motion_position_tolerance_m"]
    grid_z = finite_vector(dest["prior"]["base_xyz_m"], 3, "target grid")[2]
    ctx = dict(axis=axis, offset=offset, xy=axis[:2], pos_tol=tol, min_target=RELEASE_Z_M,
               angle_tol=opts["motion_orientation_tolerance_rad"],
               floor=max(GRIP_Z_MM/1000, grid_z + offset[2] + tol))
    down = _plan(arm, start, ctx, RELEASE_Z_M)
    bottom = replace(start, tcp_pose=down["tcp_path"][-1], joint_rad=down["joint_path"][-1])
    _press_context(arm, ctx, bottom)


def preflight_rack(config, profile):
    """Nominal same-rack reachability only. Fresh localization is mandatory at execution."""
    arm = Transport(PiperModel(config), config)
    batch = profile["rack_batch"]
    root = config.root
    pick = json.loads(checked_reference(profile["close_source"], root).read_text())["verified_feedback"]
    prior = json.loads(checked_reference(batch["source_prior"], root).read_text())
    start = np.asarray(pick["tcp_pose"], float)
    start[3:] = [np.pi, 0., -np.pi/2]
    start[:2] += _displacement(prior, batch["source_delta_m"])[:2]
    start[2] = SERVO_Z_M
    q = arm.ik.solve(start, [pick["joint_rad"]])
    low = start.copy()
    low[2] = GRIP_Z_MM / 1000
    q = _linear_plan(arm, start, q, low, keep_vertical=True)["joint_path"][-1]
    high = low.copy()
    high[2] = transfer_height_m(config)
    q = _linear_plan(arm, low, q, high, keep_vertical=True)["joint_path"][-1]
    pose = [*profile["flange_xy_m"], ALIGN_Z_M, np.pi, 0., -np.pi / 2]
    dest = dict(slot=profile["slot"], flange_pose_m_rad=pose, hover_z_m=MIN_TRANSFER_Z_M,
                tcp_offset_flange_m=batch["offset"], prior=dict(base_xyz_m=batch["target_grid_m"]))
    hover = plan_hover(arm, high, q, dest)
    check_press_branch(arm, hover, dest)
