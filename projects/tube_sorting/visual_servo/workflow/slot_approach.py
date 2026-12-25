"""Observe two racks and approach one empty box-2 slot with explicit tool frames."""

from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.records import (
    BASE_FRAME, CAMERA_FRAME, END_FRAME, camera_signature, checked_reference,
    file_reference,
)
from tube_sorting.common.calibration.camera.rack_pose import (
    detect_rack_pose, load_observation, rack_model, save_pose_estimate,
)
from tube_sorting.common.calibration.camera.transforms import from_pose, rigid, transform_points
from tube_sorting.common.vision.observation.empty_slots import locate_empty_slots
from tube_sorting.common.vision.observation.target_boundary import detect_target_boundary
from tube_sorting.common.vision.observation.projection_export import export_projections
from tube_sorting.common.vision.observation.red_occupancy import RedOccupancyOptions, detect_saved_image
from tube_sorting.common.vision.observation.saved_pose import load_saved_observation_pose
from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.kinematics.model import PiperModel
from tube_sorting.common.motion.service import Transport
from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.types import RobotSnapshot, finite_vector, slot_indices
from tube_sorting.common.workflow.errors import ExecutionCancelled


from tube_sorting.common.workflow.slot_approach_common import (
    load_settings, camera_contract, target_from_slot, project_center_marker, project_observation,
    perception, plan_approach, replay_start,
)

from tube_sorting.common.terminal_logging import get_logger, log_phase

logger = get_logger(__name__)


def _replay_close_projection(observation, prior, settings, output):
    """Pair the archived arrival with its original survey, not a previous fit."""
    from tube_sorting.common.vision.observation.target_projection import project_target

    source = observation.parent
    saved = json.loads((source / "run_report.json").read_text())
    if (saved["operation"] != "central_placement_inspection" or saved["mode"] != "execute"
            or saved["slot"] != prior["slot"]
            or saved["settings"]["target_flange_z_m"] != settings["target_flange_z_m"]
            or saved["settings"]["center_marker_roi"] != settings["center_marker_roi"]):
        raise ValueError("Replay requires the same placement slot, ROI and inspection height")
    original = json.loads((source / "target_prior.json").read_text())
    for key in ("observation", "geometry", "handeye"):
        if original["sources"][key]["sha256"] != prior["sources"][key]["sha256"]:
            raise ValueError(f"Different {key} in close-view replay")
    frame = checked_reference(saved["target_projection"]["frame"], source)
    if frame.resolve() != (source / "target_view/current/frame.json").resolve():
        raise ValueError("Close-view frame is from a different run")
    return project_target(prior, frame, output / "target_view/projection")


def run(config, settings, slot, output, *, replay_observation=None, devices_factory=None,
        observe_only=False, coarse_only=False, replay_close_view=False):
    """Approach then mark one target; every exit releases IO without disabling."""
    if coarse_only and (observe_only or replay_observation is not None):
        raise ValueError("Coarse projection requires a live target approach, not observation-only or replay")
    from tube_sorting.common.workflow.central_heights import ALIGN_Z_M
    central = settings.get("central_placement", False)
    if replay_close_view and (not central or replay_observation is None):
        raise ValueError("Close-view replay requires a central placement observation")
    action = settings.get("central_action", "inspection")
    if action != "inspection" and (not central or action not in ("teach", "align") or replay_observation is not None):
        raise ValueError("Central teaching/alignment requires an explicit empty-jaw execution")
    align_z = .270 if replay_observation and settings.get("base_rise_mm") == 0 else ALIGN_Z_M
    if central and (observe_only or coarse_only or "center_marker_roi" not in settings
                    or bool(settings.get("servo", {}).get("enabled")) != (action == "align")
                    or settings.get("placement_demo", {}).get("enabled")
                    or settings["target_flange_z_m"] != align_z or settings["gripper_width_m"] != .040
                    or settings.get("observation_position") != "3"):
        raise ValueError("Invalid fixed-height central empty-jaw mode")
    if "center_marker_roi" in settings and not observe_only and not central:
        raise ValueError("Central marker layout is for observation projection only")
    if slot is None and not observe_only:
        raise ValueError("A target slot is required for approach")
    if slot is not None:
        slot = slot.upper()
        slot_indices(slot)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "slot_approach_run", "schema_version": 1, "box_id": 2,
              "slot": slot, "operation": ("observation_projection" if observe_only else
                            "coarse_slot_projection" if coarse_only else "slot_approach"),
              "mode": "execute" if replay_observation is None else "replay",
              "status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "settings": settings, "hardware_operated": False, "phase": "preflight",
              "cleanup": [], "output": str(output)}
    devices = None
    if central:
        report.update(operation=f"central_placement_{action}", placement_executed=False, servo_executed=False)
    servo_reference = None
    notify = lambda **values: None
    try:
        calibration_path = config.path(settings["handeye_path"])
        calibration = json.loads(calibration_path.read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("The selected hand-eye calibration is not accepted")
        if settings.get("rack_pose") is not None:
            geometry_path = config.path(config["observation"]["rack_geometry_path"])
            rack_model(json.loads(geometry_path.read_text()), settings["rack_pose"]["required_ids"])
        report["handeye"] = file_reference(calibration_path)
        report["config_fingerprint"] = config.fingerprint
        atomic_json(output / "run_report.json", report)
        if replay_observation is None and not observe_only and not coarse_only and settings.get("servo", {}).get("enabled", False):
            from tube_sorting.common.kinematics.eaik_servo import preflight as eaik_preflight
            report["xy_servo"] = eaik_preflight()
            from .placement_servo import load_reference
            if central:
                from .central_placement import load_central_reference
                from .placement_servo import validate_options
                validate_options(settings["servo"])
                servo_reference = load_central_reference(config, settings)
            else:
                servo_reference = load_reference(config, settings)
            if servo_reference["camera_signature"] != calibration["camera_signature"]:
                raise ValueError("Servo teaching and hand-eye camera signatures differ")
            report["servo_reference"] = servo_reference
            if servo_reference["width_transfer_unverified"]:
                logger.debug(f"[reference] 沿用 {servo_reference['taught_gripper_width_m'] * 1000:g} mm 开度示教的像素参考，"
                      f"本次开度 {settings['gripper_width_m'] * 1000:g} mm；对称开合下中心不变尚待实物核对")
        if replay_observation is None:
            if devices_factory is None:
                from tube_sorting.common.hardware.slot_approach import SlotApproachDevices
                devices_factory = SlotApproachDevices
            devices = devices_factory(config, settings)
            report["hardware_operated"] = True
            devices.open(calibration)
            notify = getattr(devices, "on_status", None) or notify
            notify(slot=slot, phase="move to observation", speed_percent=settings["speed_percent"])
        guard = devices.monitor() if devices is not None else nullcontext()
        with guard:
            if devices is not None:
                if settings.get("auto_source"):
                    report["phase"] = "check_gripper_feedback"
                    initial = devices.snapshot()
                    if not -.02 <= time.time() - initial.source_stamps["gripper"] <= .25:
                        raise ValueError("启动夹爪反馈过期，禁止自动运动")
                    report["initial_width_m"] = initial.gripper_m
                report["phase"] = "move_to_observation"
                logger.debug(f"[1/{2 if observe_only else 7}] 移动到保存观察位，停稳后配对采图与法兰反馈")
                devices.move_to_observation()
                observation = output / "observation"
                report["phase"] = "capture_observation"
                devices.capture(observation)
            else:
                observation = Path(replay_observation)
                logger.debug("[1/7] 离线复用观察图及关联位姿；不连接设备")
            if observe_only:
                report["phase"] = "projection"
                if "center_marker_roi" in settings:
                    logger.debug("[2/2] 中央码 PnP 初定位，使用管口和分格板交点精定位")
                    projected = project_center_marker(config, settings, observation, output)
                    report["refinement"] = refinement = projected["refinement"]
                    if refinement["status"] != "refined":
                        logger.warning(f"视觉精定位未通过 ({refinement['reason']})，仅输出单码估计，请复核投影")
                    else:
                        logger.info(f"管口 {refinement['rim_matches']}，分格板交点 {refinement['grid_matches']}，"
                                    f"匹配点 RMS {refinement['before_rms_px']:.2f} → "
                                    f"{refinement['after_rms_px']:.2f} px")
                else:
                    logger.debug("[2/2] 独立求解双码占用姿态与左码槽位姿态；绘制对应平面投影点")
                    projected = project_observation(config, settings, observation, output, label_slots=False)
                report["projection"] = projected["projection"]
                report["rack_pose"] = projected["rack_pose"]
                report["slot_projection_pose"] = projected.get("slot_projection_pose")
                report["projection_overlays"] = [
                    file_reference(output / "projection" / name)
                    for name in projected["projection"]["files"] if name.endswith("_overlay.png")]
                report["status"] = "completed" if devices is not None else "replay_completed"
                report["phase"] = "finished"
                return report
            report["phase"] = "perception"
            logger.debug("[2–4/7] 试管架定位、占用识别及目标基座坐标")
            processed = perception(config, settings, observation, output, slot)
            if settings.get("auto_source"):
                from tube_sorting.common.workflow.central_auto import check_occupancy
                check_occupancy(output, settings["auto_source"], slot)
            if central:
                report["refinement"] = processed["refinement"]
            report.update(occupancy=processed["occupancy"], target=processed["target"])
            if processed.get("rack_pose") is not None:
                report["rack_pose"] = processed["rack_pose"]
            report["slot_projection_pose"] = processed.get("slot_projection_pose")
            report["phase"] = "plan_approach"
            current = devices.snapshot() if devices is not None else replay_start(config, processed["pose_record"])
            notify(phase="plan coarse approach", speed_percent=settings.get("coarse_speed_percent", settings["speed_percent"]))
            if central:
                from .observation2_cycle import plan_destination_approach
                plan = plan_destination_approach(config, current, processed["target"])
                plan["kind"] = "direct_movej_observation_3_to_empty_slot_inspection"
            else:
                plan = plan_approach(config, settings, current, processed["target"])
            atomic_json(output / "approach_plan.json", plan)
            report["plan"] = {k: plan[k] for k in ("sample_count", "minimum_joint_limit_margin_rad",
                                                  "collision_certified")}
            report["phase"] = "approach"
            logger.debug(f"[5/7] TCP XY 对准目标，法兰 Z={settings['target_flange_z_m']:.3f} m，"
                  f"粗接近开度 {settings.get('observation_gripper_width_m', settings['gripper_width_m']):.3f} m；"
                  f"到位后检测开度 {settings['gripper_width_m']:.3f} m")
            if devices is not None:
                log_phase(logger, 2)
                notify(phase="coarse approach", speed_percent=settings.get("coarse_speed_percent", settings["speed_percent"]))
                devices.approach(plan)
                report["phase"] = "verify_arrival"
                report["arrival"] = devices.verify_arrival(processed["target"])
            if devices is not None or replay_close_view:
                report["phase"] = "mark_target"
                logger.debug("[6/7] 用到位图像和配对反馈投影目标槽")
                prior = json.loads((output / "target_prior.json").read_text())
                if replay_close_view:
                    report["target_projection"] = _replay_close_projection(observation, prior, settings, output)
                else:
                    report["target_projection"] = devices.mark_target(prior, output / "target_view")
                overlay = output / "target_view" / "projection" / "target_overlay.png"
                report["target_overlay"] = file_reference(overlay)
                logger.debug(f"目标槽标记图：{overlay}")
                projected = report["target_projection"]
                if projected["status"] != "in_frame":
                    raise ValueError(f"Target slot is not visible in the predicted view: {projected['status']}")
                if coarse_only:
                    # mark_target uses the original rack Z=0 prior and actual
                    # arrival feedback; no boundary offset or taught pixels.
                    report["projection_only"] = {
                        "plane": "grid_upper_surface", "rack_z_m": 0.,
                        "pose_source": "survey_dual_marker_PnP_transferred_with_current_flange_feedback",
                        "pnp_recomputed_at_arrival": False,
                        "servo_executed": False, "placement_demo_executed": False,
                    }
                    report["status"], report["phase"] = "completed", "finished"
                    notify(phase="coarse slot Z=0 projection saved", detection="geometric prediction only")
                    logger.debug(f"[coarse-only] {slot} 槽面Z=0中心预测像素：{projected['pixel_uv']}；"
                          "仅粗接近与投影，跳过检测、伺服及人工装配流程")
                    return report
                if servo_reference is None or central:
                    detector_input = output
                    if central:
                        from tube_sorting.common.vision.observation.close_rack import refine_target_view
                        report["phase"] = "refine_close_rack"
                        report["coarse_target_projection"] = report["target_projection"]
                        report["target_projection"], report["close_refinement"] = refine_target_view(output / "target_view")
                        detector_input = output / "target_view/refined"
                        report["target_overlay"] = file_reference(detector_input / "projection/target_overlay.png")
                        logger.info("盒 2 %s 近景精定位 %s → %s", slot, projected["pixel_uv"],
                                    report["target_projection"]["pixel_uv"])
                    report["phase"] = "detect_target_boundary"
                    logger.debug("[7/7] 在到位原图检测左右全局侧边与下边界，求交取中点")
                    boundary_output = output / "target_view" / "boundary"
                    report["target_boundary"] = detect_target_boundary(
                        detector_input, boundary_output,
                        row_offset=settings.get("boundary", {}).get("lower_anchor_row_offset", 0.))
                    report["target_boundary"]["result"] = file_reference(boundary_output / "boundary.json")
                    report["target_overlay"] = file_reference(boundary_output / "overlay.png")
                    detected = report["target_boundary"]
                    logger.debug(f"目标槽 {slot} 下边界检测：{detected['status']}；"
                          f"中点 {detected['midpoint_uv']}；原因 {detected['rejection_reasons']}")
                    if detected["status"] != "candidate":
                        raise ValueError("Target lower boundary rejected: " + ", ".join(detected["rejection_reasons"]))
                if action == "teach":
                    from .central_placement import teach_placement
                    report["phase"] = "central_placement_teaching"
                    profile = teach_placement(config, settings, devices, processed["target"], output)
                    if profile is None:
                        report["status"] = "cancelled"
                        return report
                    report["teaching_reference"] = file_reference(profile)
                if servo_reference is not None:
                    from .placement_servo import run_servo
                    report["phase"] = "placement_servo"
                    log_phase(logger, 3)
                    logger.debug("[8] 停稳采图、下边界检测、PD XY 对准示教参考")
                    if central:
                        report["servo_executed"] = True
                    report["servo"] = run_servo(config, settings, devices, processed["target"],
                                                output, servo_reference)
                    last_index = report["servo"]["steps"][-1]["index"]
                    report["target_overlay"] = file_reference(
                        output / "servo" / f"step_{last_index:03d}" / "servo_overlay.png")
                    report["servo_report"] = file_reference(output / "servo/servo_report.json")
                    from .placement_demo import save_aligned_pose
                    report["phase"] = "save_aligned_pose"
                    log_phase(logger, 4)
                    aligned_pose = save_aligned_pose(
                        config, settings, devices, processed["target"], report["servo"], output)
                    report["aligned_pose"] = file_reference(output / "aligned_pose.json")
                    if central:
                        report["alignment"] = aligned_pose["alignment_confirmation"]
                    atomic_json(output / "run_report.json", report)
                    if settings.get("placement_demo", {}).get("enabled", False):
                        from .placement_demo import execute_demo
                        report["phase"] = "placement_demo"
                        logger.debug("[9] 已保存对准姿态；回观察位开爪，等待人工装配并按Enter，"
                              f"再闭爪、到保存XY/RPY及法兰Z={settings['placement_demo']['return_flange_z_m']:.3f} m并保持")
                        report["placement_demo"] = execute_demo(
                            config, settings, devices, processed["target"], report["servo"], output,
                            aligned_pose=aligned_pose)

                report["status"] = "replay_completed" if replay_close_view else "completed"
            else:
                report["target_projection"] = {
                    "status": "skipped", "reason": "Offline approach has no paired arrival image/feedback",
                }
                logger.debug("[6/7] 离线接近回放无到达位配对图像，跳过当前视角标记")
                if settings.get("servo", {}).get("enabled", False):
                    report["servo"] = {"status": "skipped", "reason": "No live arrival images/feedback in observation replay"}
                report["status"] = "replay_completed"
            report["phase"] = "finished"
    except (Exception, KeyboardInterrupt) as error:
        logger.error("%s: %s", type(error).__name__, error)
        report["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, ExecutionCancelled)) else "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        if devices is not None:
            # Record a hold request only when fresh, enabled feedback is usable.
            if report["status"] != "completed":
                try:
                    report["failure_hold"] = devices.hold()
                except (Exception, KeyboardInterrupt) as error:
                    logger.error("%s: %s", type(error).__name__, error)
                    report["failure_hold"] = {"requested": False, "error": str(error)}
            try:
                report["cleanup"] = devices.close()
            except (Exception, KeyboardInterrupt) as error:
                logger.error("%s: %s", type(error).__name__, error)
                report["cleanup"] = [{"resource": "devices", "error": str(error)}]
            if report["cleanup"] and report["status"] == "completed":
                report["status"] = "cleanup_failed"
        report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "run_report.json", report)
    return report
