"""Prepare box 2, reobserve box 1 at observation 2, track/align, and optionally transfer."""

from contextlib import ExitStack, nullcontext
from functools import partial
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.vision.grasp.approach import plan_approach as plan_grasp_approach
from tube_sorting.common.vision.grasp.observation2_reseed import MouthReseedRecovery, ReseedOnlyControl, projected_hint
from tube_sorting.common.vision.grasp.inner_rim import InnerRimCenter as RimCenter
from tube_sorting.common.vision.grasp.rim_stream import RimStream, prediction_center
from tube_sorting.common.vision.observation.source_reprojection import project_source
from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.recording.placement import record_placement, recording_options, placement_phase
from tube_sorting.common.motion.service import Transport
from tube_sorting.common.workflow import slot_approach_common as destination
from tube_sorting.common.workflow.errors import ExecutionCancelled, TaskError, failure_dict
from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.cycle_settings import load_settings
from tube_sorting.common.workflow.barcode_scan import ScanInbox, scan_and_register, scan_options
from .grasp_observation_test import load_pair, localize_tube_top, validate_observation_pose, verify_observation
from .grasp_only import GraspEvidence, align, plan_pick
from tube_sorting.common.workflow.types import finite_vector, slot_indices

from tube_sorting.common.terminal_logging import get_logger, log_phase

logger = get_logger(__name__)


def move_to_observation(config: Config, settings: dict, devices: Any, saved: dict, output: Path) -> dict:
    """MoveJ directly to the saved observation joints, then verify fresh actual feedback."""
    current = devices.snapshot()
    atomic_json(output / "observation_start.json", {
        "kind": "observation_return_start", "actual_feedback": current,
        "return_method": "direct_movej_saved_observation_joints",
        "saved_observation_joint_rad": saved["joint_rad"], "motion_started": False})
    q = np.asarray(current.joint_rad, float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise TaskError("hardware", "observation_start_feedback_invalid", "Invalid current six-joint feedback")
    devices.arm.move_joint(saved["joint_rad"], settings["speed_percent"])
    paired = devices.capture_projection_pair(output / "observation")
    record, _, _, _, _ = load_pair(config, paired)
    verify_observation(config, saved, record)
    return {"frame": paired, "record": record}


def plan_destination_approach(config: Config, current, target) -> dict:
    """One empty-jaw MoveJ from observation 1 directly to the coarse endpoint."""
    from tube_sorting.common.kinematics.model import PiperModel
    planner = Transport(PiperModel(config), config)
    goal = finite_vector(target["target_flange_pose_m_rad"], 6, "destination coarse endpoint")
    poses, joints = planner.ik.path(current.tcp_pose, goal, current.joint_rad)
    limits = np.asarray(config["arm"]["joint_limits_rad"])
    q = np.asarray(joints[-1])
    return json_value({
        "kind": "direct_movej_observation_1_to_destination_coarse",
        "command_reference": "piper_flange", "collision_certified": False,
        "segments": [{"start_tcp": current.tcp_pose, "tcp_path": poses,
                      "joint_path": joints, "motion": "movej"}],
        "sample_count": len(joints),
        "minimum_joint_limit_margin_rad": float(np.minimum(q-limits[:, 0], limits[:, 1]-q).min())})


def prepare_destination(config: Config, settings: dict, devices: Any, slot: str, output: Path, *,
                        random_source: str | None = None) -> dict:
    """Save box-2 visual alignment without invoking the manual loading demonstration."""
    from tube_sorting.common.hardware.slot_approach import SlotApproachDevices
    from .placement_demo import save_aligned_pose
    from .placement_servo import load_reference, run_servo

    ps = destination.load_settings(config.path(settings["cycle"]["placement_settings_path"]))
    ps["placement_demo"] = {"enabled": False}
    ps["speed_percent"] = ps["coarse_speed_percent"] = settings["speed_percent"]
    ps["servo"]["speed_percent"] = settings.get("placement_servo_speed_percent", ps["servo"]["speed_percent"])
    # Validate the visual reference before the first destination motion.
    reference = load_reference(config, ps)
    devices.settings = ps
    try:
        placement_phase(devices, "placement_observation")
        log_phase(logger, 1)
        devices.move_to_observation()
        observation = output / "observation_1"
        devices.capture(observation)
        processed = destination.perception(config, ps, observation, output, slot)
        if random_source is not None:
            from .insertion_cycle import verify_pair
            verify_pair(output / "occupancy", random_source, slot)
        if devices.on_status:
            devices.on_status(inventory_directory=str(output / "occupancy"),
                              phase="placement_target_localized")
        target = processed["target"]
        plan = plan_destination_approach(config, devices.snapshot(), target)
        atomic_json(output / "approach_plan.json", plan)
        placement_phase(devices, "placement_coarse_approach")
        log_phase(logger, 2)
        SlotApproachDevices.approach(devices, plan)
        devices.verify_arrival(target)
        prior = json.loads((output / "target_prior.json").read_text())
        projection = devices.mark_target(prior, output / "target_view")
        if projection["status"] != "in_frame":
            raise ValueError("Box-2 target is outside the close view")
        log_phase(logger, 3)
        placement_phase(devices, "placement_visual_servo")
        servo = run_servo(config, ps, devices, target, output, reference)
        log_phase(logger, 4)
        record = save_aligned_pose(config, ps, devices, target, servo, output)
        recorder = getattr(devices, "placement_recorder", None)
        if getattr(recorder, "group_metadata", None) is not None:
            recorder.event("placement_servo_completed", {
                "slot": slot, "desired_uv": servo["reference"]["desired_uv"],
                "observed_uv": servo.get("final_midpoint_uv"),
                "final_error_uv": record["final_error_uv"], "measured_pose": record["flange_pose_m_rad"],
                "alignment_record": file_reference(output / "aligned_pose.json"),
            })
        atomic_json(output / "prepared_destination.json", {
            "slot": slot, "aligned_pose": file_reference(output / "aligned_pose.json"),
            "manual_loading_executed": False, "grasp_executed": False})
        return record
    finally:
        devices.settings = settings


def return_loaded_to_observation_1(config: Config, settings: dict, devices: Any, output: Path) -> dict:
    """MoveJ to global observation while preserving the actual gripping width."""
    current = devices.snapshot()
    joints = finite_vector(config["survey_seed"]["joint_rad"], 6, "observation 1 joints")
    expected = finite_vector(config["survey_seed"]["tcp_pose"], 6, "observation 1 flange")
    record = {"kind": "loaded_observation_1_return", "method": "direct_movej",
              "start_feedback": current, "joint_target_rad": joints,
              "gripper_width_command_sent": False, "expected_flange_pose": expected}
    atomic_json(output / "loaded_observation_1_return.json", record)
    devices.check()
    # move_to_observation() also commands an empty-jaw opening. A carried
    # tube must retain its grip throughout this return, so use MoveJ only.
    devices.arm.move_joint(joints, settings["speed_percent"])
    actual = devices.verify_pose(expected, current.gripper_m)
    record.update(status="arrived", actual_feedback=actual)
    atomic_json(output / "loaded_observation_1_return.json", record)
    return record


def plan_loaded_transfer(transport, current, goal, above_z):
    """Direct MoveJ from observation to above the slot, then vertical MoveL."""
    goal = finite_vector(goal, 6, "placement endpoint")
    if not np.isfinite(above_z) or above_z < goal[2]:
        raise ValueError("Placement-above flange height must not be below the placement endpoint")
    above = goal.copy()
    above[2] = above_z
    # Precheck both endpoints before sending the first loaded movement.
    high_poses, high_joints = transport.ik.path(current.tcp_pose, above, current.joint_rad)
    low_poses, low_joints = transport.ik.path(above, goal, high_joints[-1])
    return {"kind": "direct_movej_above_slot_then_movel_placement",
            "command_reference": "piper_flange", "collision_certified": False,
            "placement_above_flange_z_m": above_z,
            "segments": [
                {"start_tcp": current.tcp_pose, "tcp_path": high_poses,
                 "joint_path": high_joints, "motion": "movej"},
                {"start_tcp": above, "tcp_path": low_poses, "joint_path": low_joints,
                 "motion": "movel", "keep_vertical": True}]}


def finish_transfer(config: Config, settings: dict, devices: Any, saved: dict, output: Path, *,
                    seated=None, insertion_operator=None) -> dict:
    """Place at the prepared XY/RPY and return to global observation for fresh occupancy."""
    from tube_sorting.common.vision.observation.red_occupancy import detect_saved_image

    transport = Transport(devices.arm, config)
    from tube_sorting.common.kinematics.kinematics import vertical_pose
    if seated is None:
        goal = vertical_pose(saved["flange_pose_m_rad"])
        if settings["cycle"]["placement_flange_z_m"] is not None:
            goal[2] = settings["cycle"]["placement_flange_z_m"]
        plan = plan_loaded_transfer(transport, devices.snapshot(), goal,
                                    settings["cycle"]["placement_above_flange_z_m"])
        plan["descent_speed_percent"] = settings["cycle"]["placement_descent_speed_percent"]
        atomic_json(output / "transfer_plan.json", plan)
        for index, segment in enumerate(plan["segments"]):
            devices.check()
            final_segment = index == len(plan["segments"]) - 1
            placement_phase(devices, "placement_descent" if final_segment else "placement_transit",
                            float(devices.snapshot().tcp_pose[2]))
            speed = plan["descent_speed_percent"] if final_segment else settings["speed_percent"]
            logger.debug(f"[transfer] {'placement_descent' if segment.get('keep_vertical') else 'transit'}; "
                  f"{'MoveL' if segment.get('motion') == 'movel' else 'MoveJ'} speed={speed}%; "
                  f"keep_vertical={bool(segment.get('keep_vertical'))}")
            transport.execute_prepared(segment, speed, timeout_s=config["arm"]["joint_timeout_s"])
            devices.verify_pose(segment["tcp_path"][-1])
    else:
        goal = finite_vector(seated.tcp_pose, 6, "confirmed insertion endpoint")
        devices.verify_pose(goal, seated.gripper_m)
    placement_phase(devices, "release", float(devices.snapshot().tcp_pose[2]))
    atomic_json(output / "release_started.json", {"target_slot": saved["slot"],
                                                 "release_command_started": True,
                                                 "flange_pose_m_rad": goal})
    recorder = getattr(devices, "placement_recorder", None)
    if getattr(recorder, "group_metadata", None) is not None:
        recorder.event("release_command", {"width_m": settings["cycle"]["release_width_m"],
                                          "force_n": settings["gripper_force_n"], "flange_pose_m_rad": goal})
    devices.arm.move_gripper(settings["cycle"]["release_width_m"], settings["gripper_force_n"],
                             tolerance_m=settings["gripper_tolerance_m"])
    atomic_json(output / "release.json", {"actual": devices.snapshot(), "target_slot": saved["slot"],
                                          "release_command_sent": True, "physical_outcome": "unverified"})
    ps = destination.load_settings(config.path(settings["cycle"]["placement_settings_path"]))
    ps["speed_percent"] = settings["speed_percent"]
    devices.settings = ps
    try:
        from tube_sorting.common.pressing.placement_press import run_post_place
        review = {}
        if insertion_operator is not None:
            from .insertion_cycle import review_wrist
            review["review"] = lambda stage: review_wrist(devices, output, saved["slot"], stage, insertion_operator)
        press = run_post_place(config, settings, devices, goal, saved["slot"], output, **review)
        # The press has already retreated. Continue lifting to transit Z before
        # the usual observation-1 return, or use the normal lift when disabled.
        before = devices.snapshot()
        placement_phase(devices, "post_release_lift", float(before.tcp_pose[2]))
        lifted = vertical_pose(before.tcp_pose)
        lifted[2] = max(lifted[2], ps["transit_flange_z_m"])
        poses, joints = transport.ik.path(before.tcp_pose, lifted, before.joint_rad)
        lift = {"start_tcp": before.tcp_pose, "tcp_path": poses, "joint_path": joints,
                "motion": "movel", "keep_vertical": True}
        atomic_json(output / "post_release_lift.json", lift)
        transport.execute_prepared(lift, settings["cycle"]["placement_lift_speed_percent"])
        devices.verify_pose(lifted)
        placement_phase(devices, "return_and_review")
        devices.move_to_observation()
        observation = output / "observation_1_after"
        devices.capture(observation)
        projected = destination.project_observation(config, ps, observation, output / "placement_review")
        names = [name for name in projected["projection"]["files"]
                 if name.startswith("boxes_tube_top_") and name.endswith("_pixels.json")]
        if len(names) != 1:
            raise ValueError("Expected one final mouth-plane projection")
        detect_saved_image(observation / "wrist_original.png", output / "placement_review/projection" / names[0],
                           output / "placement_review/occupancy", box_id=2, overrides=ps["occupancy"]["2"])
        occupancy = json.loads((output / "placement_review/occupancy/occupancy.json").read_text())
        selected = next(row for row in occupancy["slots"] if row["slot"] == saved["slot"])
        state = ("unknown" if selected["review_reasons"] or selected["occupied"] is None
                 else "occupied" if selected["occupied"] else "empty")
        result = {"target_slot": saved["slot"], "visual_state": state, "measurement": selected,
                  "placement_press": press,
                  "meaning": "Fresh target occupancy; does not prove grasp/placement mechanical quality"}
        atomic_json(output / "placement_state.json", result)
        return result
    finally:
        devices.settings = settings


def run(config: Config, settings: dict, slot: str, output: Path, *, from_observation_2: bool = False,
        align_only: bool = True, target_slot: str | None = None,
        devices_factory: Callable | None = None, tracker_factory: Callable | None = None,
        approach_only: bool = False, projected_capture_only: bool = False,
        grasp_only: bool = False, observe_only: bool = False, roi_selector: Callable | None = None,
        barcode_inbox: ScanInbox | None = None, tracking_method: str = "tapir",
        insertion_operator: Callable | None = None, placement_only: bool = False,
        hover_destination: dict | None = None) -> dict:
    """Run the six stages or an explicit observation-2-to-alignment prefix."""
    slot_indices(slot)
    if tracking_method not in {"lk", "tapir"}:
        raise ValueError("tracking_method must be lk or tapir")
    hover = hover_destination is not None
    if hover:
        from tube_sorting.common.workflow.central_hover import (MIN_TRANSFER_Z_M, hover_after_lift, plan_hover,
                                    plan_loaded_lift, transfer_height_m)
        if (grasp_only or "central_grasp" not in config.values or tracking_method != "lk"
                or not settings.get("refine_rack") or hover_destination["hover_z_m"] != MIN_TRANSFER_Z_M
                or settings.get("grip_flange_z_m") is None
                or not np.isclose(settings["grip_flange_z_m"] + settings["grasp"]["lift_m"],
                                  transfer_height_m(config))):
            raise ValueError(f"持管悬停需要中央码精定位、LK 和 {MIN_TRANSFER_Z_M*1000:g} mm 转运下限")
    hold_pick = grasp_only or hover
    if hold_pick and (align_only or not from_observation_2 or target_slot is not None
                       or insertion_operator is not None or barcode_inbox is not None):
        raise ValueError("Grasp-only requires observation 2 without a destination, insertion or barcode")
    if observe_only and (not align_only or not from_observation_2 or approach_only or target_slot is not None):
        raise ValueError("Observe-only stops at observation 2")
    if "central_grasp" in config.values:
        if not from_observation_2 or not (align_only or hold_pick):
            raise ValueError("Central marker layout supports independent grasp only")
        if not observe_only and settings.get("center_marker_roi") is None:
            raise ValueError("Select the central ID4 in the observation image first")
        if not (observe_only or approach_only) and "profile" not in settings["grasp_reference"]:
            raise ValueError("请先用 --teach 在新高度示教管口中心")
        if hold_pick and settings.get("grip_flange_z_m") is None:
            raise ValueError("Missing measured grip flange height")
    if placement_only and (from_observation_2 or not align_only or insertion_operator is not None):
        raise ValueError("Placement-only requires the initial alignment-only cycle prefix")
    if approach_only and (not from_observation_2 or not align_only):
        raise ValueError("Approach-only requires the observation-2 no-grasp prefix")
    if projected_capture_only and not approach_only:
        raise ValueError("Projected capture requires approach-only mode")
    if insertion_operator is not None and align_only:
        raise ValueError("Insertion teaching requires the full grasp and placement cycle")
    if not from_observation_2:
        if target_slot is None:
            raise ValueError("Box-2 slot is required when preparing placement")
        slot_indices(target_slot)
    elif not align_only and not hold_pick:
        raise ValueError("Starting at observation 2 requires --align-only; no destination was prepared")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "two_observation_cycle", "status": "running", "slot": slot,
              "target_slot": target_slot, "from_observation_2": from_observation_2,
              "align_only": align_only, "settings": settings, "output": str(output),
              "approach_only": approach_only, "grasp_only": grasp_only, "observe_only": observe_only,
              "tracking_backend": "none" if projected_capture_only or observe_only else tracking_method,
              "projected_capture_only": projected_capture_only, "stages": [], "cleanup": [],
              "grasp_executed": False, "placement_executed": False,
              "hardware_operated": False, "physical_outcome": "unverified"}
    devices = stream = evidence = control = estimator = motion = None
    primary_error = None

    def phase(name):
        report["phase"] = name
        report["stages"].append(name)
        if tracking_method == "lk" and stream is not None and hasattr(stream, "record_phase"):
            stream.record_phase(name)
        atomic_json(output / "run_report.json", report)
        if devices is not None:
            if getattr(devices, "placement_recorder", None) is not None:
                placement_phase(devices, name)
            devices.check()
            if devices.on_status:
                devices.on_status(phase=name)
        number = {"move_to_observation_2": 5, "tapir_startup": 6, "lk_startup": 6,
                  "measured_mouth_xy_servo": 7, "pick_descent": 8,
                  "return_loaded_to_observation_1": 9}.get(name)
        if number is not None:
            log_phase(logger, number)
        logger.debug(f"[observation2-cycle] {name}")

    try:
        insertion_profile = None
        if insertion_operator is not None:
            from . import insertion_cycle
            insertion_profile = insertion_cycle.prepare(config, settings)
        scanning = (not hold_pick and not align_only and insertion_operator is None
                    and scan_options(config, settings)["enabled"])
        if scanning and barcode_inbox is None:
            raise TaskError("operator", "barcode_receiver_required",
                            "完整流程已启用扫码，请使用 scripts/run_cycle_gui.py --legacy 接收扫码枪编号")
        from tube_sorting.common.kinematics.eaik_servo import preflight as eaik_preflight
        report["xy_servo"] = eaik_preflight()
        logger.debug(f"[descent-speeds] grasp={settings['grasp']['descent_speed_percent']}%; "
              f"placement={settings['cycle']['placement_descent_speed_percent']}%; "
              "independent of transit and XY servo speeds")
        saved_path = config.path(settings["cycle"]["observation_2_path"])
        saved = validate_observation_pose(config, json.loads(saved_path.read_text()), observation_index=2)
        report["observation_2"] = file_reference(saved_path)
        report["observation_1"] = config["survey_seed"]
        atomic_json(output / "observation_2.json", saved)
        if "central_grasp" in config.values:
            from tube_sorting.common.workflow.central_heights import grasp_observation_target
            saved = grasp_observation_target(config, saved, saved_path)
            report["observation_2_target"] = saved
        calibration = json.loads(config.path(settings["handeye_path"]).read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("Accepted hand-eye calibration required")
        tracker = None
        if not placement_only and not projected_capture_only and not observe_only and tracking_method == "tapir":
            if tracker_factory is None:
                from tube_sorting.common.vision.grasp.service import TapirTracker
                tracker_factory = TapirTracker
                log_phase(logger, 0)
            tracker = tracker_factory(config)  # CUDA/model preflight before camera or arm allocation.
        if devices_factory is None:
            from tube_sorting.common.hardware.grasp_only import GraspDevices
            devices_factory = GraspDevices
        devices = devices_factory(config, settings)
        report["hardware_operated"] = True
        devices.open(calibration)
        report["placement_recording"] = {"enabled": recording_options(settings)["enabled"],
                                         "preparation": str(output / "placement_recording/preparation"),
                                         "insertion": str(output / "placement_recording/insertion")}
        estimator = RimCenter(settings["detector"])
        evidence = GraspEvidence(output, settings, devices.on_status or (lambda **kw: None))
        with devices.monitor(), ExitStack() as capture:
            group_recorder = None
            if insertion_profile is not None:
                report["raw_insertion_capture"] = str(output / "raw_capture")
                group_recorder = capture.enter_context(insertion_cycle.capture_group(
                    config, settings, devices, output, calibration, insertion_profile, slot, target_slot))
            prepared = None
            if not from_observation_2:
                phase("observation_1_and_prepare_box2")
                with (nullcontext(group_recorder) if group_recorder is not None else record_placement(
                                      config, settings, devices, output / "placement_recording/preparation",
                                      window="empty_gripper_alignment", source_slot=slot,
                                      target_slot=target_slot)) as recorder:
                    devices.placement_recorder = recorder
                    try:
                        selection = {} if insertion_profile is None else {"random_source": slot}
                        prepared = prepare_destination(config, settings, devices, target_slot,
                                                       output / "destination", **selection)
                    finally:
                        devices.placement_recorder = group_recorder
                report["prepared_destination"] = file_reference(output / "destination/aligned_pose.json")
                if placement_only:
                    report["final_hold"] = devices.hold()
                    report["aligned_feedback"] = json_value(devices.snapshot())
                    phase("placement_aligned_only_no_grasp")
                    report["status"] = "completed"
                    return report
            phase("move_to_observation_2")
            observation = move_to_observation(config, settings, devices, saved, output)
            if observe_only and roi_selector is not None:
                _, image, _, _, _ = load_pair(config, observation["frame"])
                settings["center_marker_roi"] = roi_selector(image)
            phase("fresh_observation_2_id4_pnp")
            target, prior, _ = localize_tube_top(config, settings, observation["frame"], slot, output / "source")
            rack_batch = hover and (hover_destination.get("automatic") or {}).get("rack_batch")
            if rack_batch:
                from tube_sorting.common.workflow.central_batch import check_live_rack
                check_live_rack(hover_destination["automatic"], prior, hover_destination)
                report["rack_batch"] = rack_batch
            report["coarse_target"] = json_value(target)
            if observe_only:
                from tube_sorting.common.vision.observation.projection_export import export_projections
                _, _, _, image_path, camera_path = load_pair(config, observation["frame"])
                export_projections(config, image_path, camera_path, output / "projection",
                                   rack_pose_path=Path(prior["pose"]["path"]), label_slots=False)
                report["final_hold"] = devices.hold()
                phase("observed_only_no_approach")
                report["status"] = "completed"
                return report
            if hold_pick and "central_grasp" in config.values:
                tcp_z = settings["grip_flange_z_m"] - settings["tcp_offset_flange_m"][2]
                if tcp_z <= target["slot_surface_base_xyz_m"][2]:
                    raise ValueError("闭爪时物理 TCP 将到达或低于分格板，检查闭爪法兰 Z 和中央码投影")
            phase("precheck_grasp_approach")
            current = devices.snapshot()
            plan = plan_grasp_approach(config, settings, current, target)
            atomic_json(output / "approach_plan.json", plan)
            phase("open_gripper_and_capture_fresh_tracking_seed")
            devices.arm.move_gripper(settings["gripper_width_m"], settings["gripper_force_n"],
                                     tolerance_m=settings["gripper_tolerance_m"])
            devices.verify_pose(current.tcp_pose, settings["gripper_width_m"])
            phase("tracking_seed_capture")
            if tracking_method == "lk" and not projected_capture_only:
                from tube_sorting.common.vision.grasp.periodic_lk_session import PeriodicLKSession
                stream = PeriodicLKSession(devices, settings, output, evidence)
            seed_path = devices.capture_projection_pair(output / "tracking_seed")
            projection, frame, _ = project_source(config, settings, prior, seed_path, output / "seed_projection")
            if projection["status"] != "in_frame":
                raise TaskError("recognition", "observation2_target_not_visible",
                                "Target projection must be visible at observation 2")
            _, _, camera, _, _ = load_pair(config, seed_path)
            from tube_sorting.common.calibration.camera.records import camera_signature
            if camera_signature(camera) != settings["grasp_reference"]["camera_signature"]:
                raise ValueError("Actual camera differs from grasp center/reference calibration")
            geometry = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
            paired_record = json.loads(Path(seed_path).read_text())
            from scipy.spatial.transform import Rotation
            measured = np.asarray(paired_record["T_base_flange"])
            pose = np.r_[measured[:3, 3], Rotation.from_matrix(measured[:3, :3]).as_euler("xyz")]
            hint, pitch = projected_hint(prior, camera, geometry, pose)
            center = prediction_center(frame, hint, pitch, seed_rack_z_m=prior["projection_rack_z_m"])
            center.diagnostics.update(seed_pose_method=prior["source_pose_method"],
                                      seed_pose_marker_ids=prior["pose_marker_ids"])
            evidence.save(frame, center.diagnostics, "observation2_seed")
            if projected_capture_only:
                initial = {
                    "kind": "aruco_projection_initialization", "schema_version": 1,
                    "captured_at": frame.captured_at, "source_frame_number": frame.number,
                    "source_timestamp_ms": paired_record.get("image_device_timestamp_ms"),
                    "hint_px": projection["pixel_uv"], "pitch_px": pitch,
                    "center_semantics": "geometric_projection", "is_ground_truth": False,
                    "projection": file_reference(output / "seed_projection/projection.json"),
                    "paired_frame": file_reference(seed_path),
                }
                atomic_json(output / "initial_projection.json", initial)
                report["initialization"] = file_reference(output / "initial_projection.json")
                phase("approach_from_aruco_projection")
                devices.approach(plan)
                report["arrival"] = devices.verify_arrival(target)
                report["final_hold"] = devices.hold()
                phase("coarse_only_no_servo")
                report["coarse_feedback"] = json_value(devices.snapshot())
                atomic_json(output / "coarse_grasp_pose.json", report["coarse_feedback"])
                report["status"] = "completed"
                return report
            if tracking_method == "lk":
                import cv2
                cv2.setNumThreads(1)
                phase("lk_startup")
                measured_seed = estimator.estimate(frame, hint, pitch)
                evidence.save(frame, measured_seed.diagnostics, "lk_seed")
                stream.start(frame, measured_seed.diagnostics, pitch)
                stream.wait_ready(settings["grasp"]["tracking_startup_timeout_s"])
                devices.vision_check = stream.check
                phase("approach_with_lk_and_periodic_detection")
                devices.approach(plan)
                report["arrival"] = devices.verify_arrival(target)
            else:
                control = ReseedOnlyControl(devices, settings["tracking_jaw_switch"])
                control.width = settings["gripper_width_m"]
                control.enable()
                devices.jaw_switch = control
                recovery_factory = partial(MouthReseedRecovery, prior=prior, camera=camera, geometry=geometry,
                                           estimator=estimator, evidence=evidence)
                stream = RimStream(devices, tracker, estimator, pitch, config["tracking"]["result_timeout_s"],
                                   evidence.record, startup_timeout_s=settings["grasp"]["tracking_startup_timeout_s"],
                                   warmup_frames=settings["grasp"]["tracking_warmup_frames"], tapir_only=True,
                                   jaw_switch=control, record_occlusion=evidence.record_occlusion,
                                   recovery_output=output, recovery_factory=recovery_factory,
                                   keep_recovery_in_rim=True, stop_tracking_after_first_rim=True)
                phase("tapir_startup")
                stream.start(frame, center)
                stream.wait_ready(service=control.service)
                if hasattr(stream, "startup_status"):
                    report["tracking_startup"] = stream.startup_status()
                devices.vision_check = stream.check
                phase("approach_with_tapir_and_measured_reseed")
                devices.approach(plan)
                control.finalize()
                report["arrival"] = devices.verify_arrival(target)
            if approach_only:
                devices.vision_check = None
                devices.jaw_switch = None
                report["final_hold"] = devices.hold()
                phase("coarse_only_no_servo")
                stream.close()
                stream = None
                report["coarse_feedback"] = json_value(devices.snapshot())
                atomic_json(output / "coarse_grasp_pose.json", report["coarse_feedback"])
                report["status"] = "completed"
                return report
            if tracking_method == "lk":
                last_frame, last_result = stream.current()
                report["tracking_handoff"] = {"source_frame_number": last_frame.number,
                    "captured_at": last_frame.captured_at, "center_px": last_result["center_px"],
                    "scale_px": last_result["scale_px"]}
                devices.hold()
                devices.vision_check = None
                stream.close()
                stream = None
                from .stationary_grasp_servo import StationaryServoMotion
                transport = Transport(devices.arm, config)
                motion = StationaryServoMotion(config, settings, devices, transport,
                    last_result["center_px"], last_result["scale_px"], evidence, output)
                phase("measured_mouth_xy_servo")
                report["servo_tracking"] = "lk_stopped_fresh_stationary_rim_PD"
                report["servo"] = align(config, settings, devices, None, transport, evidence, output, motion=motion)
                motion.close()
                motion = None
                devices.hold()
            else:
                phase("measure_mouth_at_servo_position")
                measured_frame, measured_center = stream.enable_rim_measurements(
                    timeout_s=settings["grasp"]["capture_timeout_s"])
                evidence.save(measured_frame, measured_center.diagnostics, "servo_handoff")
                devices.jaw_switch = None
                report["servo_tracking"] = "disabled_after_first_measured_rim"
                phase("measured_mouth_xy_servo")
                transport = Transport(devices.arm, config)
                report["servo"] = align(config, settings, devices, stream, transport, evidence, output)
                stream.check()
                devices.vision_check = None
                devices.jaw_switch = None
                devices.hold()
                stream.close()
                stream = None
            report["aligned_feedback"] = json_value(devices.snapshot())
            atomic_json(output / "aligned_grasp_pose.json", report["aligned_feedback"])
            if not align_only:
                phase("precheck_pick")
                before = devices.snapshot()
                pick_options = settings["grasp"]
                pick_log = None
                close_force = settings["gripper_force_n"]
                if hold_pick and "central_grasp" in config.values:
                    from tube_sorting.common.recording.central_pick import CentralPickEvidence

                    grip_z = settings["grip_flange_z_m"]
                    descent = float(before.tcp_pose[2]) - grip_z
                    if not 0 < descent < before.tcp_pose[2]:
                        raise ValueError("Closed-jaw target must be below the measured servo height")
                    pick_options = dict(pick_options, descent_m=descent)
                    close_force = settings["grip_force_n"]
                    pick_log = CentralPickEvidence(devices, output, pick_options["grip_width_m"])
                    capture.callback(pick_log.close)
                    report["pick_evidence"] = str(pick_log.path)
                pick = plan_pick(transport, before, pick_options)
                if pick_log:
                    pick.update(grip_force_n=close_force, grip_width_m=pick_options["grip_width_m"])
                    if "grip_min_width_m" in settings:
                        pick.update(grip_min_width_m=settings["grip_min_width_m"], grip_mode="force_feedback")
                if hover:
                    report["hover_slot"] = hover_destination["slot"]
                    report["prepared_destination"] = hover_destination["aligned_pose"]
                    pick["lift"] = plan_loaded_lift(transport, pick)
                    precheck = plan_hover(transport, pick["lift_target"], pick["lift"]["joint_path"][-1],
                                          hover_destination)
                    if rack_batch:
                        from tube_sorting.common.workflow.central_batch import check_press_branch
                        check_press_branch(transport, precheck, hover_destination)
                    atomic_json(output / "hover_precheck.json", precheck)
                atomic_json(output / "pick_plan.json", pick)
                verified = devices.verify_pose(before.tcp_pose, settings["grasp"]["align_width_m"])
                if "central_grasp" in config.values:
                    from tube_sorting.common.workflow.central_pick_guard import check_pick_slot

                    check_pick_slot(report, slot, prior, geometry, verified.tcp_pose, pick["descent_target"],
                                    config["arm"]["motion_position_tolerance_m"],
                                    view_shift_mm=config["central_grasp"].get("observation_x_shift_mm", 0))
                phase("pick_descent")
                descent_io = {"progress_callback": partial(pick_log.record, "descent")} if pick_log else {}
                transport.execute_prepared(pick["descent"], settings["grasp"]["descent_speed_percent"], **descent_io)
                devices.verify_pose(pick["descent_target"], settings["grasp"]["align_width_m"])
                if pick_log:
                    pick_log.checkpoint("after_descent", pick["descent_target"], pick_options["align_width_m"])
                phase("grip_and_lift")
                grip = None
                if pick_log and "grip_min_width_m" in settings:
                    from tube_sorting.common.workflow.central_grip import ForceGrip
                    grip = ForceGrip(pick_log, settings, (hover_destination or {}).get("automatic"), report)
                report["grasp_command_started"] = True
                atomic_json(output / "run_report.json", report)
                devices.arm.move_gripper(settings["grasp"]["grip_width_m"], close_force, grasp=True)
                report["grasp_executed"] = True
                if grip:
                    grip.settle_close(pick["descent_target"])
                elif pick_log:
                    pick_log.checkpoint("after_close", pick["descent_target"])
                if rack_batch:
                    from tube_sorting.common.workflow.central_lift import LiftMonitor
                    monitor = LiftMonitor(pick_log, hover_destination["automatic"], report, grip)
                    monitor.execute(transport, pick["lift"], settings["grasp"]["lift_speed_percent"])
                else:
                    lift_io = {"progress_callback": partial(pick_log.record, "lift")} if pick_log else {}
                    if grip:
                        lift_io["progress_callback"] = grip.lift
                    transport.execute_prepared(pick["lift"], settings["grasp"]["lift_speed_percent"], **lift_io)
                devices.verify_pose(pick["lift_target"])
                if hold_pick:
                    report["final_hold"] = devices.hold()
                    if grip:
                        if not report["final_hold"].get("requested"):
                            raise ValueError("无法确认抬升后保持指令，停止调节")
                        grip.settle("force_lift")
                    if pick_log:
                        pick_log.checkpoint("after_lift", pick["lift_target"])
                        if grip:
                            grip.record_hold("after_lift")
                        report["grasp_assessment"] = pick_log.finish(motion_only=hover)
                        report["physical_outcome"] = report["grasp_assessment"]["outcome"]
                    if hover:
                        report["lift_hold"] = report.pop("final_hold")
                        if not report["lift_hold"].get("requested"):
                            raise ValueError("无法确认抬升后保持指令，停止转运")
                        report["hover"] = hover_after_lift(
                            devices, transport, hover_destination, pick, pick_log,
                            report["grasp_assessment"], output, phase, grip=grip)
                        report["final_hold"] = report["hover"]["hold"]
                    report["final_feedback"] = json_value(devices.snapshot())
                    phase("hover_complete_hold" if hover else "grasp_and_lift_complete_hold")
                    report["status"] = "completed"
                    return report
                phase("return_loaded_to_observation_1")
                report["loaded_observation_1_return"] = return_loaded_to_observation_1(
                    config, settings, devices, output)
                if scanning:
                    phase("scan_and_register")
                    report["barcode_record"] = scan_and_register(
                        config, settings, devices, barcode_inbox, output / "barcode_scan",
                        source=slot, target=target_slot)
                    atomic_json(output / "run_report.json", report)
                    phase("return_scanned_to_observation_1")
                    report["scanned_observation_1_return"] = return_loaded_to_observation_1(
                        config, settings, devices, output / "barcode_scan")
                phase("transfer_release_and_observation_1_review")
                barcode = (report.get("barcode_record") or {}).get("barcode")
                release_options = {}
                if insertion_profile is not None:
                    report["insertion_teaching_session"] = str(output / "insertion_teaching")
                    release_options["seated"] = insertion_cycle.correct(
                        config, devices, prepared, output, insertion_profile, insertion_operator,
                        source_slot=slot)
                    release_options["insertion_operator"] = insertion_operator
                with (nullcontext(group_recorder) if group_recorder is not None else record_placement(
                                      config, settings, devices, output / "placement_recording/insertion",
                                      window="loaded_placement", source_slot=slot, target_slot=target_slot,
                                      barcode=barcode)) as recorder:
                    devices.placement_recorder = recorder
                    try:
                        report["placement_state"] = finish_transfer(config, settings, devices, prepared,
                                                                    output, **release_options)
                        report["placement_executed"] = True
                    finally:
                        devices.placement_recorder = group_recorder
            report["final_hold"] = devices.hold()
            report["status"] = "completed"
            phase("aligned_only_no_grasp" if align_only else "cycle_finished")
    except (Exception, KeyboardInterrupt) as error:
        primary_error = error
        report["status"] = "interrupted" if isinstance(error, (ExecutionCancelled, KeyboardInterrupt)) else "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["failure"] = failure_dict(error, report.get("phase", "preflight"))
    finally:
        report["release_command_started"] = (output / "release_started.json").exists()
        if control is not None:
            report["tracking_reseed"] = {"state": control.state(), "events": control.events}
        if devices is not None:
            devices.jaw_switch = devices.vision_check = None
            if report["status"] != "completed":
                try:
                    report["failure_hold"] = devices.hold()
                    from .retry_checkpoint import verify_retry_checkpoint
                    report["retry_recovery"] = verify_retry_checkpoint(config, devices, report, output)
                except (Exception, KeyboardInterrupt) as error:
                    report["cleanup"].append({"hold_error": str(error)})
        for name, resource in (("motion", motion), ("stream", stream), ("evidence", evidence), ("devices", devices)):
            if resource is not None:
                if (name == "evidence" and report["status"] != "completed" and estimator is not None
                        and estimator.last_diagnostics is not None):
                    try:
                        failed_frame, diagnostics = estimator.last_diagnostics
                        report["failure_overlay"] = evidence.save(failed_frame, diagnostics, "failure")
                    except (Exception, KeyboardInterrupt) as error:
                        report["cleanup"].append({"resource": "failure_evidence", "error": str(error)})
                try:
                    result = resource.close()
                    if name == "devices":
                        report["cleanup"].extend(result)
                except (Exception, KeyboardInterrupt) as error:
                    # LK close rethrows the worker fault to catch last-frame failures.
                    if name == "stream" and tracking_method == "lk" and error is primary_error:
                        continue
                    report["cleanup"].append({"resource": name, "error": str(error)})
        if report["cleanup"]:
            report["status"] = "failed"
            logger.error("资源清理失败：%s", report["cleanup"])
        if report.get("barcode_record"):
            try:
                from tube_sorting.common.inventory.barcodes import BarcodeStore
                record = report["barcode_record"]
                report["barcode_record"] = BarcodeStore(config, "physical").finish(
                    record["barcode"], record["attempt_path"], report)
                atomic_json(output / "barcode_scan/barcode.json", report["barcode_record"])
            except Exception as error:
                report["status"] = "failed"
                report["cleanup"].append({"resource": "barcode_outcome", "error": str(error)})
                if not report.get("error"):
                    report["error"] = f"扫码入库结果更新失败：{type(error).__name__}: {error}"
                logger.exception("扫码入库结果更新失败；抓取/放置动作标记保留，请核对本次记录")
        if "insertion_teaching_session" in report:
            try:
                report["insertion_dataset_export"] = insertion_cycle.export_training(
                    Path(report["insertion_teaching_session"]), report)
                if report["insertion_dataset_export"]["status"] == "failed":
                    logger.error("本轮纠偏数据导出失败：%s", report["insertion_dataset_export"]["error"])
            except Exception as error:
                report["insertion_dataset_export"] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
                logger.exception("本轮纠偏会话记录更新失败")
        atomic_json(output / "run_report.json", report)
    if report["status"] == "completed" and not align_only:
        log_phase(logger, 11)
    return report
