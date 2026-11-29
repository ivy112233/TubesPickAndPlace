"""Prepare box 2, reobserve box 1 at observation 2, track/align, and optionally transfer."""

from functools import partial
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from ..calibration.records import file_reference
from ..grasp.approach import plan_approach as plan_grasp_approach
from ..grasp.observation2_reseed import MouthReseedRecovery, ReseedOnlyControl, projected_hint
from ..grasp.inner_rim import InnerRimCenter as RimCenter
from ..grasp.rim_stream import RimStream, prediction_center
from ..observation.source_reprojection import project_source
from ..recording.storage import atomic_json, json_value
from ..recording.placement import record_placement, recording_options, placement_phase
from ..transport.service import Transport
from . import slot_approach_common as destination
from .errors import ExecutionCancelled, TaskError, failure_dict
from .config import Config
from .barcode_scan import ScanInbox, scan_and_register, scan_options
from .grasp_observation_test import load_pair, localize_tube_top, validate_observation_pose, verify_observation
from .grasp_only import GraspEvidence, align, load_settings as load_grasp_settings, plan_pick
from .types import finite_vector, slot_indices

from wrist_tube_sorter.terminal_logging import get_logger, log_phase

logger = get_logger(__name__)


def load_settings(config: Config, path: Path) -> dict:
    """Resolve independent cycle settings without changing existing grasp/placement profiles."""
    options = yaml.safe_load(Path(path).read_text())
    if options.get("schema_version") != 1:
        raise ValueError("Expected observation-2 cycle schema 1")
    settings = load_grasp_settings(config, config.path(options["grasp_settings_path"]))
    settings["cycle"] = options
    settings["speed_percent"] = settings["coarse_speed_percent"] = options["speed_percent"]
    settings["run_timeout_s"] = options["run_timeout_s"]
    # Tracking approach/resume and reseed return keep their independent speeds.
    settings["max_reprojection_px"] = settings["slot_projection_pose"]["max_reprojection_px"]
    settings["tracking_preopen_width_m"] = settings["gripper_width_m"]
    switch = settings["tracking_jaw_switch"]
    switch.update(reseed_visible_points=options["reseed"]["effective_points_threshold"],
                  maximum_reseeds=options["reseed"]["maximum_reseeds"],
                  clear_frames=options["reseed"]["confirm_frames"],
                  recovery_timeout_s=options["reseed"]["timeout_s"],
                  final_width_m=settings["gripper_width_m"])
    from .grasp_reference import GRASP_FLANGE_Z_M, load_grasp_reference
    from ..grasp.inner_rim import METHOD
    settings["mouth_detector_method"] = METHOD
    settings["target_flange_z_m"] = GRASP_FLANGE_Z_M
    load_grasp_reference(config, settings)
    from .grasp_only import validate_settings
    validate_settings(settings)
    place_z = options["placement_flange_z_m"]
    if (type(options["speed_percent"]) is not int or not 1 <= options["speed_percent"] <= 100
            or not np.isfinite(options["run_timeout_s"]) or options["run_timeout_s"] <= 0
            or place_z is not None and (not np.isfinite(place_z)
                                       or not 0 < place_z <= settings["transit_flange_z_m"])
            or not np.isfinite(options["release_width_m"]) or not 0 < options["release_width_m"] <= .07):
        raise ValueError("Invalid observation-2 cycle speed, timeout, placement height or release width")
    if switch["reseed_visible_points"] < config["tracking"]["minimum_visible_points"]:
        raise ValueError("Reseed threshold must cover TAPIR's minimum visible points")
    from ..pressing.placement_press import load_settings as load_press_settings
    load_press_settings(config, settings)
    for name in ("placement_descent_speed_percent", "placement_lift_speed_percent"):
        speed = options[name]
        if type(speed) is not int or not 1 <= speed <= 100:
            raise ValueError(f"Invalid {name}; expected 1..100 percent")
    above_z = options["placement_above_flange_z_m"]
    if not np.isfinite(above_z) or above_z <= 0:
        raise ValueError("Invalid placement-above flange height")
    scan_options(config, settings)
    recording_options(settings)
    return settings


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
    from ..transport.model import PiperModel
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


def prepare_destination(config: Config, settings: dict, devices: Any, slot: str, output: Path) -> dict:
    """Save box-2 visual alignment without invoking the manual loading demonstration."""
    from ..hardware.slot_approach import SlotApproachDevices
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


def finish_transfer(config: Config, settings: dict, devices: Any, saved: dict, output: Path) -> dict:
    """Place at the prepared XY/RPY and return to global observation for fresh occupancy."""
    from ..observation.red_occupancy import detect_saved_image

    transport = Transport(devices.arm, config)
    from ..transport.kinematics import vertical_pose
    goal = vertical_pose(saved["flange_pose_m_rad"])
    if settings["cycle"]["placement_flange_z_m"] is not None:
        goal[2] = settings["cycle"]["placement_flange_z_m"]
    plan = plan_loaded_transfer(transport, devices.snapshot(), goal,
                                settings["cycle"]["placement_above_flange_z_m"])
    plan["descent_speed_percent"] = settings["cycle"]["placement_descent_speed_percent"]
    atomic_json(output / "transfer_plan.json", plan)
    for index, segment in enumerate(plan["segments"]):
        devices.check()
        placement_phase(devices, "placement_descent" if index == len(plan["segments"]) - 1 else "placement_transit",
                        float(devices.snapshot().tcp_pose[2]))
        speed = (plan["descent_speed_percent"] if index == len(plan["segments"]) - 1
                 else settings["speed_percent"])
        logger.debug(f"[transfer] {'placement_descent' if segment.get('keep_vertical') else 'transit'}; "
              f"{'MoveL' if segment.get('motion') == 'movel' else 'MoveJ'} speed={speed}%; "
              f"keep_vertical={bool(segment.get('keep_vertical'))}")
        transport.execute_prepared(segment, speed, timeout_s=config["arm"]["joint_timeout_s"])
        devices.verify_pose(segment["tcp_path"][-1])
    placement_phase(devices, "release", float(devices.snapshot().tcp_pose[2]))
    atomic_json(output / "release_started.json", {"target_slot": saved["slot"],
                                                 "release_command_started": True,
                                                 "flange_pose_m_rad": goal})
    devices.arm.move_gripper(settings["cycle"]["release_width_m"], settings["gripper_force_n"],
                             tolerance_m=settings["gripper_tolerance_m"])
    atomic_json(output / "release.json", {"actual": devices.snapshot(), "target_slot": saved["slot"],
                                          "release_command_sent": True, "physical_outcome": "unverified"})
    ps = destination.load_settings(config.path(settings["cycle"]["placement_settings_path"]))
    ps["speed_percent"] = settings["speed_percent"]
    devices.settings = ps
    try:
        from ..pressing.placement_press import run_post_place
        press = run_post_place(config, settings, devices, goal, saved["slot"], output)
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
        barcode_inbox: ScanInbox | None = None, tracking_method: str = "tapir") -> dict:
    """Run the six stages or an explicit observation-2-to-alignment prefix."""
    slot_indices(slot)
    if tracking_method not in {"lk", "tapir"}:
        raise ValueError("tracking_method must be lk or tapir")
    if approach_only and (not from_observation_2 or not align_only):
        raise ValueError("Approach-only requires the observation-2 no-grasp prefix")
    if projected_capture_only and not approach_only:
        raise ValueError("Projected capture requires approach-only mode")
    if not from_observation_2:
        if target_slot is None:
            raise ValueError("Box-2 slot is required when preparing placement")
        slot_indices(target_slot)
    elif not align_only:
        raise ValueError("Starting at observation 2 requires --align-only; no destination was prepared")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "two_observation_cycle", "status": "running", "slot": slot,
              "target_slot": target_slot, "from_observation_2": from_observation_2,
              "align_only": align_only, "settings": settings, "output": str(output),
              "approach_only": approach_only,
              "tracking_backend": "none" if projected_capture_only else tracking_method,
              "projected_capture_only": projected_capture_only, "stages": [], "cleanup": [],
              "grasp_executed": False, "placement_executed": False,
              "hardware_operated": False, "physical_outcome": "unverified"}
    devices = stream = evidence = control = estimator = motion = None

    def phase(name):
        report["phase"] = name
        report["stages"].append(name)
        if tracking_method == "lk" and stream is not None and hasattr(stream, "record_phase"):
            stream.record_phase(name)
        atomic_json(output / "run_report.json", report)
        if devices is not None:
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
        scanning = scan_options(config, settings)["enabled"] and not align_only
        if scanning and barcode_inbox is None:
            raise TaskError("operator", "barcode_receiver_required",
                            "完整流程已启用扫码，请使用 scripts/run_cycle_gui.py 接收扫码枪编号")
        from ..transport.eaik_servo import preflight as eaik_preflight
        report["xy_servo"] = eaik_preflight()
        logger.debug(f"[descent-speeds] grasp={settings['grasp']['descent_speed_percent']}%; "
              f"placement={settings['cycle']['placement_descent_speed_percent']}%; "
              "independent of transit and XY servo speeds")
        saved_path = config.path(settings["cycle"]["observation_2_path"])
        saved = validate_observation_pose(config, json.loads(saved_path.read_text()), observation_index=2)
        report["observation_2"] = file_reference(saved_path)
        report["observation_1"] = config["survey_seed"]
        atomic_json(output / "observation_2.json", saved)
        calibration = json.loads(config.path(settings["handeye_path"]).read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("Accepted hand-eye calibration required")
        tracker = None
        if not projected_capture_only and tracking_method == "tapir":
            if tracker_factory is None:
                from ..grasp.service import TapirTracker
                tracker_factory = TapirTracker
                log_phase(logger, 0)
            tracker = tracker_factory(config)  # CUDA/model preflight before camera or arm allocation.
        if devices_factory is None:
            from ..hardware.grasp_only import GraspDevices
            devices_factory = GraspDevices
        devices = devices_factory(config, settings)
        report["hardware_operated"] = True
        devices.open(calibration)
        report["placement_recording"] = {"enabled": recording_options(settings)["enabled"],
                                         "preparation": str(output / "placement_recording/preparation"),
                                         "insertion": str(output / "placement_recording/insertion")}
        estimator = RimCenter(settings["detector"])
        evidence = GraspEvidence(output, settings, devices.on_status or (lambda **kw: None))
        with devices.monitor():
            prepared = None
            if not from_observation_2:
                phase("observation_1_and_prepare_box2")
                with record_placement(config, settings, devices, output / "placement_recording/preparation",
                                      window="empty_gripper_alignment", source_slot=slot,
                                      target_slot=target_slot) as recorder:
                    devices.placement_recorder = recorder
                    try:
                        prepared = prepare_destination(config, settings, devices, target_slot, output / "destination")
                    finally:
                        devices.placement_recorder = None
                report["prepared_destination"] = file_reference(output / "destination/aligned_pose.json")
            phase("move_to_observation_2")
            observation = move_to_observation(config, settings, devices, saved, output)
            phase("fresh_observation_2_id4_pnp")
            target, prior, _ = localize_tube_top(config, settings, observation["frame"], slot, output / "source")
            report["coarse_target"] = json_value(target)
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
                from ..grasp.periodic_lk_session import PeriodicLKSession
                stream = PeriodicLKSession(devices, settings, output, evidence)
            seed_path = devices.capture_projection_pair(output / "tracking_seed")
            projection, frame, _ = project_source(config, settings, prior, seed_path, output / "seed_projection")
            if projection["status"] != "in_frame":
                raise TaskError("recognition", "observation2_target_not_visible",
                                "Target projection must be visible at observation 2")
            _, _, camera, _, _ = load_pair(config, seed_path)
            from ..calibration.records import camera_signature
            if camera_signature(camera) != settings["grasp_reference"]["camera_signature"]:
                raise ValueError("Actual camera differs from grasp center/reference calibration")
            geometry = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
            paired_record = json.loads(Path(seed_path).read_text())
            from scipy.spatial.transform import Rotation
            measured = np.asarray(paired_record["T_base_flange"])
            pose = np.r_[measured[:3, 3], Rotation.from_matrix(measured[:3, :3]).as_euler("xyz")]
            hint, pitch = projected_hint(prior, camera, geometry, pose)
            center = prediction_center(frame, hint, pitch, seed_rack_z_m=.015)
            center.diagnostics.update(seed_pose_method="left_aruco", seed_pose_marker_ids=[4])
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
                pick = plan_pick(transport, before, settings["grasp"])
                atomic_json(output / "pick_plan.json", pick)
                devices.verify_pose(before.tcp_pose, settings["grasp"]["align_width_m"])
                phase("pick_descent")
                transport.execute_prepared(pick["descent"], settings["grasp"]["descent_speed_percent"])
                devices.verify_pose(pick["descent_target"], settings["grasp"]["align_width_m"])
                phase("grip_and_lift")
                report["grasp_command_started"] = True
                atomic_json(output / "run_report.json", report)
                devices.arm.move_gripper(settings["grasp"]["grip_width_m"], settings["gripper_force_n"], grasp=True)
                report["grasp_executed"] = True
                transport.execute_prepared(pick["lift"], settings["grasp"]["lift_speed_percent"])
                devices.verify_pose(pick["lift_target"])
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
                with record_placement(config, settings, devices, output / "placement_recording/insertion",
                                      window="loaded_placement", source_slot=slot, target_slot=target_slot,
                                      barcode=(report.get("barcode_record") or {}).get("barcode")) as recorder:
                    devices.placement_recorder = recorder
                    try:
                        report["placement_state"] = finish_transfer(config, settings, devices, prepared, output)
                        report["placement_executed"] = True
                    finally:
                        devices.placement_recorder = None
            report["final_hold"] = devices.hold()
            report["status"] = "completed"
            phase("aligned_only_no_grasp" if align_only else "cycle_finished")
    except (Exception, KeyboardInterrupt) as error:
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
                    report["cleanup"].append({"resource": name, "error": str(error)})
        if report["cleanup"]:
            report["status"] = "failed"
            logger.error("资源清理失败：%s", report["cleanup"])
        if report.get("barcode_record"):
            try:
                from ..inventory.barcodes import BarcodeStore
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
        atomic_json(output / "run_report.json", report)
    if report["status"] == "completed" and not align_only:
        log_phase(logger, 11)
    return report
