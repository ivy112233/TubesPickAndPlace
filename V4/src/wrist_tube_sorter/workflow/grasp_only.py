"""Survey, occupied-source approach, TAPIR/rim XY alignment and one grasp."""

from datetime import datetime, timezone
from copy import deepcopy
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import yaml

from ..calibration.records import file_reference
from ..calibration.transforms import from_pose
from ..grasp.rim import draw_measurement, validate_options
from ..grasp.inner_rim import InnerRimCenter as RimCenter
from ..grasp.rim_stream import RimStream, prediction_center
from ..grasp.approach import plan_approach
from ..grasp.jaw_switch import DEFAULTS as JAW_SWITCH_DEFAULTS, JawSwitch, validate_switch_options
from ..observation.grasp_source import perceive_source
from ..observation.source_reprojection import project_source
from ..recording.storage import atomic_json, dumps, json_value
from ..transport.service import Transport
from .errors import ExecutionCancelled, TaskError, failure_dict
from .slot_approach_common import load_settings as load_observation_settings
from .slot_approach_common import replay_start
from .grasp_servo import GraspServoMotion
from .servo_control import PDController, ResponseManager, validate_control_options
from .types import finite_vector, slot_indices

from wrist_tube_sorter.terminal_logging import get_logger, log_phase

logger = get_logger(__name__)


def load_settings(config, path):
    """Resolve the unchanged observation settings, then independent grasp values."""
    values = yaml.safe_load(Path(path).read_text())
    if values.get("schema_version") != 1:
        raise ValueError("Expected grasp-only settings schema 1")
    if set(values["approach"]) != {"target_flange_z_m", "gripper_width_m"}:
        raise ValueError("Grasp approach may override only flange height and jaw width")
    base_path = config.path(values["observation_settings_path"])
    settings = load_observation_settings(base_path)
    settings.update(values["approach"])
    settings["projection_flange_rpy_rad"] = list(settings["target_flange_rpy_rad"])
    # The source pixel reference belongs to the source grasp orientation,
    # not the independent right-box empty-slot/placement orientation.
    settings["target_flange_rpy_rad"] = list(config["rack_teaching"]["boxes"]["1"]["diagonal_rpy"])
    settings["source_rpy_source"] = "run_profile.rack_teaching.boxes.1.diagonal_rpy"
    # Placement options are never executed or used as an alignment reference.
    settings["servo"] = {"enabled": False, "capture_timeout_s": 10.}
    settings["placement_demo"] = {"enabled": False}
    settings["grasp"] = values["grasp"]
    settings["detector"] = values["detector"]
    settings["tracking_jaw_switch"] = values.get("tracking_jaw_switch", dict(JAW_SWITCH_DEFAULTS))
    settings["observation_settings_source"] = file_reference(base_path)
    validate_settings(settings)
    return settings


def validate_settings(settings):
    """Validate all new motion budgets before camera/CAN allocation."""
    validate_options(settings["detector"])
    validate_switch_options(settings["tracking_jaw_switch"])
    rpy = finite_vector(settings["target_flange_rpy_rad"], 3, "source grasp RPY")
    if from_pose([0, 0, 0, *rpy])[2, 2] > -.98:
        raise ValueError("Source teaching must keep the jaws approximately downward")
    if (settings.get("rack_pose", {}).get("required_ids") != [4, 3]
            or settings.get("slot_projection_pose", {}).get("marker_id") != 4):
        raise ValueError("Grasp uses the unchanged dual occupancy / left slot pose roles")
    if set(settings["grasp"]) - {
            "setpoint_px", "reference_status", "pixel_to_base_axes", "kp_m_per_px", "kd_m_s_per_px",
            "minimum_step_m", "consecutive_aligned", "minimum_response_m", "minimum_response_fraction",
            "response_scale", "maximum_no_response", "maximum_recoveries", "capture_timeout_s", "capture_window_s",
            "rollback_response_wait_s", "rollback_response_max_samples",
            "rollback_minimum_distance_m", "rollback_response_floor_m",
            "near_target_px", "near_target_max_step_m", "near_target_max_scale",
            "prealignment_tolerance_px", "tolerance_px", "align_width_m", "grip_width_m",
            "descent_m", "lift_m", "maximum_steps", "final_steps", "maximum_step_m",
            "fine_error_px", "fine_step_m", "final_maximum_step_m", "final_travel_m",
            "maximum_travel_m", "start_error_px", "speed_percent",
            "descent_speed_percent", "lift_speed_percent", "timeout_s", "live_preview",
            "tracking_startup_timeout_s", "tracking_warmup_frames",
            "tracking_high_above_approach_m", "high_speed_percent", "approach_speed_percent"}:
        raise ValueError("Unknown grasp setting")
    g = settings["grasp"]
    target = finite_vector(g["setpoint_px"], 2, "source pixel setpoint")
    if np.any(target < 0) or target[0] >= 640 or target[1] >= 480:
        raise ValueError("Source setpoint is outside 640x480")
    validate_control_options(g)
    window = g.get("capture_window_s", .8)
    if not np.isfinite(window) or not .2 <= window <= 2.:
        raise ValueError("Invalid grasp stationary capture window")
    if not np.array_equal(g["pixel_to_base_axes"], [[0, -1], [-1, 0]]):
        raise ValueError("Grasp PD must use box2 directions: X=-v, Y=-u")
    if not g["minimum_step_m"] <= min(g["fine_step_m"], g["final_maximum_step_m"]):
        raise ValueError("Grasp minimum step exceeds the fine-stage cap")
    for key in ("prealignment_tolerance_px", "tolerance_px", "descent_m", "lift_m",
                "maximum_step_m", "fine_step_m", "fine_error_px", "final_maximum_step_m",
                "final_travel_m", "maximum_travel_m", "start_error_px", "timeout_s",
                "tracking_startup_timeout_s", "tracking_high_above_approach_m", "capture_timeout_s"):
        if not np.isfinite(g[key]) or g[key] <= 0:
            raise ValueError(f"Invalid positive grasp.{key}")
    for key, maximum in (("maximum_steps", 1000), ("final_steps", 1000),
                         ("speed_percent", 100), ("descent_speed_percent", 100),
                         ("lift_speed_percent", 100), ("tracking_warmup_frames", 1000),
                         ("high_speed_percent", 100), ("approach_speed_percent", 100)):
        if type(g[key]) is not int or not 1 <= g[key] <= maximum:
            raise ValueError(f"Invalid integer grasp.{key}")
    widths = [settings["gripper_width_m"], g["align_width_m"], g["grip_width_m"]]
    valid_widths = (0 < widths[2] <= widths[1] <= .07 and 0 < widths[0] <= .07
                    if "tracking_preopen_width_m" in settings else 0 < widths[2] <= widths[1] < widths[0] <= .07)
    if not np.isfinite(widths).all() or not valid_widths:
        raise ValueError("Grasp widths must decrease within 0..70 mm")
    z = settings["target_flange_z_m"]
    if not z < z + g["tracking_high_above_approach_m"] < .6:
        raise ValueError("Grasp tracking high pose must be above alignment and below 0.6 m")
    if (not np.isfinite(z) or not 0 < g["descent_m"] < z
            or settings["transit_flange_z_m"] < z):
        raise ValueError("Invalid flange alignment/descent/transit heights")
    if g["tolerance_px"] > g["prealignment_tolerance_px"]:
        raise ValueError("Fine alignment tolerance exceeds prealignment")
    if settings.get("placement_demo", {}).get("enabled") or settings.get("servo", {}).get("enabled"):
        raise ValueError("Placement must be disabled in the grasp-only workflow")


class GraspEvidence:
    """Keep per-frame numeric evidence plus sampled raw RGB, edges and overlays."""

    def __init__(self, output, settings, notify=lambda **values: None):
        self.output, self.settings, self.notify = Path(output), settings, notify
        self.lock = threading.Lock()
        self.count = 0
        self.stream = (self.output / "tracking.jsonl").open("x")

    def save(self, frame, diagnostics, name):
        directory = self.output / "vision" / name
        directory.mkdir(parents=True, exist_ok=False)
        image = draw_measurement(frame, diagnostics, self.settings["grasp"]["setpoint_px"])
        for filename, pixels in (("raw.png", frame.color), ("overlay.png", image),
                                 ("pale.png", diagnostics.get("pale_mask")),
                                 ("edges.png", diagnostics.get("edges"))):
            if pixels is not None and not cv2.imwrite(str(directory / filename), pixels):
                raise OSError(f"Failed to save {filename}")
        atomic_json(directory / "measurement.json", {
            "frame_number": frame.number, "captured_at": frame.captured_at,
            "camera_serial": frame.serial, "raw_image": file_reference(directory / "raw.png"),
            **{key: value for key, value in diagnostics.items() if key not in {"pale_mask", "edges"}}})
        return file_reference(directory / "overlay.png")

    def record(self, frame, center):
        with self.lock:
            self.count += 1
            self.stream.write(dumps({
                "frame_number": frame.number, "captured_at": frame.captured_at,
                "center_px": center.center_px, "source": center.source,
                "confidence": center.confidence,
                **{key: value for key, value in center.diagnostics.items()
                   if key not in {"pale_mask", "edges", "inlier_points_px"}}}) + "\n")
            self.stream.flush()
            if self.count == 1 or self.count % self.settings["detector"]["save_every_frames"] == 0:
                self.save(frame, center.diagnostics, f"tracking_{self.count:06d}")
        self.notify(phase="measured mouth rim; tracking stopped"
                    if center.diagnostics.get("tracking", {}).get("backend") == "disabled_after_rim_handoff"
                    else "LK tracking only" if center.source == "lk_prediction"
                    else "tracking only" if center.source.endswith("_prediction")
                    else "TAPIR + measured mouth rim", measured_frame=frame,
                    measured_diagnostics=center.diagnostics)

    def close(self):
        self.stream.close()

    def record_occlusion(self, frame, diagnostics):
        """Save the blocked frame without publishing a fabricated control centre."""
        with self.lock:
            self.count += 1
            self.stream.write(dumps({"frame_number": frame.number, "captured_at": frame.captured_at,
                                     "source": "tapir_occluded", "center_px": None,
                                     **{key: value for key, value in diagnostics.items()
                                        if key not in {"pale_mask", "edges", "inlier_points_px"}}})+"\n")
            self.stream.flush()
            if self.count % self.settings["detector"]["save_every_frames"] == 0:
                self.save(frame, diagnostics, f"occluded_{self.count:06d}")
        self.notify(phase="occluded / jaw gear recovery", measured_frame=frame, measured_diagnostics=diagnostics)


def plan_pick(transport, snapshot, grasp):
    """Precheck vertical MoveL descent and clearance lift before gripping."""
    from ..transport.kinematics import vertical_pose
    down = vertical_pose(snapshot.tcp_pose)
    down[2] -= grasp["descent_m"]
    poses, joints = transport.ik.path(snapshot.tcp_pose, down, snapshot.joint_rad)
    up = down.copy()
    up[2] += grasp["lift_m"]
    lift_poses, lift_joints = transport.ik.path(down, up, joints[-1])
    return json_value({"command_reference": "piper_flange", "collision_certified": False,
                       "descent_target": down, "lift_target": up,
                       "descent": {"start_tcp": snapshot.tcp_pose, "tcp_path": poses,
                                   "joint_path": joints, "keep_vertical": True, "motion": "movel"},
                       "lift": {"start_tcp": down, "tcp_path": lift_poses,
                                "joint_path": lift_joints, "keep_vertical": True, "motion": "movel"}})


def top_tracking_seed(config, frame, point, pitch):
    """Build the same 17-point query pattern for a paired top-projection image."""
    from ..grasp.tapir_driver import build_tube_query_points
    center = prediction_center(frame, point, pitch, seed_rack_z_m=.015)
    points = build_tube_query_points(center.center_px, center.radius_px, frame.color.shape,
                                    config["tracking"]["query_ring_points"])
    center.diagnostics.update(query_points={"points_px": points.tolist(), "status": "seed"},
                              seed_pose_method="dual_aruco", seed_pose_marker_ids=[4, 3])
    return center


def align(config, settings, devices, stream, transport, evidence, output, *, motion=None):
    """Two jaw widths, stationary rim PD, actual-response recovery and fixed Z/RPY."""
    validate_settings(settings)
    g = settings["grasp"]
    initial = devices.snapshot().tcp_pose.copy()
    controller = PDController(g)
    response = ResponseManager(g, controller)
    owned_motion = motion is None
    motion = motion or GraspServoMotion(config, settings, devices, stream, transport, initial)
    started, total, travel, last_number = time.monotonic(), 0, 0., None
    history = []
    result_path = Path(output) / "servo_report.json"
    result = {"kind": "grasp_pd_servo", "status": "running", "history": history,
              "arrival_required_per_step": False, "options": g,
              "reference_status": g["reference_status"], "started_monotonic_s": started}
    notify = getattr(devices, "on_status", None) or (lambda **values: None)

    def check_budget():
        devices.check()
        if time.monotonic() - started >= g["timeout_s"]:
            raise TaskError("servo", "grasp_servo_timeout", "Grasp XY budget expired")

    try:
        for stage, width, tolerance, budget in (
                ("prealign", settings["gripper_width_m"], g["prealignment_tolerance_px"], g["maximum_steps"]),
                ("fine", g["align_width_m"], g["tolerance_px"], g["final_steps"])):
            check_budget()
            logger.debug(f"[grasp-servo] {stage}: jaws={width*1000:g}mm; "
                  f"target_error<={tolerance:g}px x{g['consecutive_aligned']}")
            if stage == "fine" and stream is not None:
                # The first alignment must finish before the owner allows jaw
                # motion. Drain in-flight vision before narrowing the fingers.
                logger.debug("[grasp-servo] first alignment complete; pause vision, narrow to 13mm, settle")
                with stream.pause_measurements(timeout_s=g["capture_timeout_s"]):
                    devices.arm.move_gripper(width, settings["gripper_force_n"],
                                             tolerance_m=settings["gripper_tolerance_m"])
                    devices.arm.driver.wait_for_tcp_still(
                        timeout_s=g["capture_timeout_s"], stable_duration_s=.3)
                logger.debug("[grasp-servo] resume vision; acquire a new image for second alignment")
            else:
                devices.arm.move_gripper(width, settings["gripper_force_n"],
                                         tolerance_m=settings["gripper_tolerance_m"])
            response.reset()
            measured_after, stage_travel, stage_steps, aligned, iteration = time.monotonic(), 0., 0, 0, 0
            while True:
                check_budget()
                notify(phase=f"grasp {stage}: settle and measure", index=iteration)
                observation = motion.measure(
                    after=last_number, captured_after=measured_after,
                    timeout_s=min(g["capture_timeout_s"], g["timeout_s"] - (time.monotonic() - started)))
                check_budget()
                frame, center = observation["frame"], observation["center"]
                if (center.source != "pale_rim_ransac" or center.frame_number != frame.number
                        or center.captured_at != frame.captured_at):
                    raise TaskError("servo", "grasp_measurement_invalid", "Grasp PD requires the paired measured mouth rim")
                if ((last_number is not None and frame.number <= last_number)
                        or frame.captured_at < measured_after):
                    raise TaskError("servo", "grasp_measurement_stale", "Grasp PD received a stale/regressing rim frame")
                last_number = frame.number
                error = center.center_px - np.asarray(g["setpoint_px"])
                norm = float(np.linalg.norm(error))
                pose = finite_vector(observation["pose"], 6, "stationary grasp flange")
                expected = pose.copy()
                expected[2:] = initial[2:]
                devices.verify_pose(expected, width)
                if np.linalg.norm(pose[:2] - initial[:2]) > g["maximum_travel_m"]:
                    raise TaskError("servo", "grasp_travel_exceeded", "Actual grasp XY left the allowed envelope")
                row = {"stage": stage, "iteration": iteration, "frame_number": frame.number,
                       "captured_at": frame.captured_at, "error_px": error, "norm_px": norm,
                       "center_px": center.center_px, "measurement_source": center.source,
                       "actual_flange_pose": pose, "paired_feedback": observation["paired_feedback"]}
                history.append(row)
                rollback = response.observe(pose, norm, row)
                logger.debug("[grasp-servo] %s step=%d error_px=%s norm_px=%.3f response=%s",
                             stage, iteration, np.round(error, 3).tolist(), norm, row.get("response"))
                if response.waiting:
                    aligned = 0
                    row.update(action="wait_rollback_response", command_sent=False,
                               consecutive_aligned=0)
                    logger.debug(f"[grasp-servo] {stage}: waiting rollback response; "
                          f"sample={row['response']['wait_samples']}; no new command")
                    measured_after = time.monotonic()
                    atomic_json(result_path, result)
                    iteration += 1
                    continue
                if response.remeasure:
                    aligned = 0
                    row.update(action="remeasure_after_small_rollback", command_sent=False,
                               consecutive_aligned=0)
                    measured_after = time.monotonic()
                    atomic_json(result_path, result)
                    iteration += 1
                    continue
                response.prepare_step(error, row)
                aligned = aligned + 1 if norm <= tolerance else 0
                row.update(consecutive_aligned=aligned, response_scale=response.scale,
                           consecutive_no_response=response.no_response)
                notify(phase=f"grasp {stage}: measured", error_uv=np.round(error, 2).tolist(),
                       midpoint_uv=center.center_px.tolist(), consecutive_aligned=aligned)
                if aligned >= g["consecutive_aligned"]:
                    row.update(aligned=True, action="aligned")
                    overlay = evidence.save(frame, center.diagnostics, f"{stage}_aligned")
                    atomic_json(result_path, result)
                    break
                if aligned:
                    row["action"] = "confirm_alignment"
                    measured_after = time.monotonic()
                    atomic_json(result_path, result)
                    iteration += 1
                    continue
                if iteration == 0 and norm > g["start_error_px"]:
                    raise TaskError("servo", "start_error_exceeded", "Mouth is outside the servo acquisition budget")
                if stage_steps >= budget or total >= g["maximum_steps"]:
                    raise TaskError("servo", "grasp_servo_budget_exhausted", "Mouth XY did not converge")
                maximum = g["fine_step_m"] if norm <= g["fine_error_px"] else g["maximum_step_m"]
                maximum = min(maximum, g["maximum_step_m"],
                              g["final_maximum_step_m"] if stage == "fine" else g["maximum_step_m"])
                if np.max(np.abs(error)) <= g.get("near_target_px", -1):
                    maximum = min(maximum, g["near_target_max_step_m"])
                action = "rollback" if rollback is not None else "pd"
                if rollback is not None:
                    delta = rollback[:2] - pose[:2]
                else:
                    delta = controller.step(error, frame.captured_at, scale=response.scale)
                    if np.linalg.norm(delta) < 1e-12:
                        controller.reset()
                        delta = controller.step(error, frame.captured_at, scale=response.scale)
                        row["derivative_reset"] = True
                length = float(np.linalg.norm(delta))
                if length > maximum:
                    delta *= maximum / length
                length = float(np.linalg.norm(delta))
                if travel + length > g["maximum_travel_m"] or (
                        stage == "fine" and stage_travel + length > g["final_travel_m"]):
                    raise TaskError("servo", "grasp_travel_exceeded", "Grasp XY travel budget exceeded")
                target = initial.copy()
                target[:2] = pose[:2] + delta
                if np.linalg.norm(target[:2] - initial[:2]) > g["maximum_travel_m"]:
                    raise TaskError("servo", "grasp_travel_exceeded", "Grasp XY target left the allowed envelope")
                row.update(action=action, delta_xy_m=delta, command_flange_pose=target,
                           maximum_step_m=maximum, command_sent=False, arrival_verified=False)
                check_budget()
                notify(phase=f"grasp {stage}: {action}", delta_mm=np.round(delta * 1000, 3).tolist(),
                       no_response=response.no_response)
                row["ik_motion"] = motion.send(target, maximum_step_m=maximum, width=width)
                row["command_sent"] = True
                response.sent(pose, target, norm, action)
                travel += length
                stage_travel += length
                total += 1
                stage_steps += 1
                measured_after = time.monotonic()
                atomic_json(result_path, result)
                iteration += 1
        result.update(status="aligned", target_overlay=overlay, actual=json_value(devices.snapshot()))
        return result
    except (Exception, KeyboardInterrupt) as error:
        result.update(status="failed", error=str(error))
        raise
    finally:
        result.update(steps=total, travel_m=travel, recoveries=response.recoveries,
                      consecutive_no_response=response.no_response, ended_monotonic_s=time.monotonic())
        try:
            if owned_motion:
                motion.close()
        finally:
            atomic_json(result_path, result)


def run(config, settings, slot, output, *, replay_observation=None, devices_factory=None,
        tracker_factory=None, observe_only=False, align_only=False, tracking_only=False,
        project_only=False):
    """Stop after lift (or explicit alignment-only), with no placement/release/retry."""
    slot = slot.upper()
    slot_indices(slot)
    tracked_approach = not (observe_only or project_only)
    if tracked_approach:
        settings = deepcopy(settings)
        settings["source_projection_z_m"] = .015
        settings["tracking_seed_pose_method"] = "dual_aruco"
        settings["tracking_preopen_width_m"] = settings["gripper_width_m"]
        if tracking_only:
            settings["gripper_width_m"] = settings["tracking_jaw_switch"]["final_width_m"]
        else:
            settings["tracking_jaw_switch"]["final_width_m"] = settings["gripper_width_m"]
    if project_only:
        settings = deepcopy(settings)
        settings["target_flange_rpy_rad"] = list(settings["projection_flange_rpy_rad"])
        settings["source_rpy_source"] = "observation_settings.target_flange_rpy_rad (placement orientation)"
        settings["source_pose_method"] = "left_aruco"
        settings["source_projection_z_m"] = .015
    validate_settings(settings)
    if sum(map(bool, (observe_only, align_only, tracking_only, project_only))) > 1:
        raise ValueError("Observe, align and tracking-only modes are mutually exclusive")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "grasp_only_run", "schema_version": 1, "box_id": 1, "slot": slot,
              "operation": "project_only" if project_only else "tracking_only" if tracking_only else "observe_only" if observe_only else "align_only" if align_only else "grasp_only",
              "mode": "replay" if replay_observation is not None else "execute",
              "status": "running", "phase": "preflight", "output": str(output),
              "hardware_operated": False, "settings": settings, "cleanup": [],
              "physical_outcome": "unverified", "placement_executed": False,
              "created_at_utc": datetime.now(timezone.utc).isoformat()}
    devices = stream = evidence = jaw_switch = None
    estimator = RimCenter(settings["detector"])

    def phase(name):
        report["phase"] = name
        if devices is not None:
            devices.check()
        atomic_json(output / "run_report.json", report)
        number = {"move_to_observation": 5, "tracking_startup": 6,
                  "rim_xy_alignment": 7, "vertical_descent": 8}.get(name)
        if number is not None:
            log_phase(logger, number)
        logger.debug(f"[grasp] {name}")
        if devices is not None and devices.on_status is not None:
            devices.on_status(phase=name)

    try:
        phase("preflight")
        if replay_observation is None and not (observe_only or project_only or tracking_only):
            from ..transport.eaik_servo import preflight as eaik_preflight
            report["xy_servo"] = eaik_preflight()
        if tracked_approach:
            options = settings["tracking_jaw_switch"]
            logger.debug(f"[tracking-width] after PnP open={settings['tracking_preopen_width_m']*1000:g}mm; "
                  f"final={options['final_width_m']*1000:g}mm; "
                  "tracking backend is reported at startup")
        if project_only:
            logger.debug(f"[projection-pose] placement RPY deg={np.degrees(settings['target_flange_rpy_rad']).tolist()}")
            logger.debug("[projection-pose] coarse target and Z=15mm mouth projection use left ArUco ID4 only")
        if (config["camera"]["width"], config["camera"]["height"]) != (640, 480):
            raise ValueError("Source grasp reference requires original 640x480 wrist RGB")
        calibration = json.loads(config.path(settings["handeye_path"]).read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("Hand-eye calibration is not accepted")
        report["config_fingerprint"] = config.fingerprint
        report["handeye"] = file_reference(config.path(settings["handeye_path"]))
        tracker = None
        if replay_observation is None:
            if not observe_only and not project_only:
                if tracker_factory is None:
                    from ..grasp.v16_tracking import V16Tracker
                    tracker_factory = V16Tracker
                tracker = tracker_factory(config)
            if devices_factory is None:
                from ..hardware.grasp_only import GraspDevices
                devices_factory = GraspDevices
            devices = devices_factory(config, settings)
            report["hardware_operated"] = True
            devices.open(calibration)
            guard = devices.monitor()
        else:
            from contextlib import nullcontext
            guard = nullcontext()
        evidence = GraspEvidence(output, settings,
                                 (getattr(devices, "on_status", None) or (lambda **v: None)))
        with guard:
            if devices is not None:
                phase("move_to_observation")
                devices.move_to_observation()
                phase("capture_observation")
                observation = output / "observation"
                devices.capture(observation)
            else:
                observation = Path(replay_observation)
            phase("dual_occupancy_and_source_localization")
            processed = perceive_source(config, settings, observation, output, slot)
            for key in ("occupancy", "target", "rack_pose", "slot_projection_pose"):
                report[key] = processed[key]
            if project_only:
                phase("initial_projected_source")
                center = prediction_center(processed["frame"], processed["hint"], processed["pitch_px"])
            elif tracked_approach:
                phase("initial_mouth_top_projection_seed")
                center = top_tracking_seed(config, processed["frame"], processed["hint"], processed["pitch_px"])
                if "occupancy_hint_px" in processed:
                    if not np.allclose(center.center_px, processed["occupancy_hint_px"], atol=1e-7, rtol=0):
                        center.diagnostics["reference_projection_px"] = processed["occupancy_hint_px"]
                        center.diagnostics["reference_projection_source"] = "dual_ID4_ID3"
                report["tracking_seed"] = {"plane": "mouth", "rack_z_m": .015,
                                           "center_px": center.center_px,
                                           "frame_number": processed["frame"].number,
                                           "source": center.source, "pose_method": "dual_aruco",
                                           "pose_marker_ids": [4, 3]}
                logger.debug(f"[tracking-seed] joint ID4+ID3 tube top rack_Z=15mm pixel={center.center_px.tolist()}")
            else:
                phase("initial_mouth_rim")
                center = estimator.estimate(processed["frame"], processed["hint"], processed["pitch_px"])
            report["target_overlay"] = evidence.save(processed["frame"], center.diagnostics, "observation")
            if not observe_only:
                phase("plan_coarse_approach")
                current = devices.snapshot() if devices is not None else replay_start(config, processed["pose_record"])
                plan = plan_approach(config, settings, current, processed["target"])
                atomic_json(output / "approach_plan.json", plan)
                if devices is not None:
                    if project_only:
                        phase("coarse_approach_without_tracking")
                        devices.approach(plan)
                        phase("verify_coarse_arrival")
                        report["arrival"] = devices.verify_arrival(processed["target"])
                        phase("capture_current_flange_and_image")
                        paired = devices.capture_projection_pair(output / "current_view")
                        prior = json.loads((output / "source_prior.json").read_text())
                        projection, frame, diagnostics = project_source(
                            config, settings, prior, paired, output / "mouth_projection")
                        report["mouth_projection"] = projection
                        report["target_overlay"] = file_reference(output / "mouth_projection/overlay.png")
                        report["final_feedback"] = json_value(devices.snapshot())
                        report["final_hold"] = devices.hold()
                        report["status"] = "completed"
                        phase("finished")
                        if devices.on_status is not None:
                            devices.on_status(phase="projected_mouth_review", measured_frame=frame,
                                              measured_diagnostics=diagnostics)
                        logger.debug(f"[mouth-projection] rack_Z=15mm status={projection['status']} pixel={json_value(projection['pixel_uv'])}")
                        return report
                    tracking_frame = processed["frame"]
                    if tracked_approach:
                        phase("open_gripper_after_pnp")
                        tracking_width = settings["tracking_preopen_width_m"]
                        devices.arm.move_gripper(tracking_width, settings["gripper_force_n"],
                                                 tolerance_m=settings["gripper_tolerance_m"])
                        devices.verify_pose(current.tcp_pose, tracking_width)
                        phase("capture_tracking_seed_after_open")
                        paired = devices.capture_projection_pair(output / "tracking_seed_view")
                        prior = json.loads((output / "source_prior.json").read_text())
                        projection, tracking_frame, _ = project_source(
                            config, settings, prior, paired, output / "tracking_seed_projection")
                        if projection["status"] != "in_frame":
                            raise TaskError("recognition", "tracking_seed_out_of_frame",
                                            "Tube-top seed outside the post-opening image")
                        center = top_tracking_seed(config, tracking_frame, projection["pixel_uv"], processed["pitch_px"])
                        report["tracking_seed"].update(
                            center_px=center.center_px, frame_number=tracking_frame.number,
                            captured_at=tracking_frame.captured_at, gripper_width_m=tracking_width,
                            initialized_after_open=True, paired_frame=file_reference(paired))
                        report["target_overlay"] = evidence.save(tracking_frame, center.diagnostics, "tracking_seed_open")
                        logger.debug(f"[tracking-seed] jaws={tracking_width*1000:g}mm fresh frame={tracking_frame.number} "
                              f"pixel={center.center_px.tolist()}")
                        control_factory = getattr(tracker, "jaw_control", JawSwitch)
                        jaw_switch = control_factory(devices, settings["tracking_jaw_switch"])
                        jaw_switch.width = tracking_width
                        jaw_switch.gear = "open"
                        devices.jaw_switch = jaw_switch
                        jaw_switch.enable()
                    phase("tracking_startup")
                    if hasattr(tracker, "bind_source"):
                        tracker.bind_source(processed, output)
                        report["tracking_backend"] = tracker.backend
                    stream = RimStream(devices, tracker, estimator, processed["pitch_px"],
                                       config["tracking"]["result_timeout_s"], evidence.record,
                                       startup_timeout_s=settings["grasp"]["tracking_startup_timeout_s"],
                                       warmup_frames=settings["grasp"]["tracking_warmup_frames"],
                                       tapir_only=True, jaw_switch=(None if hasattr(tracker, "jaw_control") else jaw_switch),
                                       record_occlusion=evidence.record_occlusion,
                                       recovery_output=output)
                    try:
                        stream.start(tracking_frame, center)
                        if jaw_switch is None:
                            stream.wait_ready()
                        else:
                            stream.wait_ready(service=jaw_switch.service)
                        logger.debug(f"[tracking-startup] ready; fresh {getattr(tracker, 'backend', 'TAPIR')} prediction received")
                    finally:
                        report["tracking_startup"] = stream.startup_status()
                        atomic_json(output / "run_report.json", report)
                    devices.vision_check = stream.check
                    if jaw_switch is not None:
                        jaw_switch.enable()
                    phase("coarse_approach_with_tracking")
                    devices.approach(plan)
                    if jaw_switch is not None:
                        devices.jaw_switch = None  # Final-width priority over a pending toggle.
                        phase("set_final_gripper_width")
                        jaw_switch.finalize()
                        devices.jaw_switch = jaw_switch
                    phase("verify_coarse_arrival")
                    report["arrival"] = devices.verify_arrival(processed["target"])
                    if hasattr(tracker, "validate_arrival"):
                        tracker.validate_arrival()
                    if tracking_only:
                        phase("tracking_only_complete")
                        report["final_hold"] = devices.hold()
                        frame, tracked = stream.get(captured_after=time.monotonic())
                        devices.vision_check = None
                        stream.close()
                        stream = None
                        report["target_overlay"] = evidence.save(frame, tracked.diagnostics, "tracking_final")
                        report["final_tracking"] = {"frame_number": frame.number,
                                                    "captured_at": frame.captured_at,
                                                    "center_px": tracked.center_px,
                                                    "source": tracked.source,
                                                    "confidence": tracked.confidence}
                        report["final_feedback"] = json_value(devices.snapshot())
                        report["jaw_switch"] = {"state": jaw_switch.state(), "events": jaw_switch.events}
                        report["status"] = "completed"
                        phase("finished")
                        if devices.on_status is not None:
                            devices.on_status(phase="tapir_final_review", measured_frame=frame,
                                              measured_diagnostics=tracked.diagnostics,
                                              final_tracking_review=True)
                        logger.debug(f"[tracking-final] frame={frame.number} centre={tracked.center_px.tolist()} "
                              f"overlay={report['target_overlay'].get('path')}")
                        return report
                    phase("acquire_measured_mouth_after_coarse_arrival")
                    frame, measured = stream.enable_rim_measurements(
                        timeout_s=settings["grasp"]["capture_timeout_s"])
                    devices.jaw_switch = None
                    report["rim_handoff"] = {
                        "frame_number": frame.number, "captured_at": frame.captured_at,
                        "center_px": measured.center_px, "source": measured.source,
                        "confidence": measured.confidence,
                        "gripper_width_m": settings["gripper_width_m"],
                        "target_overlay": evidence.save(frame, measured.diagnostics, "coarse_mouth")}
                    logger.debug(f"[grasp-handoff] measured mouth={measured.center_px.tolist()}; "
                          "jaw recovery retired; starting bounded XY servo")
                    phase("rim_xy_alignment")
                    transport = Transport(devices.arm, config)
                    report["servo"] = align(config, settings, devices, stream, transport, evidence, output)
                    report["target_overlay"] = report["servo"]["target_overlay"]
                    before = devices.snapshot()
                    if not align_only:
                        phase("plan_vertical_pick")
                        pick = plan_pick(transport, before, settings["grasp"])
                        atomic_json(output / "pick_plan.json", pick)
                    stream.check()
                    devices.vision_check = None
                    stream.close()
                    stream = None
                    if not align_only:
                        phase("vertical_descent")
                        devices.check()
                        devices.verify_pose(before.tcp_pose, settings["grasp"]["align_width_m"])
                        transport.execute_prepared(pick["descent"], settings["grasp"]["descent_speed_percent"])
                        devices.verify_pose(pick["descent_target"], settings["grasp"]["align_width_m"])
                        phase("close_gripper")
                        devices.arm.move_gripper(settings["grasp"]["grip_width_m"], settings["gripper_force_n"],
                                                 grasp=True)
                        phase("vertical_lift")
                        devices.check()
                        transport.execute_prepared(pick["lift"], settings["grasp"]["lift_speed_percent"])
                        final = devices.verify_pose(pick["lift_target"])
                        report["final_feedback"] = json_value(final)
                        phase("hold_after_lift")
                        report["final_hold"] = devices.hold()
                    else:
                        report["final_feedback"] = json_value(before)
            report["status"] = "replay_completed" if devices is None else "completed"
            phase("finished")
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, (ExecutionCancelled, KeyboardInterrupt)) else "failed"
        report["error"] = failure_dict(error, report["phase"])
    finally:
        if jaw_switch is not None:
            report["jaw_switch"] = {"state": jaw_switch.state(), "events": jaw_switch.events}
        if devices is not None:
            devices.jaw_switch = None
            devices.vision_check = None
            # Hold immediately on failure; never wait on vision/disk shutdown
            # while an SDK target may still be active.
            if report["status"] not in {"completed", "replay_completed"}:
                try:
                    report["failure_hold"] = devices.hold()
                except (Exception, KeyboardInterrupt) as error:
                    report["failure_hold"] = {"requested": False, "error": str(error)}
        if stream is not None:
            try:
                stream.close()
            except (Exception, KeyboardInterrupt) as error:
                report["cleanup"].append({"resource": "vision", "error": str(error)})
        if report["status"] not in {"completed", "replay_completed"}:
            if evidence is not None and estimator.last_diagnostics is not None:
                try:
                    frame, diagnostics = estimator.last_diagnostics
                    report["failure_overlay"] = evidence.save(frame, diagnostics, "failure")
                    if devices is not None and devices.on_status is not None:
                        devices.on_status(phase="tracking_failure_review", measured_frame=frame,
                                          measured_diagnostics=diagnostics, tracking_failure_review=True)
                except (Exception, KeyboardInterrupt) as error:
                    report["cleanup"].append({"resource": "failure_evidence", "error": str(error)})
        if devices is not None:
            try:
                report["cleanup"].extend(devices.close())
            except (Exception, KeyboardInterrupt) as error:
                report["cleanup"].append({"resource": "devices", "error": str(error)})
        if evidence is not None:
            try:
                evidence.close()
            except Exception as error:
                report["cleanup"].append({"resource": "evidence", "error": str(error)})
        if report["cleanup"] and report["status"] == "completed":
            report["status"] = "cleanup_failed"
        report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "run_report.json", report)
    return report
