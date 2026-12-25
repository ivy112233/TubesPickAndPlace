"""Independent single-marker grasp observation and coarse reprojection test."""

from datetime import datetime
import json
from pathlib import Path
import time
from typing import Callable
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.rack_pose import save_pose_estimate, solve_single_rack_pose
from tube_sorting.common.calibration.camera.records import camera_signature, checked_reference, file_reference, stationary_pair
from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance, rigid, transform_points
from tube_sorting.common.hardware.handeye_capture import read_feedback
from tube_sorting.common.vision.observation.geometry import RackGeometry
from tube_sorting.common.vision.observation.inputs import normalize_camera
from tube_sorting.common.vision.observation.service import ArucoLocator
from tube_sorting.common.vision.observation.source_reprojection import project_source
from tube_sorting.common.vision.observation.target_projection import FRAMES
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.slot_approach_common import camera_contract, plan_approach, replay_start, target_from_slot
from tube_sorting.common.workflow.types import finite_vector, slot_indices

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def arm_identity(config: Config) -> dict:
    """Bind saved records to the configured model, firmware and CAN interface."""
    return {key: config["arm"][key] for key in ("model", "firmware", "channel")}


def capture_observation_pose(
    config: Config, destination: Path, *, timeout_s: float = 8., observation_index: int = 1,
) -> dict:
    """Save current stationary feedback without enabling or commanding hardware."""
    from tube_sorting.common.hardware.ownership import DeviceLease
    from tube_sorting.common.hardware.piper_driver import PiperHardware

    if type(observation_index) is not int or observation_index not in (1, 2):
        raise ValueError("Observation index must be 1 or 2")
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Observation already exists: {destination}")
    if arm_identity(config)["model"] != "piper_x" or config["arm"]["firmware"] != "v189":
        raise ValueError("This test requires Piper X / v189")
    with_lease = DeviceLease(config)
    driver = None
    try:
        driver = PiperHardware(config["arm"]["channel"], with_gripper=True)
        driver.connect()
        rows = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                row = read_feedback(driver.robot)
            except ValueError:
                if rows:
                    raise
                row = None  # SDK initializes feedback before the first CAN frame.
            if row is not None and (not rows or all(row[key] > rows[-1][key] for key in (
                    "joint_source_timestamp_s", "flange_source_timestamp_s"))):
                grip = driver.gripper.get_gripper_status()
                status = driver.robot.get_arm_status()
                if (grip is not None and status is not None
                        and -.02 <= time.time() - float(grip.timestamp) <= .25
                        and -.02 <= time.time() - float(status.timestamp) <= .25
                        and int(status.msg.arm_status) == 0 and int(status.msg.err_code) == 0):
                    row["gripper_width_m"] = float(grip.msg.value)
                    row["ctrl_mode"] = int(status.msg.ctrl_mode)
                    rows.append(row)
            if len(rows) >= 8 and rows[-1]["host_monotonic_s"] - rows[0]["host_monotonic_s"] >= .8:
                midpoint = (rows[0]["host_monotonic_s"] + rows[-1]["host_monotonic_s"]) / 2
                transform, quality = stationary_pair(rows, midpoint)
                selected = min(rows, key=lambda item: abs(item["host_monotonic_s"] - midpoint))
                record = {
                    "schema_version": 1, "kind": f"grasp_observation_{observation_index}",
                    "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                    "mode": "read_only_feedback", "arm": arm_identity(config),
                    "camera_serial": str(config["camera"]["serial"]),
                    "joint_order": [f"joint{i}" for i in range(1, 7)],
                    "joint_rad": selected["joint_rad"],
                    "flange_pose_m_rad": selected["flange_pose_m_rad"],
                    "gripper_width_m": selected["gripper_width_m"],
                    "T_base_flange": transform, "feedback": rows,
                    "feedback_reference_monotonic_s": midpoint,
                    "quality": quality, "image_acquired": False,
                    "global_observation": config["survey_seed"],
                    "command_reference": "piper_flange; SDK TCP offset zero",
                }
                validate_observation_pose(config, record, observation_index=observation_index)
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive creation: never silently replace a taught observation.
                from tube_sorting.common.recording.storage import dumps
                with destination.open("x") as stream:
                    stream.write(dumps(record) + "\n")
                return record
            time.sleep(.025)
        raise ValueError("No fresh, healthy stationary pose within capture timeout")
    finally:
        try:
            if driver is not None:
                driver.disconnect()
        finally:
            with_lease.close()


def validate_observation_pose(config: Config, record: dict, *, observation_index: int = 1) -> dict:
    """Recheck recorded feedback and joint limits before allocating actuators."""
    if (record.get("schema_version") != 1 or record.get("kind") != f"grasp_observation_{observation_index}"
            or record.get("arm") != arm_identity(config)
            or record.get("camera_serial") != str(config["camera"]["serial"])
            or record.get("joint_order") != [f"joint{i}" for i in range(1, 7)]):
        raise ValueError("Grasp observation identity does not match this profile")
    q = finite_vector(record["joint_rad"], 6, "observation joints")
    limits = np.asarray(config["arm"]["joint_limits_rad"])
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("Observation joints exceed configured limits")
    width = record["gripper_width_m"]
    # Preserve raw telemetry: this AGX reports ~73.9 mm when fully open.
    # This field is evidence, never a gripper command (commands remain <=70 mm).
    if not np.isfinite(width) or width < 0:
        raise ValueError("Invalid saved observation gripper width")
    transform, _ = stationary_pair(record["feedback"], record["feedback_reference_monotonic_s"])
    if (not np.allclose(transform, record["T_base_flange"], atol=1e-8)
            or not np.allclose(transform, from_pose(record["flange_pose_m_rad"]), atol=1e-8)):
        raise ValueError("Saved observation pose differs from stationary feedback")
    selected = min(record["feedback"], key=lambda item: abs(
        item["host_monotonic_s"] - record["feedback_reference_monotonic_s"]))
    if not np.allclose(q, selected["joint_rad"], atol=1e-10):
        raise ValueError("Saved observation joints differ from feedback")
    return record


def load_settings(config: Config, path: Path) -> dict:
    """Keep experimental motion and marker settings independent of placement."""
    import yaml
    settings = yaml.safe_load(Path(path).read_text())
    if settings.get("schema_version") != 1:
        raise ValueError("Expected grasp observation test settings schema 1")
    settings["target_flange_rpy_rad"] = list(config["rack_teaching"]["boxes"]["1"]["diagonal_rpy"])
    finite_vector(settings["tcp_offset_flange_m"], 3, "physical TCP offset")
    if from_pose([0, 0, 0, *settings["target_flange_rpy_rad"]])[2, 2] > -.98:
        raise ValueError("Grasp approach requires downward jaws")
    for key in ("target_flange_z_m", "transit_flange_z_m", "run_timeout_s",
                "gripper_force_n", "gripper_tolerance_m", "max_reprojection_px"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"Invalid positive setting: {key}")
    if not 0 < settings["target_flange_z_m"] <= settings["transit_flange_z_m"] < .6:
        raise ValueError("Invalid coarse/transit heights")
    if not np.isfinite(settings["gripper_width_m"]) or not 0 <= settings["gripper_width_m"] <= .07:
        raise ValueError("Gripper command must be within 0..70 mm")
    for key in ("speed_percent", "coarse_speed_percent"):
        if type(settings[key]) is not int or not 1 <= settings[key] <= 100:
            raise ValueError(f"Invalid speed percentage: {key}")
    timeout = settings["servo"]["capture_timeout_s"]
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid stationary capture timeout")
    return settings


def load_pair(config: Config, frame_path: Path) -> tuple[dict, np.ndarray, dict, Path, Path]:
    """Recheck the RGB/feedback association instead of trusting saved setpoints."""
    frame_path = Path(frame_path).resolve()
    record = json.loads(frame_path.read_text())
    if (record.get("schema_version") != 1 or record.get("kind") != "slot_projection_frame"
            or record.get("frames") != FRAMES or record.get("arm") != arm_identity(config)):
        raise ValueError("Expected a paired wrist frame from this arm")
    image_path = checked_reference(record["image"], frame_path.parent)
    camera_path = checked_reference(record["camera"], frame_path.parent)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unreadable original wrist RGB")
    camera = normalize_camera(json.loads(camera_path.read_text()), serial=config["camera"]["serial"],
                              image_size=(image.shape[1], image.shape[0]))
    transform, _ = stationary_pair(record["feedback"], record["image_host_monotonic_s"])
    if not np.allclose(transform, rigid(record["T_base_flange"]), atol=1e-8):
        raise ValueError("Paired flange pose disagrees with actual feedback")
    return record, image, camera, image_path, camera_path


def detect_left_pose(image: np.ndarray, camera: dict, geometry: dict, maximum_error: float) -> dict:
    """Require ID4 exactly once; ID3 is neither required nor used in PnP."""
    detector = ArucoLocator(geometry["racks"]["1"]["marker_dictionary"])
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners, ids, _ = cv2.aruco.ArucoDetector(
            detector.dictionary, detector.parameters).detectMarkers(image)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(
            image, detector.dictionary, parameters=detector.parameters)
    matches = [] if ids is None else np.flatnonzero(ids.ravel() == 4)
    if len(matches) != 1:
        raise ValueError(f"Need exactly one visible left ArUco ID4; found {len(matches)}")
    return solve_single_rack_pose(
        {"4": corners[matches[0]].reshape(4, 2)}, camera, geometry, marker_id=4,
        max_reprojection_px=maximum_error)


def localize_tube_top(
    config: Config, settings: dict, frame_path: Path, slot: str, output: Path,
) -> tuple[dict, dict, dict]:
    """Solve four corners and freeze one tube-top point in the base frame."""
    slot_indices(slot)
    output = Path(output)
    record, image, camera, image_path, camera_path = load_pair(config, frame_path)
    geometry_path = config.path(config["observation"]["rack_geometry_path"])
    geometry = json.loads(geometry_path.read_text())
    rack = RackGeometry(geometry["racks"]["1"])
    central = "center_marker_roi" in settings
    grid_z = -.015 if central else 0.
    if (rack.mouth_height_m != .015 or not np.isclose(rack.slots[slot][2], grid_z)
            or not np.isclose(rack.data.get("slot_plane_z_m", 0.), grid_z)):
        raise ValueError("Source grid and mouth heights do not match the selected marker layout")
    calibration_path = config.path(settings["handeye_path"])
    calibration = json.loads(calibration_path.read_text())
    flange_camera = validate_calibration(calibration, camera_contract(config, camera), require_same_target=False)
    if central:
        from tube_sorting.common.calibration.camera.marker import detect_marker_corners, rack_marker
        marker, _ = rack_marker(rack.data, 4)
        roi = settings["center_marker_roi"]
        if roi is None:
            raise ValueError("Central ID4 requires an explicit wrist image ROI")
        corners = detect_marker_corners(image, marker, roi=roi)
        pose = solve_single_rack_pose({"4": corners}, camera, geometry, marker_id=4,
                                      max_reprojection_px=settings["max_reprojection_px"])
        pose["detection_roi_xywh_px"] = list(roi)
        method = "central_aruco"
    else:
        pose = detect_left_pose(image, camera, geometry, settings["max_reprojection_px"])
        method = "left_aruco"
    output.mkdir(parents=True, exist_ok=False)
    pose_path = output / ("central_id4_pnp.json" if central else "left_id4_pnp.json")
    save_pose_estimate(pose_path, pose, image_path, camera_path, geometry_path)
    if central and settings.get("refine_rack"):
        from tube_sorting.common.calibration.camera.rack_pose import refine_center_pose
        pose = refine_center_pose(image, camera, geometry, pose)
        report = pose["refinement"]
        atomic_json(output / "refinement.json", report)
        if report["status"] != "refined" or "1" not in report["supported_boxes"]:
            raise ValueError(f"盒1视觉精定位未通过，停止接近。原因 {report.get('reason', 'box1_support')}")
        pose_path = output / "central_visual_pose.json"
        save_pose_estimate(pose_path, pose, image_path, camera_path, geometry_path)
    base_rack = rigid(record["T_base_flange"]) @ flange_camera @ rigid(pose["T_camera_rack"])
    top_rack = rack.slots[slot].copy()
    top_rack[2] += rack.mouth_height_m
    top_base = transform_points(base_rack, top_rack)
    grid_base = transform_points(base_rack, rack.slots[slot])
    target = target_from_slot(top_base, settings)
    if "refinement" in pose:
        target["refinement"] = pose["refinement"]
    target.update(box_id=1, slot=slot, target_xy_basis="tube_top_center",
                  tube_top_base_xyz_m=top_base, tube_top_rack_xyz_m=top_rack,
                  slot_surface_base_xyz_m=grid_base,
                  tcp_height_above_tube_top_m=target.pop("tcp_height_above_slot_m"),
                  pose_marker_ids=[4], corner_count=4, source_pose_method=method)
    if target["tcp_height_above_tube_top_m"] <= .005:
        raise ValueError("Coarse approach leaves less than 5 mm clearance above the tube top")
    prior = {
        "box_id": 1, "slot": slot, "plane": "mouth", "projection_rack_z_m": float(top_rack[2]),
        "T_base_rack": base_rack, "T_flange_camera": flange_camera,
        "camera_signature": camera_signature(camera), "pose": file_reference(pose_path),
        "source_pose_method": method, "pose_marker_ids": [4],
        "tube_top_base_xyz_m": top_base, "tube_top_rack_xyz_m": top_rack,
        "observation_frame": file_reference(frame_path),
        "geometry": file_reference(geometry_path), "handeye": file_reference(calibration_path),
        "visually_verified": False,
    }
    atomic_json(output / "coarse_target.json", target)
    atomic_json(output / "source_prior.json", prior)
    projection, _, _ = project_source(config, settings, prior, frame_path, output / "observation_projection")
    # A known rack slot may lie outside this
    # view and still have a valid base-frame coarse position. Visibility is
    # required in the actual close view after approach, where we mark the top.
    logger.debug(f"[observation-tube-top] status={projection['status']} "
          f"pixel_uv={projection['pixel_uv']}; continue with ID4 base geometry")
    # Add the decoded corners to the observation evidence, retaining original RGB.
    overlay_path = output / "observation_projection/overlay.png"
    overlay = cv2.imread(str(overlay_path))
    cv2.aruco.drawDetectedMarkers(overlay, [np.asarray(pose["corners_px"]["4"], np.float32).reshape(1, 4, 2)],
                                  np.asarray([[4]], np.int32))
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError("Could not save observation ID4 overlay")
    return target, prior, record


def verify_observation(config: Config, saved: dict, record: dict) -> dict:
    """Verify settled measured XYZ/RPY and all six joints at observation 1."""
    actual = rigid(record["T_base_flange"])
    position, angle = pose_distance(actual, from_pose(saved["flange_pose_m_rad"]))
    q = min(record["feedback"], key=lambda item: abs(
        item["host_monotonic_s"] - record["image_host_monotonic_s"]))["joint_rad"]
    joint_error = float(np.max(np.abs(np.asarray(q) - saved["joint_rad"])))
    if (position > config["arm"]["motion_position_tolerance_m"]
            or angle > config["arm"]["motion_orientation_tolerance_rad"]
            or joint_error > config["arm"]["joint_tolerance_rad"]):
        name = saved.get("kind", "observation")
        raise ValueError(f"{name} arrival verification failed: position={position:.6f} m, "
                         f"orientation={angle:.6f} rad, max_joint={joint_error:.6f} rad")
    return {"position_error_m": position, "orientation_error_rad": angle,
            "maximum_joint_error_rad": joint_error}


def run(
    config: Config, settings: dict, slot: str, observation_path: Path, output: Path, *,
    replay_frames: list[Path] | tuple[Path, Path] | None = None,
    devices_factory: Callable | None = None,
) -> dict:
    """Move to the saved observation, approach, then save actual-pose projection."""
    from contextlib import nullcontext
    from tube_sorting.common.recording.storage import json_value

    slot_indices(slot)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "grasp_observation_1_test", "status": "failed", "box_id": 1, "slot": slot,
              "mode": "execute" if replay_frames is None else "offline_replay",
              "hardware_operated": False, "motion_started": False,
              "settings": settings, "output": str(output),
              "global_observation": config["survey_seed"], "stages": []}
    devices = None

    def phase(name):
        report["stages"].append(name)
        logger.debug(f"[grasp-observation-test] {name}")

    try:
        saved = validate_observation_pose(config, json.loads(Path(observation_path).read_text()))
        report["grasp_observation_1"] = file_reference(observation_path)
        atomic_json(output / "grasp_observation_1.json", saved)
        atomic_json(output / "effective_config.json", config.values)
        calibration_path = config.path(settings["handeye_path"])
        calibration = json.loads(calibration_path.read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("Hand-eye calibration is not accepted")
        report["handeye"] = file_reference(calibration_path)
        if replay_frames is None:
            if devices_factory is None:
                from tube_sorting.common.hardware.grasp_only import GraspDevices
                devices_factory = GraspDevices
            devices = devices_factory(config, settings)
            report["hardware_operated"] = True
            devices.open(calibration)
            guard = devices.monitor()
        else:
            guard = nullcontext()
        with guard:
            if devices is not None:
                phase("move_to_grasp_observation_1")
                report["motion_started"] = True
                devices.arm.move_joint(saved["joint_rad"], settings["speed_percent"])
                phase("capture_grasp_observation_1")
                survey_path = devices.capture_projection_pair(output / "observation")
            else:
                survey_path = Path(replay_frames[0])
            record, _, _, _, _ = load_pair(config, survey_path)
            report["observation_arrival"] = verify_observation(config, saved, record)
            phase("left_id4_four_corner_pnp_and_tube_top_base")
            target, prior, record = localize_tube_top(config, settings, survey_path, slot, output / "localization")
            report["coarse_target"] = json_value(target)
            report["observation_projection"] = file_reference(
                output / "localization/observation_projection/projection.json")
            phase("plan_coarse_approach")
            current = devices.snapshot() if devices is not None else replay_start(config, record)
            plan = plan_approach(config, settings, current, target)
            atomic_json(output / "approach_plan.json", plan)
            if devices is not None:
                phase("move_to_coarse_approach")
                # Generic clearance-height Cartesian planner, with checked continuous IK.
                # Open once to 30 mm and keep it; no tracking, servo or grasp.
                devices.arm.move_gripper(settings["gripper_width_m"], settings["gripper_force_n"],
                                         tolerance_m=settings["gripper_tolerance_m"])
                latest = devices.verify_pose(current.tcp_pose, settings["gripper_width_m"])
                if np.max(np.abs(latest.joint_rad - current.joint_rad)) > config["arm"]["joint_tolerance_rad"]:
                    raise ValueError("Arm moved after coarse path planning")
                from tube_sorting.common.motion.service import Transport
                transport = Transport(devices.arm, config)
                for segment in plan["segments"]:
                    devices.check()
                    transport.execute_prepared(segment, settings["coarse_speed_percent"],
                                               timeout_s=config["arm"]["joint_timeout_s"])
                report["arrival"] = devices.verify_arrival(target)
                phase("capture_settled_actual_flange_and_rgb")
                current_path = devices.capture_projection_pair(output / "current_view")
            else:
                current_path = Path(replay_frames[1])
            # Recheck immutable geometry/calibration before transferring the saved point.
            checked_reference(prior["geometry"], output)
            checked_reference(prior["handeye"], output)
            phase("project_saved_tube_top_with_actual_feedback")
            projection, _, _ = project_source(config, settings, prior, current_path, output / "tube_top_projection")
            if not np.allclose(projection["base_xyz_m"], prior["tube_top_base_xyz_m"], atol=1e-10):
                raise ValueError("Tube-top base point changed after coarse motion")
            report["projection"] = projection
            report["overlay"] = file_reference(output / "tube_top_projection/overlay.png")
            if projection["status"] != "in_frame":
                raise ValueError(f"Tube top cannot be marked: {projection['status']}")
            if devices is not None:
                report["final_feedback"] = json_value(devices.snapshot())
                report["final_hold"] = devices.hold()
            report["status"] = "completed" if devices is not None else "replay_completed"
            phase("finished_hold_at_coarse_position" if devices is not None else "finished_offline_replay")
    except (Exception, KeyboardInterrupt) as error:
        logger.error("%s: %s", type(error).__name__, error)
        report["error"] = f"{type(error).__name__}: {error}"
        if devices is not None:
            try:
                report["failure_hold"] = devices.hold()
            except (Exception, KeyboardInterrupt) as hold_error:
                logger.error("%s: %s", type(hold_error).__name__, hold_error)
                report["hold_error"] = str(hold_error)
    finally:
        if devices is not None:
            report["cleanup_errors"] = devices.close()
            if report["cleanup_errors"]:
                report["status"] = "failed"
        atomic_json(output / "run_report.json", report)
    return report
