"""Shared observation geometry and approach planning, without workflow orchestration."""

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
    detect_rack_pose, load_observation, rack_model, save_pose_estimate, solve_single_rack_pose,
)
from tube_sorting.common.calibration.camera.transforms import from_pose, rigid, transform_points
from tube_sorting.common.vision.observation.empty_slots import locate_empty_slots
from tube_sorting.common.vision.observation.projection_export import export_projections
from tube_sorting.common.vision.observation.red_occupancy import RedOccupancyOptions, detect_saved_image
from tube_sorting.common.vision.observation.saved_pose import load_saved_observation_pose
from ..recording.storage import atomic_json, json_value
from tube_sorting.common.kinematics.model import PiperModel
from tube_sorting.common.motion.service import Transport
from .config import Config
from .types import RobotSnapshot, finite_vector, slot_indices


def load_settings(path):
    """Keep this short workflow's settings separate from the full sorter."""
    settings = yaml.safe_load(Path(path).read_text())
    if settings.get("schema_version") != 1:
        raise ValueError("Expected slot-approach settings schema 1")
    offset = finite_vector(settings["tcp_offset_flange_m"], 3, "TCP offset")
    rpy = finite_vector(settings["target_flange_rpy_rad"], 3, "flange RPY")
    if not 0 < np.linalg.norm(offset) < .5:
        raise ValueError("TCP offset must be in metres and shorter than 0.5 m")
    normal = from_pose([0, 0, 0, *rpy])[:3, 2]
    if not np.allclose(normal, [0, 0, -1], atol=1e-7):
        raise ValueError("This approach requires flange local +Z vertically downward")
    for name in ("target_flange_z_m", "transit_flange_z_m", "gripper_force_n",
                 "gripper_tolerance_m", "run_timeout_s"):
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not 0 <= settings["gripper_width_m"] <= .07:
        raise ValueError("Gripper width must be within 0..0.07 m")
    observation_width = settings.get("observation_gripper_width_m", settings["gripper_width_m"])
    if not np.isfinite(observation_width) or not 0 <= observation_width <= .07:
        raise ValueError("Observation gripper width must be within 0..0.07 m")
    if (type(settings["speed_percent"]) is not int
            or not 1 <= settings["speed_percent"] <= 100):
        raise ValueError("Speed must be an integer percentage within 1..100")
    coarse_speed = settings.get("coarse_speed_percent", settings["speed_percent"])
    if type(coarse_speed) is not int or not 1 <= coarse_speed <= 100:
        raise ValueError("Coarse speed must be an integer percentage within 1..100")
    if settings["transit_flange_z_m"] < settings["target_flange_z_m"]:
        raise ValueError("Transit flange height must be above the final flange height")
    for box in ("1", "2"):
        RedOccupancyOptions(**settings["occupancy"][box]).validate()
    if settings.get("rack_pose") is not None:
        pose = settings["rack_pose"]
        ids = pose["required_ids"]
        if (not isinstance(ids, list) or len(ids) < 2
                or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError("Joint rack pose requires at least two distinct integer marker IDs")
        if not np.isfinite(pose["max_reprojection_px"]) or pose["max_reprojection_px"] <= 0:
            raise ValueError("Joint rack reprojection limit must be finite and positive")
    if settings.get("slot_projection_pose") is not None:
        criteria = settings["slot_projection_pose"]
        if (settings.get("rack_pose") is None or criteria.get("marker_id") != 4
                or 4 not in settings["rack_pose"]["required_ids"]):
            raise ValueError("Independent slot projection requires left ID 4 and a dual occupancy pose")
        limit = criteria["max_reprojection_px"]
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("Slot projection reprojection limit must be finite and positive")
    row_offset = settings.get("boundary", {}).get("lower_anchor_row_offset", 0.)
    if not np.isfinite(row_offset) or abs(row_offset) > 1:
        raise ValueError("Lower boundary anchor offset must be within -1..1 pitches")
    if settings.get("servo", {}).get("enabled", False):
        from .servo_settings import validate_options
        validate_options(settings["servo"])
    from .servo_settings import validate_demo
    validate_demo(settings)
    return settings


def camera_contract(config, camera):
    return {
        "frames": {"base": BASE_FRAME, "end": END_FRAME, "camera": CAMERA_FRAME},
        "arm": {key: config["arm"][key] for key in ("model", "firmware", "channel")},
        "camera_signature": camera_signature(camera),
    }


def target_from_slot(slot_xyz, settings):
    """Constrain physical TCP XY and flange Z independently; apply the offset once."""
    point = finite_vector(slot_xyz, 3, "slot centre")
    pose = np.r_[0., 0., settings["target_flange_z_m"],
                 settings["target_flange_rpy_rad"]]
    offset = finite_vector(settings["tcp_offset_flange_m"], 3, "TCP offset")
    rotated = from_pose(pose)[:3, :3] @ offset
    pose[:2] = point[:2] - rotated[:2]
    tcp_xyz = transform_points(from_pose(pose), offset)
    return {
        "base_frame": BASE_FRAME, "units": "metres", "angle_units": "radians",
        "slot_surface_base_xyz_m": point.tolist(),
        "tcp_offset_flange_m": offset.tolist(),
        "target_flange_pose_m_rad": pose.tolist(),
        "target_tcp_pose_m_rad": np.r_[tcp_xyz, pose[3:]].tolist(),
        "tcp_height_above_slot_m": float(tcp_xyz[2] - point[2]),
        "gripper_width_m": settings["gripper_width_m"],
        "sdk_tcp_offset_m_rad": [0.] * 6,
        "command_reference": "piper_flange; physical TCP offset is applied in this module",
    }


def project_center_marker(config, settings, observation, output, *, target_slot=None):
    """Project both planes from the central marker in a saved stationary wrist frame."""
    from tube_sorting.common.calibration.camera.marker import detect_marker_corners, rack_marker
    from tube_sorting.common.calibration.camera.rack_pose import UnresolvedPlacementPose, solve_placement_poses
    from tube_sorting.visual_servo.workflow.grasp_observation_test import load_pair, verify_observation

    frame, image, camera, image_path, camera_path = load_pair(config, observation / "frame.json")
    if "observation_position" in settings:
        seed = config["survey_seed"]
        saved = {"kind": f"global observation {settings['observation_position']}",
                 "joint_rad": seed["joint_rad"], "flange_pose_m_rad": seed["tcp_pose"]}
        errors = verify_observation(config, saved, frame)
        atomic_json(output / "observation_arrival.json", {"target": saved, "errors": errors})
    calibration = json.loads(config.path(settings["handeye_path"]).read_text())
    validate_calibration(calibration, {**frame, "camera_signature": camera_signature(camera)},
                         require_same_target=False)
    geometry_path = config.path(config["observation"]["rack_geometry_path"])
    geometry = json.loads(geometry_path.read_text())
    rack = geometry["racks"]["1"]
    marker_id = rack["primary_marker_id"]
    target, _ = rack_marker(rack, marker_id)
    roi = settings["center_marker_roi"]
    corners = {str(marker_id): detect_marker_corners(image, target, roi=roi)}
    limit = settings["center_marker_max_reprojection_px"]
    # A global survey has no target slot, but uses the same two-rack checks.
    try:
        seed, pose = solve_placement_poses(image, camera, geometry, corners, marker_id,
                                           max_reprojection_px=limit, target_slot=target_slot,
                                           source_slot=settings.get("auto_source"),
                                           occupancy=settings.get("occupancy"))
    except UnresolvedPlacementPose as exc:
        atomic_json(output / "ippe_resolution.json", exc.decision)
        raise
    seed["detection_roi_xywh_px"] = pose["detection_roi_xywh_px"] = list(roi)
    if "ippe_resolution" in pose:
        atomic_json(output / "ippe_resolution.json", pose["ippe_resolution"])
    marker_path = output / "rack_pose_marker.json"
    save_pose_estimate(marker_path, seed, image_path, camera_path, geometry_path)
    export_projections(config, image_path, camera_path, output / "projection_marker",
                       rack_pose_path=marker_path, label_slots=False)
    path = output / "rack_pose.json"
    save_pose_estimate(path, pose, image_path, camera_path, geometry_path)
    projection = export_projections(config, image_path, camera_path, output / "projection",
                                    rack_pose_path=path, label_slots=False)
    refinement = dict(pose["refinement"])
    if "ippe_resolution" in pose:
        refinement["ippe_resolution"] = pose["ippe_resolution"]
    return {"projection": projection, "rack_pose": file_reference(path), "refinement": refinement,
            "slot_projection_pose": file_reference(path)}


def project_observation(config, settings, observation, output, *, label_slots=True):
    """Solve and export both planes without occupancy checks or approach planning."""
    observation, output = Path(observation).resolve(), Path(output).resolve()
    paired = observation / "sample.json"
    saved = observation / "saved_observation_pose.json"
    pose_path = paired if paired.exists() else saved
    record = load_observation(pose_path) if paired.exists() else load_saved_observation_pose(pose_path)
    image_path = checked_reference(record["image"], pose_path.parent)
    camera_path = checked_reference(record["camera"], pose_path.parent)
    handeye_path = config.path(settings["handeye_path"])
    calibration = json.loads(handeye_path.read_text())
    validate_calibration(calibration, record, require_same_target=False)
    shared_pose_path = None
    slot_pose_path = None
    if settings.get("rack_pose") is not None:
        import cv2
        geometry_path = config.path(config["observation"]["rack_geometry_path"])
        geometry = json.loads(geometry_path.read_text())
        criteria = settings["rack_pose"]
        if "rack_pose" in record:
            if (record["geometry"]["sha256"] != file_reference(geometry_path)["sha256"]
                    or set(record["rack_pose"]["marker_ids"]) != set(criteria["required_ids"])):
                raise ValueError("Joint observation uses different rack geometry or required IDs")
            shared_pose = record["rack_pose"]
            if max(shared_pose["per_marker_rms_px"].values()) > criteria["max_reprojection_px"]:
                raise ValueError("Joint observation exceeds the configured reprojection limit")
        else:
            shared_pose = detect_rack_pose(cv2.imread(str(image_path)), json.loads(camera_path.read_text()),
                                          geometry, criteria["required_ids"],
                                          max_reprojection_px=criteria["max_reprojection_px"])
        shared_pose_path = output / "rack_pose.json"
        save_pose_estimate(shared_pose_path, shared_pose, image_path, camera_path, geometry_path)
    if settings.get("slot_projection_pose") is not None:
        if shared_pose_path is None:
            raise ValueError("Slot projection cannot proceed without the dual occupancy pose")
        criteria = settings["slot_projection_pose"]
        slot_pose = solve_single_rack_pose(shared_pose["corners_px"], json.loads(camera_path.read_text()),
                                           geometry, criteria["marker_id"],
                                           max_reprojection_px=criteria["max_reprojection_px"])
        slot_pose_path = output / "slot_projection_pose.json"
        save_pose_estimate(slot_pose_path, slot_pose, image_path, camera_path, geometry_path)
        # Separate pose sources by plane: tube mouth for occupancy, grid top for slot projection.
        projection = export_projections(config, image_path, camera_path, output / "projection",
                                        rack_pose_path=shared_pose_path, label_slots=label_slots, planes=["mouth"])
        grid = export_projections(config, image_path, camera_path, output / "projection",
                                  rack_pose_path=slot_pose_path, label_slots=label_slots, planes=["grid"])
        projection["files"] = grid["files"] + projection["files"]
        projection["heights_mm"] = grid["heights_mm"] + projection["heights_mm"]
        projection["pose_roles"] = {"occupancy": file_reference(shared_pose_path),
                                    "slot_centres": file_reference(slot_pose_path)}
    else:
        projection = export_projections(config, image_path, camera_path, output / "projection",
                                        rack_pose_path=shared_pose_path, label_slots=label_slots)
    return {"projection": projection, "pose_record": record,
            "rack_pose": None if shared_pose_path is None else file_reference(shared_pose_path),
            "slot_projection_pose": None if slot_pose_path is None else file_reference(slot_pose_path)}


def perception(config, settings, observation, output, slot):
    """Use the same fresh image for occupancy, empty-slot selection and robot pose."""
    observation, output = Path(observation).resolve(), Path(output).resolve()
    central = settings.get("central_placement", False)
    if central:
        projected = project_center_marker(config, settings, observation, output, target_slot=slot)
        refinement = projected["refinement"]
        if refinement["status"] != "refined" or "2" not in refinement["supported_boxes"]:
            raise ValueError("盒 2 视觉精定位未通过，停止接近")
        paired = observation / "frame.json"
        record = load_observation(paired, allow_projection_frame=True)
    else:
        projected = project_observation(config, settings, observation, output)
        record = projected["pose_record"]
        paired = observation / "sample.json"
    projection = projected["projection"]
    pose_path = paired if paired.exists() else observation / "saved_observation_pose.json"
    image_path = checked_reference(record["image"], pose_path.parent)
    handeye_path = config.path(settings["handeye_path"])
    mouth_files = [name for name in projection["files"]
                   if name.startswith("boxes_tube_top_") and name.endswith("_pixels.json")]
    if len(mouth_files) != 1:
        raise ValueError("Expected one tube-top projection for occupancy")
    points = output / "projection" / mouth_files[0]
    summaries = {}
    for box in (1, 2):
        summaries[str(box)] = detect_saved_image(
            image_path, points, output / "occupancy" / f"box{box}", box_id=box,
            overrides=settings["occupancy"][str(box)],
        )
    atomic_json(output / "occupancy" / "summary.json", summaries)
    source = {"observation": pose_path} if paired.exists() else {"saved_observation_pose": pose_path}
    localized = locate_empty_slots(
        output / "occupancy" / "box2" / "occupancy.json", output / "localization",
        handeye=handeye_path, slot=slot,
        slot_pose_path=(None if central or projected["slot_projection_pose"] is None
                        else checked_reference(projected["slot_projection_pose"], output)), **source,
    )
    target = target_from_slot(localized["selected"]["base_xyz_m"], settings)
    if central:
        rack = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())["racks"]["2"]
        if target["tcp_height_above_slot_m"] <= rack["tube_mouth_height_m"]:
            raise ValueError("预测空爪 TCP 未高于管口，停止接近")
    target.update(box_id=2, slot=slot,
                  localization=file_reference(output / "localization" / "box2_empty_slots.json"))
    atomic_json(output / "target_pose.json", target)
    if paired.exists():
        from tube_sorting.common.vision.observation.target_projection import target_prior
        atomic_json(output / "target_prior.json", target_prior(
            output / "localization" / "box2_empty_slots.json"))
    return {"occupancy": summaries, "target": target, "pose_record": record,
            "refinement": projected.get("refinement"),
            "rack_pose": projected["rack_pose"],
            "slot_projection_pose": projected["slot_projection_pose"]}


def plan_approach(config, settings, current, target):
    """Plan all Cartesian segments before issuing the first target approach."""
    values = json_value(config.values)
    values["transport"]["clearance_z_m"] = settings["transit_flange_z_m"]
    planned_config = Config(values, config.root)
    planner = Transport(PiperModel(planned_config), planned_config)
    segments = planner.plan_approach(current, target["target_flange_pose_m_rad"])
    joints = np.asarray([q for segment in segments for q in segment["joint_path"]])
    limits = np.asarray(config["arm"]["joint_limits_rad"])
    return json_value({
        "kind": "slot_approach_plan", "command_reference": "piper_flange",
        "segments": segments, "sample_count": len(joints),
        "minimum_joint_limit_margin_rad": float(np.minimum(
            joints - limits[:, 0], limits[:, 1] - joints).min()),
        "collision_certified": False,
    })


def replay_start(config, record):
    """Fit the saved flange pose without treating rounded joints as exact feedback."""
    transform = rigid(record["T_base_flange"])
    pose = np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_euler("xyz")]
    if record["kind"] == "saved_observation_pose":
        seed = record["joint_rad_reference_only"]
    else:
        seed = record["feedback"][0]["joint_rad"]
    planner = Transport(PiperModel(config), config)
    q = planner.ik.solve(pose, [seed], continuity_seed=np.asarray(seed))
    return RobotSnapshot(q, pose, .012, time.monotonic())

