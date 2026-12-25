"""Reuse survey projection/HSV occupancy, then select one occupied source slot."""

import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import RackGeometry
from .red_occupancy import detect_saved_image
from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.rack_pose import (
    load_pose_estimate, save_pose_estimate, solve_single_rack_pose, validate_slot_projection_pose,
)
from tube_sorting.common.calibration.camera.records import camera_signature, checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import rigid, transform_points
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.slot_approach_common import project_observation, target_from_slot
from tube_sorting.common.workflow.types import Frame


def require_occupied(occupancy, rack, slot):
    """Accept only an explicit, consistent, unflagged source-box occupancy."""
    if occupancy["points"].get("box_id") != 1 or rack.box_id != 1:
        raise ValueError("Grasp requires source box 1")
    rows = occupancy["slots"]
    if len(rows) != 100 or {r["slot"] for r in rows} != set(rack.slots):
        raise ValueError("Source occupancy must list every slot exactly once")
    for row in rows:
        value = row["occupied"]
        status = "unknown" if value is None else "occupied" if value is True else "empty"
        if (value is not None and type(value) is not bool
                or occupancy["occupancy"].get(row["slot"], "missing") is not value
                or row["status"] != status):
            raise ValueError("Source occupancy booleans and status disagree")
    selected = next(row for row in rows if row["slot"] == slot)
    if selected["occupied"] is not True or selected["review_reasons"]:
        raise ValueError(f"Source {slot} is empty, unknown or requires review")
    return selected


def perceive_source(config, settings, observation, output, slot):
    """Keep both HSV calls; select the requested PnP source for coarse geometry."""
    observation, output = Path(observation).resolve(), Path(output).resolve()
    projected = project_observation(config, settings, observation, output)
    record = projected["pose_record"]
    pose_path = observation / ("sample.json" if (observation / "sample.json").exists()
                               else "saved_observation_pose.json")
    image_path = checked_reference(record["image"], pose_path.parent)
    camera_path = checked_reference(record["camera"], pose_path.parent)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unreadable source observation")
    names = [name for name in projected["projection"]["files"]
             if name.startswith("boxes_tube_top_") and name.endswith("_pixels.json")]
    if len(names) != 1:
        raise ValueError("Expected exactly one mouth-plane occupancy projection")
    points_path = output / "projection" / names[0]
    summaries = {}
    for box in (1, 2):
        summaries[str(box)] = detect_saved_image(
            image_path, points_path, output / "occupancy" / f"box{box}",
            box_id=box, overrides=settings["occupancy"][str(box)])
    atomic_json(output / "occupancy" / "summary.json", summaries)
    geometry_path = config.path(config["observation"]["rack_geometry_path"])
    rack = RackGeometry(json.loads(geometry_path.read_text())["racks"]["1"])
    if rack.mouth_height_m is None:
        raise ValueError("Source geometry has no measured mouth height")
    occupancy = json.loads((output / "occupancy/box1/occupancy.json").read_text())
    selected = require_occupied(occupancy, rack, slot)
    dual_path = checked_reference(projected["rack_pose"], output)
    left_path = checked_reference(projected["slot_projection_pose"], output)
    dual = load_pose_estimate(dual_path, image=image_path, camera=camera_path,
                              geometry=geometry_path)
    method = settings.get("source_pose_method", "left_aruco")
    if method == "right_aruco":
        # Use only ID3's four corners, in the same measured rack frame.
        source_pose = solve_single_rack_pose(
            {"3": dual["corners_px"]["3"]}, json.loads(camera_path.read_text()),
            json.loads(geometry_path.read_text()), marker_id=3,
            max_reprojection_px=settings["rack_pose"]["max_reprojection_px"])
        source_path = output / "right_marker_pose.json"
        save_pose_estimate(source_path, source_pose, image_path, camera_path, geometry_path)
    elif method == "dual_aruco":
        if dual["kind"] != "joint_rack_pose" or set(dual["marker_ids"]) != {4, 3}:
            raise ValueError("Source projection requires joint ID4 + ID3 PnP")
        source_pose, source_path = dual, dual_path
    elif method == "left_aruco":
        left = load_pose_estimate(left_path, image=image_path, camera=camera_path,
                                  geometry=geometry_path)
        validate_slot_projection_pose(left, dual)
        source_pose, source_path = left, left_path
    else:
        raise ValueError("Unsupported source PnP method")
    camera_rack = rigid(source_pose["T_camera_rack"])
    handeye = json.loads(config.path(settings["handeye_path"]).read_text())
    flange_camera = validate_calibration(handeye, record, require_same_target=False)
    base_rack = rigid(record["T_base_flange"]) @ flange_camera @ camera_rack
    target = target_from_slot(transform_points(base_rack, rack.slots[slot]), settings)
    target.update(box_id=1, slot=slot, occupancy=selected,
                  slot_pose_source=file_reference(source_path),
                  source_pose_method=method, pose_marker_ids=source_pose["marker_ids"],
                  occupancy_pose_source=file_reference(dual_path))
    atomic_json(output / "target_pose.json", target)
    # Seed geometry may use the dual solve without changing the coarse target.
    projection_pose, projection_path, projection_method = source_pose, source_path, method
    if settings.get("tracking_seed_pose_method") == "dual_aruco":
        if dual["kind"] != "joint_rack_pose" or set(dual["marker_ids"]) != {4, 3}:
            raise ValueError("TAPIR seed requires joint ID4 + ID3 PnP")
        projection_pose, projection_path, projection_method = dual, dual_path, "dual_aruco"
    camera_rack = rigid(projection_pose["T_camera_rack"])
    projection_base_rack = rigid(record["T_base_flange"]) @ flange_camera @ camera_rack
    projection_height = settings.get("source_projection_z_m", rack.mouth_height_m)
    mouth_points = np.asarray(list(rack.slots.values())).copy()
    mouth_points[:, 2] += projection_height
    in_camera = transform_points(camera_rack, mouth_points)
    if np.any(in_camera[:, 2] <= 0):
        raise ValueError("Mouth projection behind camera")
    camera = json.loads(camera_path.read_text())
    pixels = cv2.projectPoints(in_camera, np.zeros(3), np.zeros(3),
                               np.asarray(camera["matrix"]),
                               np.asarray(camera["distortion"]))[0].reshape(-1, 2)
    index = list(rack.slots).index(slot)
    hint = pixels[index]
    distances = np.linalg.norm(pixels - hint, axis=1)
    distances[index] = np.inf
    pitch = float(distances.min())
    if (not np.isfinite(pixels).all() or not np.isfinite(pitch)
            or not 0 <= hint[0] < image.shape[1] or not 0 <= hint[1] < image.shape[0]):
        raise ValueError("Source mouth is not in the observation image")
    frame = Frame("wrist", str(config["camera"]["serial"]), 0,
                  float(record["image_host_monotonic_s"]), image)
    atomic_json(output / "source_prior.json", {
        "box_id": 1, "slot": slot, "plane": "grid" if projection_height == 0 else "mouth", "hint_px": hint,
        "projection_rack_z_m": projection_height,
        "pitch_px": pitch, "tube_mouth_height_m": rack.mouth_height_m,
        "T_base_rack": projection_base_rack, "T_flange_camera": flange_camera,
        "camera_signature": camera_signature(camera),
        "image": file_reference(image_path), "pose": file_reference(projection_path),
        "source_pose_method": projection_method, "pose_marker_ids": projection_pose["marker_ids"],
        "coarse_pose_source": file_reference(source_path), "coarse_pose_method": method,
        "pixel_coordinates": "original_image_pixels", "visually_verified": False})
    return {"occupancy": summaries, "target": target, "pose_record": record,
            "rack_pose": projected["rack_pose"],
            "slot_projection_pose": projected["slot_projection_pose"],
            "frame": frame, "hint": hint, "pitch_px": pitch,
            "occupancy_hint_px": selected["point_px"]}
