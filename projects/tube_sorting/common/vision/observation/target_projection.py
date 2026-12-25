"""Transfer one identified slot from a paired survey to a marker-free close view."""

from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.rack_pose import (
    load_observation, load_pose_estimate, observation_rack_transform, validate_slot_projection_pose,
)
from tube_sorting.common.calibration.camera.records import (
    BASE_FRAME, CAMERA_FRAME, END_FRAME, camera_signature, checked_reference,
    file_reference, stationary_pair,
)
from tube_sorting.common.calibration.camera.transforms import inverse, rigid, transform_points
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.types import finite_vector, slot_indices
from .empty_slots import empty_candidates
from .geometry import RackGeometry
from .inputs import normalize_camera

FRAMES = {"base": BASE_FRAME, "end": END_FRAME, "camera": CAMERA_FRAME}


def target_prior(localization_path):
    """Recheck paired survey provenance and return only the selected slot."""
    path = Path(localization_path).resolve()
    record = json.loads(path.read_text())
    if (record.get("kind") != "empty_slot_coarse_positions" or record.get("box_id") != 2
            or record.get("units") != "metres" or record.get("base_frame") != BASE_FRAME
            or not record.get("robot_pose", {}).get("synchronized_capture")
            or "observation" not in record["sources"]):
        raise ValueError("Target transfer requires a synchronized box-2 survey localization")
    sources = {key: checked_reference(value, path.parent)
               for key, value in record["sources"].items()}
    sample = load_observation(sources["observation"], allow_projection_frame="rack_pose" in sources)
    calibration = json.loads(sources["handeye"].read_text())
    extrinsic = validate_calibration(calibration, sample, require_same_target=False)
    if (sample["image"]["sha256"] != record["sources"]["image"]["sha256"]
            or sample["camera"]["sha256"] != record["sources"]["camera"]["sha256"]):
        raise ValueError("Survey image/camera association differs from localization")
    rack = json.loads(sources["geometry"].read_text())["racks"]["2"]
    selected = record["selected"]
    slot_indices(selected["slot"])
    if selected["box_id"] != 2:
        raise ValueError("Selected target must belong to box 2")
    occupancy = json.loads(sources["occupancy"].read_text())
    if (selected["slot"] not in empty_candidates(occupancy, RackGeometry(rack))
            or occupancy["image"]["sha256"] != sample["image"]["sha256"]):
        raise ValueError("Selected slot is not an unflagged empty slot in the survey")
    point = finite_vector(rack["slots_m"][selected["slot"]], 3, "slot surface centre")
    if "rack_pose" in sources:
        pose = load_pose_estimate(sources["rack_pose"], image=sources["image"],
                                  camera=sources["camera"], geometry=sources["geometry"])
        if sample["kind"] == "slot_projection_frame" and (
                pose["kind"] != "visual_rack_pose" or "2" not in pose["refinement"]["supported_boxes"]):
            raise ValueError("Central placement requires visual support for box 2")
        if pose["kind"] == "single_marker_rack_pose":
            validate_slot_projection_pose(pose, sample["rack_pose"])
            if "occupancy_rack_pose" not in sources:
                raise ValueError("Independent slot prior must retain the dual occupancy pose source")
            occupancy_pose = load_pose_estimate(sources["occupancy_rack_pose"], image=sources["image"],
                                                camera=sources["camera"], geometry=sources["geometry"])
            if (occupancy_pose["kind"] != "joint_rack_pose"
                    or occupancy_pose["marker_ids"] != sample["rack_pose"]["marker_ids"]
                    or not np.allclose(occupancy_pose["T_camera_rack"], sample["rack_pose"]["T_camera_rack"], atol=1e-7)):
                raise ValueError("Occupancy pose differs from the paired observation")
        camera_from_rack = rigid(pose["T_camera_rack"])
    else:
        camera_from_rack = observation_rack_transform(sample, rack)
    base_rack = rigid(sample["T_base_flange"]) @ extrinsic @ camera_from_rack
    base_point = transform_points(base_rack, point)
    if (not np.allclose(base_rack, rigid(record["T_base_rack"]), atol=1e-8)
            or not np.allclose(point, selected["rack_xyz_m"], atol=1e-8)
            or not np.allclose(base_point, selected["base_xyz_m"], atol=1e-8)):
        raise ValueError("Stored target differs from paired survey geometry")
    return {
        "kind": "single_slot_base_prior", "schema_version": 1, "frames": FRAMES,
        "units": "metres", "box_id": 2, "slot": selected["slot"],
        "rack_id": rack["rack_id"], "plane": "grid_upper_surface",
        "rack_xyz_m": point.tolist(), "base_xyz_m": base_point.tolist(),
        "T_base_rack": base_rack.tolist(), "T_flange_camera": extrinsic.tolist(),
        "camera_signature": sample["camera_signature"], "arm": sample["arm"],
        "sources": {"localization": file_reference(path),
                    "handeye": file_reference(sources["handeye"]),
                    "observation": file_reference(sources["observation"]),
                    "geometry": file_reference(sources["geometry"])},
        "pose_marker_ids": (pose["marker_ids"] if "rack_pose" in sources else None),
        "slot_pose_source": (file_reference(sources["rack_pose"]) if "rack_pose" in sources else None),
        "condition": "Rack, robot base and camera mount remain fixed since survey.",
        "meaning": "Coarse geometric prior for one slot; no visual alignment verification.",
    }


def save_current_pair(config, output, image, feedback, transform, quality, camera):
    """Save a stationary actual-feedback pair without detecting any marker."""
    policy = quality.get("stationary_policy", {})
    measured, recomputed = stationary_pair(feedback, image.timestamp, **policy)
    if policy:
        recomputed["stationary_policy"] = policy
    if not np.allclose(measured, rigid(transform), atol=1e-8):
        raise ValueError("Current transform does not match paired feedback")
    camera = normalize_camera(camera, serial=config["camera"]["serial"],
                              image_size=(image.color.shape[1], image.color.shape[0]))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    image_path, camera_path = output / "wrist_original.png", output / "camera_intrinsics.json"
    if not cv2.imwrite(str(image_path), image.color):
        raise OSError("Could not save current wrist frame")
    atomic_json(camera_path, camera)
    record = {
        "kind": "slot_projection_frame", "schema_version": 1, "frames": FRAMES,
        "arm": {key: config["arm"][key] for key in ("model", "firmware", "channel")},
        "image": file_reference(image_path), "camera": file_reference(camera_path),
        "feedback": feedback, "image_host_monotonic_s": image.timestamp,
        "image_frame_number": image.source_frame_number,
        "image_device_timestamp_ms": image.source_timestamp_ms,
        "T_base_flange": measured.tolist(), "quality": recomputed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "motion_commands_sent": False,
    }
    atomic_json(output / "frame.json", record)
    return output / "frame.json"


def capture_current_frame(config, output):
    """Connect read-only CAN and D435, capture in place, then release both."""
    from tube_sorting.common.calibration.camera.marker import rack_marker
    from tube_sorting.common.hardware.handeye_capture import acquire_pair, handeye_devices
    from .capture import color_intrinsics

    if Path(output).exists():
        raise FileExistsError(f"Use a new frame directory: {output}")
    geometry = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
    target, _ = rack_marker(geometry["racks"]["1"])
    # This context only connects for feedback; it never enables or commands the arm.
    with handeye_devices(config, target=target) as (robot, camera, _):
        image, feedback, transform, quality = acquire_pair(robot, camera)
        intrinsics = color_intrinsics(camera, image, config["camera"])
        return save_current_pair(config, output, image, feedback, transform, quality, intrinsics)


def project_target(prior, frame_path, output):
    """Project one slot into raw current color pixels using measured flange pose."""
    if (prior.get("kind") != "single_slot_base_prior" or prior.get("schema_version") != 1
            or prior.get("frames") != FRAMES or prior.get("units") != "metres"
            or prior.get("box_id") != 2 or prior.get("plane") != "grid_upper_surface"):
        raise ValueError("Expected a single-slot grid-surface prior")
    slot_indices(prior["slot"])
    frame_path, output = Path(frame_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new projection directory: {output}")
    frame = json.loads(frame_path.read_text())
    if (frame.get("kind") != "slot_projection_frame" or frame.get("schema_version") != 1
            or frame.get("frames") != FRAMES or frame.get("arm") != prior["arm"]):
        raise ValueError("Current frame uses different frames/robot or unsupported schema")
    image_path = checked_reference(frame["image"], frame_path.parent)
    camera_path = checked_reference(frame["camera"], frame_path.parent)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unreadable current image")
    camera = normalize_camera(json.loads(camera_path.read_text()),
                              image_size=(image.shape[1], image.shape[0]))
    if camera_signature(camera) != prior["camera_signature"]:
        raise ValueError("Current camera serial/intrinsics differ from survey")
    measured, quality = stationary_pair(
        frame["feedback"], frame["image_host_monotonic_s"],
        **frame.get("quality", {}).get("stationary_policy", {}))
    if not np.allclose(measured, rigid(frame["T_base_flange"]), atol=1e-8):
        raise ValueError("Current flange transform differs from paired actual feedback")
    base_point = finite_vector(prior["base_xyz_m"], 3, "slot base centre")
    if not np.allclose(transform_points(prior["T_base_rack"], prior["rack_xyz_m"]),
                       base_point, atol=1e-8):
        raise ValueError("Target base centre disagrees with rack transform")
    camera_base = inverse(measured @ rigid(prior["T_flange_camera"]))
    point = transform_points(camera_base, base_point)
    pixel = None
    status = "behind_camera"
    if point[2] > 0:
        pixel = cv2.projectPoints(point.reshape(1, 3), np.zeros(3), np.zeros(3),
                                  np.asarray(camera["matrix"]), np.asarray(camera["distortion"]))[0].reshape(2)
        if not np.isfinite(pixel).all():
            raise ValueError("Nonfinite target projection")
        status = ("in_frame" if 0 <= pixel[0] < image.shape[1] and 0 <= pixel[1] < image.shape[0]
                  else "outside_frame")
    result = {
        "kind": "single_slot_current_projection", "schema_version": 1,
        "box_id": prior["box_id"], "slot": prior["slot"], "status": status,
        "plane": prior["plane"], "base_xyz_m": base_point.tolist(),
        "camera_xyz_m": point.tolist(), "pixel_uv": None if pixel is None else pixel.tolist(),
        "pixel_coordinates": "raw_color_pixels", "T_base_flange": measured.tolist(),
        "pose_marker_ids": prior.get("pose_marker_ids"),
        "slot_pose_source": prior.get("slot_pose_source"),
        "T_camera_rack": (camera_base @ rigid(prior["T_base_rack"])).tolist(),
        "frame": file_reference(frame_path), "quality": quality,
        "motion_commands_sent": False, "visually_verified": False,
        "meaning": "Predicted slot centre only; identity/occlusion/alignment not visually verified.",
    }
    overlay = image.copy()
    if status == "in_frame":
        centre = tuple(np.rint(pixel).astype(int))
        cv2.drawMarker(overlay, centre, (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.circle(overlay, centre, 9, (0, 255, 255), 1)
    cv2.putText(overlay, f"BOX2 {prior['slot']} | predicted only | {status}", (8, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1, cv2.LINE_AA)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "target_prior.json", prior)
    atomic_json(output / "projection.json", result)
    if not cv2.imwrite(str(output / "target_overlay.png"), overlay):
        raise OSError("Could not save projection overlay")
    return result
