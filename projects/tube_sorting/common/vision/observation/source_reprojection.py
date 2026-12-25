"""Project the configured source mouth using the survey rack pose and current flange."""

import json
from pathlib import Path

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.records import camera_signature, checked_reference, file_reference, stationary_pair
from tube_sorting.common.calibration.camera.transforms import inverse, rigid, transform_points
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.slot_approach_common import camera_contract
from tube_sorting.common.workflow.types import Frame
from .geometry import RackGeometry
from .inputs import normalize_camera
from .target_projection import FRAMES


def project_source(config, settings, prior, frame_path, output):
    """Use a stationary RGB/feedback pair, never the commanded arrival pose."""
    frame_path, output = Path(frame_path).resolve(), Path(output).resolve()
    record = json.loads(frame_path.read_text())
    if (record.get("kind") != "slot_projection_frame" or record.get("schema_version") != 1
            or record.get("frames") != FRAMES or prior["box_id"] != 1):
        raise ValueError("Expected a paired current frame and box-1 source prior")
    if record["arm"] != {k: config["arm"][k] for k in ("model", "firmware", "channel")}:
        raise ValueError("Current projection frame uses a different arm")
    image_path = checked_reference(record["image"], frame_path.parent)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unreadable current projection image")
    camera = normalize_camera(json.loads(checked_reference(record["camera"], frame_path.parent).read_text()),
                              image_size=(image.shape[1], image.shape[0]))
    if camera_signature(camera) != prior["camera_signature"]:
        raise ValueError("Projection camera differs from observation")
    calibration = json.loads(config.path(settings["handeye_path"]).read_text())
    extrinsic = validate_calibration(calibration, camera_contract(config, camera), require_same_target=False)
    if not np.allclose(extrinsic, rigid(prior["T_flange_camera"]), atol=1e-8):
        raise ValueError("Hand-eye differs from source observation")
    measured, quality = stationary_pair(record["feedback"], record["image_host_monotonic_s"])
    if not np.allclose(measured, rigid(record["T_base_flange"]), atol=1e-8):
        raise ValueError("Saved flange pose disagrees with actual paired feedback")
    geometry = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
    rack = RackGeometry(geometry["racks"]["1"])
    point_rack = rack.slots[prior["slot"]].copy()
    point_rack[2] += rack.mouth_height_m
    if "tube_top_rack_xyz_m" in prior and not np.allclose(
            point_rack, prior["tube_top_rack_xyz_m"], rtol=0, atol=1e-9):
        raise ValueError("Source mouth geometry changed since localization")
    point_base = transform_points(rigid(prior["T_base_rack"]), point_rack)
    camera_rack = inverse(measured @ extrinsic) @ rigid(prior["T_base_rack"])
    point_camera = transform_points(camera_rack, point_rack)
    pixel, status = None, "behind_camera"
    if point_camera[2] > 0:
        pixel = cv2.projectPoints(point_camera.reshape(1, 3), np.zeros(3), np.zeros(3),
                                  np.asarray(camera["matrix"]), np.asarray(camera["distortion"]))[0].reshape(2)
        if not np.isfinite(pixel).all():
            raise ValueError("Nonfinite mouth projection")
        status = ("in_frame" if 0 <= pixel[0] < image.shape[1] and 0 <= pixel[1] < image.shape[0]
                  else "outside_image")
    result = {"kind": "source_mouth_current_projection", "box_id": 1, "slot": prior["slot"],
              "plane": "mouth", "rack_z_m": float(point_rack[2]),
              "rack_xyz_m": point_rack, "base_xyz_m": point_base,
              "camera_xyz_m": point_camera, "pixel_uv": pixel, "status": status,
              "T_base_rack": prior["T_base_rack"], "T_flange_camera": extrinsic,
              "T_base_flange_measured": measured, "T_camera_rack": camera_rack,
              "source_pose_method": prior.get("source_pose_method"),
              "pose_marker_ids": prior.get("pose_marker_ids"), "source_pose": prior["pose"],
              "frame": file_reference(frame_path), "quality": quality,
              "visually_verified": False,
              "condition": "Rack and camera mount remain fixed since observation"}
    diagnostics = {"center_semantics": "geometric_projection", "projection_status": status,
                   "slot": prior["slot"], "rack_z_m": float(point_rack[2])}
    if pixel is not None:
        diagnostics["projected_px"] = pixel
    frame = Frame("wrist", str(camera["serial"]), int(record.get("image_frame_number") or 0),
                  record["image_host_monotonic_s"], image)
    from ..grasp.rim import draw_measurement
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "projection.json", result)
    if not cv2.imwrite(str(output / "overlay.png"), draw_measurement(frame, diagnostics)):
        raise OSError("Could not save source projection overlay")
    return result, frame, diagnostics
