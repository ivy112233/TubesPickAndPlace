"""Independent grasp references reusing the operator's placement gripper center."""

from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from .central_heights import SERVO_Z_M
from tube_sorting.common.calibration.camera.records import camera_signature, checked_reference, file_reference
from ..recording.paths import output_directory
from ..recording.storage import atomic_json, json_value


GRASP_FLANGE_Z_M = .193
VERTICAL_RPY = [float(np.pi), 0., float(-np.pi / 2)]
CENTER_LATEST = "data/calibration/image_servo/gripper_center_latest.json"
GRASP_LATEST = "data/calibration/image_servo/grasp_parallax_latest.json"
CENTRAL_LATEST = f"data/calibration/image_servo/central_grasp_parallax_z{SERVO_Z_M * 1000:g}mm_latest.json"


def grasp_context(config=None) -> dict:
    """Declare the actual grasp teaching conditions, distinct from placement."""
    if config is not None and "central_grasp" in config.values:
        central = config["central_grasp"]
        return {"flange_z_m": central["servo_flange_z_m"], "flange_rpy_rad": VERTICAL_RPY.copy(),
                "gripper_width_m": central["align_width_m"], "target_plane_note": "central ID4 box1 tube mouth"}
    return {"flange_z_m": GRASP_FLANGE_Z_M, "flange_rpy_rad": VERTICAL_RPY.copy(),
            "gripper_width_m": .013, "target_plane_note": "box1 tube mouth plane"}


def load_grasp_reference(config, settings: dict, center_path: Path | None = None) -> dict:
    """Prefer a verified teaching record; otherwise use the explicitly reused center."""
    from tube_sorting.common.calibration.camera.pixel_reference import load_center
    context = grasp_context(config)
    if abs(settings.get("target_flange_z_m", GRASP_FLANGE_Z_M) - context["flange_z_m"]) > 1e-9:
        raise ValueError(f"Grasp reference requires flange Z={context['flange_z_m']:g}m")
    width_m = settings["grasp"].get("align_width_m", .013)
    if not np.isfinite(width_m) or not 0 < width_m <= .07:
        raise ValueError("Invalid grasp alignment gripper width; expected 0..70 mm")
    runtime_context = {**context, "gripper_width_m": width_m}
    center, path = load_center(center_path or config.path(CENTER_LATEST))
    result = {"setpoint_px": center["gripper_center_uv"], "center_profile": file_reference(path),
              "center_context": center["context"], "context": runtime_context,
              "reference_context": context,
              "gripper_width_transfer_unverified": abs(width_m - context["gripper_width_m"]) > 1e-9,
              "reference_status": "placement_center_reused_grasp_parallax_not_taught",
              "center_context_transfer_unverified": True, "camera_signature": center["camera_signature"]}
    latest = config.path(CENTRAL_LATEST if "central_grasp" in config.values else GRASP_LATEST)
    if latest.exists():
        pointer = json.loads(latest.read_text())
        profile_path = checked_reference(pointer["profile"], latest.parent)
        profile = json.loads(profile_path.read_text())
        if (profile.get("kind") != "grasp_parallax" or profile.get("schema_version") != 1
                or profile.get("target_feature") != "pale_mouth_rim_ellipse"
                or profile.get("operator_confirmed_physically_aligned") is not True
                or profile["camera_signature"] != center["camera_signature"]
                or profile["context"] != context):
            raise ValueError("Grasp teaching identity/camera/conditions do not match this workflow")
        result["taught_context"] = profile["context"]
        used_center = checked_reference(profile["center_profile"], profile_path.parent)
        if used_center != path:
            raise ValueError("Grasp teaching references a different center version; reteach or select that center")
        checked_reference(profile["image"], profile_path.parent)
        checked_reference(profile["camera"], profile_path.parent)
        for key in ("aligned_frame", "mouth_measurement"):
            checked_reference(profile["teaching"][key], profile_path.parent)
        point = np.asarray(profile["desired_target_feature_uv"], float)
        if point.shape != (2,) or not np.isfinite(point).all() or not (0 <= point[0] < 640 and 0 <= point[1] < 480):
            raise ValueError("Invalid taught mouth reference pixel")
        method = settings.get("mouth_detector_method")
        saved_method = profile.get("mouth_diagnostics", {}).get("detector_method")
        if method is not None and saved_method != method:
            # Reuse the operator-confirmed physical alignment, measuring the
            # new feature on that EXACT immutable image. Never overwrite the
            # old teaching profile or use a current, unaligned camera frame.
            from tube_sorting.common.vision.grasp.inner_rim import METHOD, InnerRimCenter
            from .types import Frame
            if method != METHOD:
                raise ValueError("Unknown grasp mouth detector method")
            image_path = checked_reference(profile["image"], profile_path.parent)
            measurement_path = checked_reference(profile["teaching"]["mouth_measurement"], profile_path.parent)
            measurement = json.loads(measurement_path.read_text())
            image = cv2.imread(str(image_path))
            if image is None or image.shape != (480, 640, 3):
                raise ValueError("Cannot remeasure the saved aligned grasp image; reteach grasp")
            try:
                frame = Frame("wrist", str(config["camera"]["serial"]),
                              profile["frame"]["source_frame_number"],
                              profile["frame"]["host_monotonic_s"], image)
                measured = InnerRimCenter(settings["detector"]).estimate(
                    frame, measurement["hint_px"], measurement["pitch_px"],
                )
            except (KeyError, RuntimeError, ValueError) as error:
                raise ValueError(f"Cannot remeasure saved grasp reference with inner rim; reteach grasp: {error}") from error
            result["reference_remeasurement"] = {
                "method": METHOD, "source_image": profile["image"],
                "source_measurement": profile["teaching"]["mouth_measurement"],
                "original_setpoint_px": point.tolist(),
                "remeasured_setpoint_px": measured.center_px.tolist(),
                "ellipse_axes_px": measured.diagnostics["ellipse_axes_px"],
                "edge_support_fraction": measured.diagnostics["edge_support_fraction"],
                "original_profile_modified": False, "motion_commands_sent": False,
                "physical_alignment_confirmation": "inherited from original operator-aligned image",
            }
            point = measured.center_px
        result["target_feature_method"] = method or saved_method or "legacy_pale_rim_ransac"
        result.update(setpoint_px=point.tolist(), reference_status="operator_taught_grasp_mouth",
                      profile=file_reference(profile_path))
    settings["target_flange_rpy_rad"] = VERTICAL_RPY.copy()
    settings["source_rpy_source"] = "vertical_grasp_teaching"
    settings["grasp"].update(setpoint_px=result["setpoint_px"], reference_status=result["reference_status"])
    settings["grasp_reference"] = result
    return result


def save_grasp_reference(config, sample, camera: dict, center: dict, center_path: Path,
                         context: dict, selected, diagnostics: dict, metadata: dict) -> Path:
    """Save immutable grasp-specific data; never replace placement calibration."""
    if context != grasp_context(config) or camera_signature(camera) != center["camera_signature"]:
        raise ValueError("Grasp capture context/camera mismatch")
    point = np.asarray(selected, float)
    if point.shape != (2,) or not np.isfinite(point).all() or not (0 <= point[0] < camera["width"] and 0 <= point[1] < camera["height"]):
        raise ValueError("Measured mouth is outside the image")
    output = output_directory("runs", "calibration", root=config.root,
                              label=f"box1_{metadata['slot']}_grasp_parallax")
    output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(output / "wrist_original.png"), sample.color):
        raise OSError("Could not save grasp teaching image")
    overlay = sample.color.copy()
    cv2.drawMarker(overlay, tuple(np.rint(point).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 21, 2)
    cv2.drawMarker(overlay, tuple(np.rint(center["gripper_center_uv"]).astype(int)),
                   (0, 255, 255), cv2.MARKER_TILTED_CROSS, 17, 2)
    if not cv2.imwrite(str(output / "overlay.png"), overlay):
        raise OSError("Could not save grasp teaching overlay")
    atomic_json(output / "camera_intrinsics.json", camera)
    record = {"schema_version": 1, "kind": "grasp_parallax", "context": context,
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "context_source": "locked_nominal_conditions_with_paired_actual_feedback",
              "camera_signature": camera_signature(camera), "pixel_coordinates": "raw_color_pixels",
              "target_feature": "pale_mouth_rim_ellipse", "gripper_center_uv": center["gripper_center_uv"],
              "desired_target_feature_uv": point, "aligned_target_feature_uv": point,
              "target_minus_gripper_offset_uv": point - np.asarray(center["gripper_center_uv"]),
              "center_profile": file_reference(center_path), "original_center_context": center["context"],
              "center_context_transfer_unverified": True,
              "center_reuse_authorization": "operator requested placement center reuse for grasp",
              "operator_confirmed_physically_aligned": True, "motion_commands_sent": True,
              "meaning": "Empirical mouth-center offset after physical alignment; not pure optical parallax",
              "method": "guarded_manual_xy_alignment_and_fresh_ransac_mouth_measurement",
              "image": file_reference(output / "wrist_original.png"),
              "camera": file_reference(output / "camera_intrinsics.json"),
              "frame": {"host_monotonic_s": sample.timestamp,
                        "source_frame_number": sample.source_frame_number},
              "mouth_diagnostics": diagnostics, "teaching": metadata, "evidence_directory": str(output)}
    profile = config.path(f"data/calibration/image_servo/grasp_parallax/{output.name}.json")
    atomic_json(profile, json_value(record))
    atomic_json(output / "calibration.json", json_value(record))
    latest = config.path(CENTRAL_LATEST if "central_grasp" in config.values else GRASP_LATEST)
    atomic_json(latest, {"kind": "image_servo_latest", "profile": file_reference(profile)})
    return profile
