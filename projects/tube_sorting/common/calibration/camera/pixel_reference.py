"""Read a verified gripper-center reference without loading a teaching GUI."""
import json
from pathlib import Path

import numpy as np

from .records import camera_signature, checked_reference


def pixel(value, camera):
    """Validate coordinates in native, unscaled color pixels."""
    value = np.asarray(value, float)
    if (value.shape != (2,) or not np.isfinite(value).all()
            or not 0 <= value[0] < camera["width"]
            or not 0 <= value[1] < camera["height"]):
        raise ValueError("Point must be inside the native color image")
    return value


def load_center(path):
    """Read an immutable center profile and check its recorded image evidence."""
    path = Path(path).resolve()
    record = json.loads(path.read_text())
    if record.get("kind") == "image_servo_latest":
        return load_center(checked_reference(record["profile"], path.parent))
    if record.get("kind") != "image_gripper_center" or record.get("schema_version") != 1:
        raise ValueError("Expected an image gripper-center calibration")
    camera = json.loads(checked_reference(record["camera"], path.parent).read_text())
    checked_reference(record["image"], path.parent)
    if camera_signature(camera) != record["camera_signature"]:
        raise ValueError("Center camera signature mismatch")
    pixel(record["gripper_center_uv"], camera)
    validate_context(record["context"])
    return record, path


def validate_context(context):
    """Reject unusable declared conditions before publishing a reusable profile."""
    z, rpy, width = context["flange_z_m"], context["flange_rpy_rad"], context["gripper_width_m"]
    if (not np.isfinite(z) or z <= 0 or np.asarray(rpy).shape != (3,)
            or not np.isfinite(rpy).all() or not np.isfinite(width)
            or not 0 <= width <= .07 or not context["target_plane_note"].strip()):
        raise ValueError("请填写有效的米制高度/开度、三维弧度 RPY 和平面说明")
