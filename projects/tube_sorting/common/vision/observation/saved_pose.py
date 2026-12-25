"""Read an operator-assigned observation pose without inventing live feedback."""

import json
from pathlib import Path

import numpy as np

from tube_sorting.common.calibration.camera.records import (
    BASE_FRAME, CAMERA_FRAME, END_FRAME, camera_signature, checked_reference,
    file_reference,
)
from tube_sorting.common.calibration.camera.transforms import from_pose


def load_saved_observation_pose(path):
    """Bind a saved flange pose to explicit image, intrinsics and source hashes."""
    path = Path(path).resolve()
    record = json.loads(path.read_text())
    frames = {"base": BASE_FRAME, "end": END_FRAME, "camera": CAMERA_FRAME}
    if (record.get("kind") != "saved_observation_pose"
            or record.get("schema_version") != 1
            or record.get("units") != "metres"
            or record.get("angle_units") != "radians"
            or record.get("frames") != frames):
        raise ValueError("Saved observation pose needs explicit flange frames and metres/radians")
    association = record.get("image_pose_association", {})
    instruction = association.get("user_instruction")
    if (association.get("method") != "operator_assigned_saved_observation_pose"
            or association.get("synchronized_capture") is not False
            or not isinstance(instruction, str) or not instruction.strip()):
        raise ValueError("Saved observation pose requires an explicit operator image association")
    checked_reference(record["image"], path.parent)
    camera_path = checked_reference(record["camera"], path.parent)
    source_path = checked_reference(record["pose_source"], path.parent)
    source = json.loads(source_path.read_text())
    pose = record["flange_pose_m_rad"]
    transform = from_pose(pose)
    source_pose = source.get(record["pose_source_field"])
    if not np.array_equal(pose, source_pose):
        raise ValueError("Saved flange pose differs from its recorded source")
    record["T_base_flange"] = transform.tolist()
    record["camera_signature"] = camera_signature(json.loads(camera_path.read_text()))
    record["source"] = file_reference(path)
    return record
