"""Configuration loading and atomic survey-seed persistence."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "wrist_only.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load and minimally validate the wrist-only YAML configuration."""
    resolved = Path(path).expanduser().resolve()
    with resolved.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    for section in (
        "camera",
        "arm",
        "gripper",
        "perception",
        "survey_seed",
        "servo",
        "rack_teaching",
        "grasp",
    ):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"missing configuration section: {section}")
    if str(config["camera"].get("serial", "")) == "":
        raise ValueError("D435 serial is required")
    if str(config["arm"].get("channel", "")) != "can0":
        raise ValueError("this feasibility package expects can0")
    return config


def _save_config(path: str | Path, config: Mapping[str, Any]) -> None:
    """Atomically replace one YAML configuration."""
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=destination.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        yaml.safe_dump(
            dict(config), stream, sort_keys=False, allow_unicode=True
        )
        temporary = Path(stream.name)
    os.replace(temporary, destination)


def save_survey_seed(
    path: str | Path,
    config: Mapping[str, Any],
    joint_rad: list[float],
    tcp_pose: list[float],
    gripper_width_m: float | None = None,
) -> None:
    """Atomically update the captured observation pose and optional width."""
    if len(joint_rad) != 6 or len(tcp_pose) != 6:
        raise ValueError("survey seed requires six joints and six TCP values")
    if gripper_width_m is not None and not 0.0 <= float(gripper_width_m) <= 0.1:
        raise ValueError("survey seed gripper width must be between 0 and 0.1 m")
    updated = dict(config)
    survey_seed = dict(updated.get("survey_seed") or {})
    survey_seed["joint_rad"] = [float(value) for value in joint_rad]
    survey_seed["tcp_pose"] = [float(value) for value in tcp_pose]
    if gripper_width_m is not None:
        survey_seed["gripper_width_m"] = float(gripper_width_m)
    updated["survey_seed"] = survey_seed
    _save_config(path, updated)


def save_rack_corner(
    path: str | Path,
    config: Mapping[str, Any],
    box_id: int,
    corner: str,
    joint_rad: list[float],
    tcp_pose: list[float],
    condition_number: float,
    diagonal: str,
) -> None:
    """Persist one taught high pregrasp corner and its IK branch seed."""
    if len(joint_rad) != 6 or len(tcp_pose) != 6:
        raise ValueError("rack teaching requires six joints and six TCP values")
    updated = dict(config)
    rack_teaching = dict(updated["rack_teaching"])
    boxes = dict(rack_teaching.get("boxes") or {})
    box = dict(boxes.get(str(box_id)) or {})
    corners = dict(box.get("corners") or {})
    if "diagonal_rpy" not in box or not box["diagonal_rpy"]:
        box["diagonal_rpy"] = [float(value) for value in tcp_pose[3:]]
        box["diagonal"] = str(diagonal)
    elif str(box.get("diagonal")) != str(diagonal):
        raise ValueError(
            f"box {box_id} was already taught with diagonal={box.get('diagonal')}"
        )
    corners[str(corner)] = {
        "joint_rad": [float(value) for value in joint_rad],
        "tcp_pose": [float(value) for value in tcp_pose],
        "jacobian_condition": float(condition_number),
    }
    box["corners"] = corners
    boxes[str(box_id)] = box
    rack_teaching["boxes"] = boxes
    updated["rack_teaching"] = rack_teaching
    _save_config(path, updated)


def save_fixed_descent(
    path: str | Path,
    config: Mapping[str, Any],
    box_id: int,
    descent_m: float,
) -> None:
    """Persist the measured pregrasp-to-grasp vertical distance for one rack."""
    if not 0.0 < float(descent_m) < 0.25:
        raise ValueError("fixed descent must be between 0 and 0.25 m")
    updated = dict(config)
    rack_teaching = dict(updated["rack_teaching"])
    boxes = dict(rack_teaching.get("boxes") or {})
    box = dict(boxes.get(str(box_id)) or {})
    box["fixed_descent_m"] = float(descent_m)
    boxes[str(box_id)] = box
    rack_teaching["boxes"] = boxes
    updated["rack_teaching"] = rack_teaching
    _save_config(path, updated)


def save_teach_by_showing(
    path: str | Path,
    config: Mapping[str, Any],
    box_id: int,
    slot: str,
    servo_z_m: float,
    tcp_pose: list[float],
    detected_center_px: list[float],
    taught_center_px: list[float],
    gripper_center_px: list[float],
    servo_rpy: list[float] | None = None,
    approach_gripper_width_m: float | None = None,
    joint_rad: list[float] | None = None,
) -> None:
    """Persist a manual tube-center correction at the servo pose.

    ``taught_center_px`` is selected by the operator on the image.  The
    stored bias is retained for detector auditing only.  Runtime visual servo
    uses the directly re-detected geometric tube-rim centre and does not add
    this manual difference to the measurement.
    """
    if len(tcp_pose) != 6:
        raise ValueError("teach-by-showing TCP pose requires six values")
    if servo_rpy is not None and len(servo_rpy) != 3:
        raise ValueError("teach-by-showing servo RPY requires three values")
    if joint_rad is not None and len(joint_rad) != 6:
        raise ValueError("teach-by-showing joint seed requires six values")
    for value, label in (
        (detected_center_px, "detected center"),
        (taught_center_px, "taught center"),
        (gripper_center_px, "gripper center"),
    ):
        if len(value) != 2:
            raise ValueError(f"{label} requires two values")
    if not 0.05 < float(servo_z_m) < 0.6:
        raise ValueError("servo Z must be between 0.05 and 0.6 m")
    if approach_gripper_width_m is not None and not (
        0.0 <= float(approach_gripper_width_m) <= 0.07
    ):
        raise ValueError("approach gripper width must be between 0 and 0.07 m")
    updated = dict(config)
    grasp = dict(updated["grasp"])
    teaching = dict(grasp.get("teach_by_showing") or {})
    boxes = dict(teaching.get("boxes") or {})
    box = dict(boxes.get(str(box_id)) or {})
    slots = dict(box.get("slots") or {})
    bias = [
        float(taught_center_px[0]) - float(detected_center_px[0]),
        float(taught_center_px[1]) - float(detected_center_px[1]),
    ]
    slots[str(slot)] = {
        "servo_z_m": float(servo_z_m),
        "tcp_pose": [float(value) for value in tcp_pose],
        "detected_center_px": [float(value) for value in detected_center_px],
        "taught_center_px": [float(value) for value in taught_center_px],
        "gripper_center_px": [float(value) for value in gripper_center_px],
        "center_bias_px": bias,
    }
    if joint_rad is not None:
        slots[str(slot)]["joint_rad"] = [float(value) for value in joint_rad]
    box["slots"] = slots
    # The desired image coordinate is a property of the fixed camera/TCP
    # posture, not of one particular rack slot.  Keep it at box level so a
    # calibration made with E5 can be used for the other slots as well.
    box["servo_z_m"] = float(servo_z_m)
    box["servo_target_px"] = [
        float(taught_center_px[0]),
        float(taught_center_px[1]),
    ]
    box["servo_reference_slot"] = str(slot)
    box["servo_target_tcp_pose"] = [float(value) for value in tcp_pose]
    box["servo_center_bias_px"] = bias
    if servo_rpy is not None:
        box["servo_rpy"] = [float(value) for value in servo_rpy]
    if joint_rad is not None:
        box["servo_target_joint_rad"] = [
            float(value) for value in joint_rad
        ]
    boxes[str(box_id)] = box
    teaching["boxes"] = boxes
    grasp["teach_by_showing"] = teaching
    if approach_gripper_width_m is not None:
        # The fingers visible during teaching must have the same spacing used
        # by low-view grasp visual servo, otherwise its measured tool axis and
        # clearance no longer reproduce the taught image geometry.
        grasp["approach_gripper_width_m"] = float(approach_gripper_width_m)
    updated["grasp"] = grasp
    _save_config(path, updated)


def save_place_servo_z(
    path: str | Path,
    config: Mapping[str, Any],
    servo_z_m: float,
    horizontal_pitch_px: float | None = None,
    vertical_pitch_px: float | None = None,
) -> None:
    """Persist placement height and optional close-view grid pitch."""
    value = float(servo_z_m)
    if not 0.05 < value < 0.6:
        raise ValueError(
            "placement visual-servo Z must be between 0.05 and 0.6 m"
        )
    updated = dict(config)
    grasp = dict(updated["grasp"])
    grasp["place_servo_z_box_2_m"] = value
    updated["grasp"] = grasp
    if (horizontal_pitch_px is None) != (vertical_pitch_px is None):
        raise ValueError(
            "both placement grid pitches must be provided together"
        )
    if horizontal_pitch_px is not None:
        horizontal = float(horizontal_pitch_px)
        vertical = float(vertical_pitch_px)
        if not 5.0 < horizontal < 200.0 or not 5.0 < vertical < 200.0:
            raise ValueError(
                "placement grid pitches must be between 5 and 200 px"
            )
        servo = dict(updated.get("servo") or {})
        servo["placement_grid_expected_horizontal_pitch_px"] = horizontal
        servo["placement_grid_expected_vertical_pitch_px"] = vertical
        updated["servo"] = servo
    _save_config(path, updated)


def save_destination_grid_corners(
    path: str | Path,
    config: Mapping[str, Any],
    box_id: int,
    corners_px: list[list[float]],
) -> None:
    """Persist one fixed 10x10 slot-area quadrilateral in image pixels."""
    if int(box_id) not in (1, 2):
        raise ValueError("destination grid box must be 1 or 2")
    if len(corners_px) != 4 or any(len(point) != 2 for point in corners_px):
        raise ValueError("destination grid requires four 2D corners")
    values = [[float(value) for value in point] for point in corners_px]
    if any(not (-1e6 < value < 1e6) for point in values for value in point):
        raise ValueError("destination grid corners must be finite")
    updated = dict(config)
    perception = dict(updated["perception"])
    boxes = dict(perception.get("destination_grid_corners_px") or {})
    boxes[str(int(box_id))] = values
    perception["destination_grid_corners_px"] = boxes
    perception["destination_grid_mode"] = "fixed_homography"
    updated["perception"] = perception
    _save_config(path, updated)


def save_placement_slot_joint(
    path: str | Path,
    config: Mapping[str, Any],
    box_id: int,
    slot: str,
    joint_rad: list[float],
    tcp_pose: list[float],
) -> None:
    """Persist a manually aligned placement joint target for one slot."""
    if len(joint_rad) != 6 or len(tcp_pose) != 6:
        raise ValueError("placement slot calibration requires six joints and TCP values")
    updated = dict(config)
    grasp = dict(updated.get("grasp") or {})
    targets = dict(grasp.get("placement_slot_targets") or {})
    targets[f"{int(box_id)}:{str(slot).upper()}"] = {
        "joint_rad": [float(value) for value in joint_rad],
        "tcp_pose": [float(value) for value in tcp_pose],
    }
    grasp["placement_slot_targets"] = targets
    updated["grasp"] = grasp
    _save_config(path, updated)


def placement_slot_joint_target(
    config: Mapping[str, Any], box_id: int, slot: str,
) -> tuple[list[float], list[float] | None] | None:
    """Return saved joints and optional TCP pose for manual placement."""
    target = ((config.get("grasp") or {}).get("placement_slot_targets") or {}).get(
        f"{int(box_id)}:{str(slot).upper()}"
    )
    if not isinstance(target, Mapping):
        return None
    joints = target.get("joint_rad")
    pose = target.get("tcp_pose")
    if (not isinstance(joints, list) or len(joints) != 6
            or pose is not None and (not isinstance(pose, list) or len(pose) != 6)):
        raise ValueError(f"invalid saved placement target for {box_id}:{slot}")
    return ([float(value) for value in joints],
            None if pose is None else [float(value) for value in pose])


def reset_rack_box(
    path: str | Path,
    config: Mapping[str, Any],
    box_id: int,
) -> dict[str, Any]:
    """Reset rack geometry while retaining its shared image alignment point.

    Absolute TCP poses, joint seeds and planar registration belong to the
    previous rack location. The tube's desired image coordinate belongs to
    the camera/tool geometry and is retained independently of those poses.
    """
    updated = dict(config)
    rack_teaching = dict(updated["rack_teaching"])
    boxes = dict(rack_teaching.get("boxes") or {})
    boxes.pop(str(box_id), None)
    rack_teaching["boxes"] = boxes
    updated["rack_teaching"] = rack_teaching

    grasp = dict(updated.get("grasp") or {})
    teaching = dict(grasp.get("teach_by_showing") or {})
    taught_boxes = dict(teaching.get("boxes") or {})
    previous = taught_boxes.pop(str(box_id), None)
    if isinstance(previous, Mapping):
        point = previous.get("servo_target_px")
        reference_slot = previous.get("servo_reference_slot")
        if point is None and reference_slot is not None:
            slots = previous.get("slots") or {}
            reference = slots.get(str(reference_slot))
            if isinstance(reference, Mapping):
                point = reference.get("taught_center_px")
        if point is not None:
            # Keep only the pixel objective. Restoring the old reference TCP
            # would register the newly taught corners back to the old rack.
            preserved = {"servo_target_px": list(point)}
            if reference_slot is not None:
                preserved["servo_reference_slot"] = str(reference_slot)
            taught_boxes[str(box_id)] = preserved
    teaching["boxes"] = taught_boxes
    grasp["teach_by_showing"] = teaching
    updated["grasp"] = grasp
    _save_config(path, updated)
    return updated


def save_derived_rack_corner(
    path: str | Path,
    config: Mapping[str, Any],
    box_id: int,
    corner: str,
    tcp_pose: list[float],
) -> None:
    """Persist a geometric fourth corner without inventing a joint seed."""
    if len(tcp_pose) != 6:
        raise ValueError("derived rack corner requires six TCP values")
    updated = dict(config)
    rack_teaching = dict(updated["rack_teaching"])
    boxes = dict(rack_teaching.get("boxes") or {})
    box = dict(boxes.get(str(box_id)) or {})
    corners = dict(box.get("corners") or {})
    corners[str(corner)] = {
        "joint_rad": None,
        "tcp_pose": [float(value) for value in tcp_pose],
        "jacobian_condition": None,
        "derived": True,
    }
    box["corners"] = corners
    boxes[str(box_id)] = box
    rack_teaching["boxes"] = boxes
    updated["rack_teaching"] = rack_teaching
    _save_config(path, updated)
