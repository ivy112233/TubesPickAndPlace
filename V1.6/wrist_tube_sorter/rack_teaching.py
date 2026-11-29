"""Four-corner rack teaching and Cartesian bilinear interpolation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .perception import ROW_LABELS


CORNER_SLOTS = ("A1", "A10", "K1", "K10")
CORNER_COORDINATES = {
    "A1": (0.0, 0.0),
    "A10": (1.0, 0.0),
    "K1": (0.0, 1.0),
    "K10": (1.0, 1.0),
}


def slot_fraction(slot: str) -> tuple[float, float]:
    """Return column and row interpolation fractions for an A1..K10 slot."""
    name = str(slot).upper()
    if len(name) < 2 or name[0] not in ROW_LABELS:
        raise ValueError(f"invalid rack slot: {slot}")
    try:
        column = int(name[1:])
    except ValueError as error:
        raise ValueError(f"invalid rack slot: {slot}") from error
    if not 1 <= column <= 10:
        raise ValueError(f"invalid rack slot: {slot}")
    return (column - 1) / 9.0, ROW_LABELS.index(name[0]) / 9.0


def angular_distance(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the largest wrapped component-wise RPY distance."""
    first_value = np.asarray(first, dtype=np.float64)
    second_value = np.asarray(second, dtype=np.float64)
    if first_value.shape != (3,) or second_value.shape != (3,):
        raise ValueError("both orientations must contain three values")
    delta = (first_value - second_value + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(delta)))


def _corner_pose(corners: Mapping[str, object], name: str) -> np.ndarray:
    entry = corners.get(name)
    if not isinstance(entry, Mapping):
        raise RuntimeError(f"rack corner {name} has not been taught")
    pose = np.asarray(entry.get("tcp_pose"), dtype=np.float64)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise RuntimeError(f"rack corner {name} has an invalid TCP pose")
    return pose


def validate_box_teaching(
    box_teaching: Mapping[str, object],
    orientation_tolerance_rad: float,
) -> None:
    """Require four corners with one repeatable diagonal gripper orientation."""
    corners = box_teaching.get("corners")
    if not isinstance(corners, Mapping):
        raise RuntimeError("rack has no corner teaching")
    poses = [_corner_pose(corners, name) for name in CORNER_SLOTS]
    reference = np.asarray(box_teaching.get("diagonal_rpy"), dtype=np.float64)
    if reference.shape != (3,) or not np.isfinite(reference).all():
        raise RuntimeError("rack diagonal orientation has not been taught")
    for name, pose in zip(CORNER_SLOTS, poses):
        difference = angular_distance(pose[3:], reference)
        if difference > float(orientation_tolerance_rad):
            raise RuntimeError(
                f"rack corner {name} orientation differs from the taught "
                f"diagonal by {difference:.4f} rad"
            )


def interpolate_pregrasp_pose(
    box_teaching: Mapping[str, object],
    slot: str,
    orientation_tolerance_rad: float,
) -> np.ndarray:
    """Interpolate XYZ from four corners and keep the taught diagonal RPY."""
    validate_box_teaching(box_teaching, orientation_tolerance_rad)
    corners = box_teaching["corners"]
    a1 = _corner_pose(corners, "A1")
    a10 = _corner_pose(corners, "A10")
    k1 = _corner_pose(corners, "K1")
    k10 = _corner_pose(corners, "K10")
    u, v = slot_fraction(slot)
    xyz = (
        (1.0 - u) * (1.0 - v) * a1[:3]
        + u * (1.0 - v) * a10[:3]
        + (1.0 - u) * v * k1[:3]
        + u * v * k10[:3]
    )
    rpy = np.asarray(box_teaching["diagonal_rpy"], dtype=np.float64)
    return np.concatenate([xyz, rpy])


def nearest_corner(slot: str) -> str:
    """Return the closest taught corner in normalized rack coordinates."""
    u, v = slot_fraction(slot)
    return min(
        CORNER_COORDINATES,
        key=lambda name: (u - CORNER_COORDINATES[name][0]) ** 2
        + (v - CORNER_COORDINATES[name][1]) ** 2,
    )


def nearest_corner_joint_target(
    box_teaching: Mapping[str, object], slot: str
) -> tuple[str, np.ndarray]:
    """Return the nearest corner name and its recorded six-joint branch seed."""
    corners = box_teaching.get("corners")
    if not isinstance(corners, Mapping):
        raise RuntimeError("rack has no corner teaching")
    u, v = slot_fraction(slot)
    available = []
    for name, coordinates in CORNER_COORDINATES.items():
        entry = corners.get(name)
        if not isinstance(entry, Mapping):
            continue
        joints = np.asarray(entry.get("joint_rad"), dtype=np.float64)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            continue
        distance = (u - coordinates[0]) ** 2 + (v - coordinates[1]) ** 2
        available.append((distance, name, joints))
    if not available:
        raise RuntimeError("rack has no measured corner joint branch seed")
    _, name, joints = min(available, key=lambda value: value[0])
    return name, joints


def derive_missing_corner_pose(
    corners: Mapping[str, object],
    missing_corner: str,
    diagonal_rpy: Sequence[float],
) -> np.ndarray:
    """Complete one rectangular rack corner from the other three TCP points."""
    formulas = {
        "A1": ("A10", "K1", "K10"),
        "A10": ("A1", "K10", "K1"),
        "K1": ("A1", "K10", "A10"),
        "K10": ("A10", "K1", "A1"),
    }
    if missing_corner not in formulas:
        raise ValueError(f"invalid rack corner: {missing_corner}")
    first, second, subtract = formulas[missing_corner]
    xyz = (
        _corner_pose(corners, first)[:3]
        + _corner_pose(corners, second)[:3]
        - _corner_pose(corners, subtract)[:3]
    )
    rpy = np.asarray(diagonal_rpy, dtype=np.float64)
    if rpy.shape != (3,) or not np.isfinite(rpy).all():
        raise ValueError("diagonal RPY must contain three finite values")
    return np.concatenate([xyz, rpy])


def corner_closure_error(
    corners: Mapping[str, object],
    corner: str,
    candidate_tcp_pose: Sequence[float],
) -> tuple[float, np.ndarray] | None:
    """Return XY parallelogram error when the other three corners exist."""
    formulas = {
        "A1": ("A10", "K1", "K10"),
        "A10": ("A1", "K10", "K1"),
        "K1": ("A1", "K10", "A10"),
        "K10": ("A10", "K1", "A1"),
    }
    if corner not in formulas:
        raise ValueError(f"invalid rack corner: {corner}")
    first, second, subtract = formulas[corner]
    if any(not isinstance(corners.get(name), Mapping) for name in (first, second, subtract)):
        return None
    expected = (
        _corner_pose(corners, first)[:2]
        + _corner_pose(corners, second)[:2]
        - _corner_pose(corners, subtract)[:2]
    )
    candidate = np.asarray(candidate_tcp_pose, dtype=np.float64)
    if candidate.shape != (6,) or not np.isfinite(candidate).all():
        raise ValueError("candidate TCP pose must contain six finite values")
    return float(np.linalg.norm(candidate[:2] - expected)), expected
