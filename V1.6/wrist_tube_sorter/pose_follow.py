"""Smooth Cartesian pose interpolation for target-visible wrist motion."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np


def _rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _matrix_rpy(matrix: np.ndarray) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    horizontal = math.hypot(value[0, 0], value[1, 0])
    pitch = math.atan2(-value[2, 0], horizontal)
    if horizontal > 1e-8:
        roll = math.atan2(value[2, 1], value[2, 2])
        yaw = math.atan2(value[1, 0], value[0, 0])
    else:
        roll = math.atan2(-value[1, 2], value[1, 1])
        yaw = 0.0
    return np.asarray([roll, pitch, yaw], dtype=np.float64)


def interpolate_tcp_path(
    start_pose: Sequence[float],
    target_pose: Sequence[float],
    translation_step_m: float,
    rotation_step_rad: float,
) -> list[np.ndarray]:
    """Return geodesic-orientation Cartesian waypoints excluding the start."""
    start = np.asarray(start_pose, dtype=np.float64)
    target = np.asarray(target_pose, dtype=np.float64)
    if start.shape != (6,) or target.shape != (6,):
        raise ValueError("both TCP poses must contain six values")
    if translation_step_m <= 0.0 or rotation_step_rad <= 0.0:
        raise ValueError("pose interpolation steps must be positive")
    start_rotation = _rpy_matrix(start[3:])
    target_rotation = _rpy_matrix(target[3:])
    relative = start_rotation.T @ target_rotation
    rotation_vector, _ = cv2.Rodrigues(relative)
    rotation_vector = rotation_vector.reshape(3)
    translation = float(np.linalg.norm(target[:3] - start[:3]))
    rotation = float(np.linalg.norm(rotation_vector))
    count = max(
        1,
        int(math.ceil(translation / float(translation_step_m))),
        int(math.ceil(rotation / float(rotation_step_rad))),
    )
    waypoints = []
    for index in range(1, count + 1):
        fraction = index / count
        xyz = (1.0 - fraction) * start[:3] + fraction * target[:3]
        increment, _ = cv2.Rodrigues(fraction * rotation_vector)
        rpy = _matrix_rpy(start_rotation @ increment)
        waypoints.append(np.concatenate([xyz, rpy]))
    return waypoints

