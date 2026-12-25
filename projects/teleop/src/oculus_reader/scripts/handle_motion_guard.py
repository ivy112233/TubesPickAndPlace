"""Pure helpers for detecting unsafe controller pose jumps."""

import math

import numpy as np


def handle_pose_is_stale(
    last_arrival_s: float | None,
    now_s: float,
    timeout_s: float,
) -> bool:
    """Report whether the controller pose stream is missing or too old."""
    if last_arrival_s is None:
        return True
    age_s = float(now_s) - float(last_arrival_s)
    return not math.isfinite(age_s) or age_s < 0.0 or age_s > timeout_s


def translation_step_metres(previous: np.ndarray, current: np.ndarray) -> float:
    """Return the translation distance between two controller poses."""
    previous_matrix = np.asarray(previous, dtype=float)
    current_matrix = np.asarray(current, dtype=float)
    if (
        previous_matrix.shape != (4, 4)
        or current_matrix.shape != (4, 4)
        or not np.all(np.isfinite(previous_matrix))
        or not np.all(np.isfinite(current_matrix))
    ):
        return math.inf

    return float(
        np.linalg.norm(current_matrix[:3, 3] - previous_matrix[:3, 3])
    )


def handle_translation_step_exceeds_limit(
    previous: np.ndarray,
    current: np.ndarray,
    max_translation_step_m: float,
) -> tuple[bool, float]:
    """Report whether one controller translation step exceeds its safety limit."""
    translation_step = translation_step_metres(previous, current)
    return translation_step > max_translation_step_m, translation_step


def rotation_step_radians(previous: np.ndarray, current: np.ndarray) -> float:
    """Return the shortest rotation angle between two controller poses."""
    previous_matrix = np.asarray(previous, dtype=float)
    current_matrix = np.asarray(current, dtype=float)
    if (
        previous_matrix.shape != (4, 4)
        or current_matrix.shape != (4, 4)
        or not np.all(np.isfinite(previous_matrix))
        or not np.all(np.isfinite(current_matrix))
    ):
        return math.inf

    previous_rotation = previous_matrix[:3, :3]
    current_rotation = current_matrix[:3, :3]
    if (
        not np.allclose(
            previous_rotation.T @ previous_rotation,
            np.eye(3),
            atol=1e-5,
        )
        or not np.allclose(
            current_rotation.T @ current_rotation,
            np.eye(3),
            atol=1e-5,
        )
        or not math.isclose(
            float(np.linalg.det(previous_rotation)),
            1.0,
            abs_tol=1e-5,
        )
        or not math.isclose(
            float(np.linalg.det(current_rotation)),
            1.0,
            abs_tol=1e-5,
        )
    ):
        return math.inf

    relative = previous_rotation.T @ current_rotation
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.acos(cosine))


def handle_pose_step_exceeds_limits(
    previous: np.ndarray,
    current: np.ndarray,
    max_translation_step_m: float,
    max_rotation_step_rad: float,
) -> tuple[bool, float, float]:
    """Check translation and shortest-angle rotation for one input sample."""
    translation_step = translation_step_metres(previous, current)
    rotation_step = rotation_step_radians(previous, current)
    exceeded = (
        translation_step > max_translation_step_m
        or rotation_step > max_rotation_step_rad
    )
    return exceeded, translation_step, rotation_step
