"""Small Piper-X kinematic quality checks used before Cartesian grasping."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cv2
import numpy as np


def rotation_error_rad(first_rpy: Sequence[float], second_rpy: Sequence[float]) -> float:
    """Return the geodesic angle between two RPY orientations."""
    relative = _rotation_matrix(first_rpy) @ _rotation_matrix(second_rpy).T
    rotation_vector, _ = cv2.Rodrigues(relative)
    return float(np.linalg.norm(rotation_vector))


def vertical_pose(pose: Sequence[float]) -> np.ndarray:
    """Keep XYZ/yaw, with flange +Z pointing vertically down in the base frame."""
    from ..workflow.types import finite_vector
    target = finite_vector(pose, 6, "vertical flange pose").copy()
    target[3:5] = [np.pi, 0.]
    return target


def vertical_tilt_rad(pose: Sequence[float]) -> float:
    """Return downward tool-axis tilt, independent of yaw or +/-pi RPY wrapping."""
    from ..workflow.types import finite_vector
    measured = finite_vector(pose, 6, "flange feedback")
    return float(np.arccos(np.clip(-_rotation_matrix(measured[3:])[2, 2], -1., 1.)))


def solve_inverse_kinematics(
    target_pose: Sequence[float],
    seed_joint_rad: Sequence[float],
    forward_kinematics: Callable[[list[float]], Sequence[float]],
    joint_limits_rad: Sequence[Sequence[float]],
    characteristic_length_m: float = 0.25,
    position_tolerance_m: float = 0.0005,
    orientation_tolerance_rad: float = 0.005,
) -> np.ndarray:
    """Solve one bounded six-axis IK target from a taught branch seed."""
    try:
        from scipy.optimize import least_squares
    except ImportError as error:
        raise RuntimeError("SciPy is required for theoretical-pose IK") from error
    target = np.asarray(target_pose, dtype=np.float64)
    seed = np.asarray(seed_joint_rad, dtype=np.float64)
    limits = np.asarray(joint_limits_rad, dtype=np.float64)
    if target.shape != (6,) or seed.shape != (6,):
        raise ValueError("IK target and seed must each contain six values")
    if limits.shape != (6, 2):
        raise ValueError("IK joint limits must have shape (6, 2)")
    if not np.isfinite(target).all() or not np.isfinite(seed).all():
        raise ValueError("IK target and seed must contain finite values")
    if not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("IK joint limits are invalid")
    target_rotation = _rotation_matrix(target[3:])

    def residual(joints: np.ndarray) -> np.ndarray:
        pose = np.asarray(forward_kinematics(joints.tolist()), dtype=np.float64)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise ValueError("forward kinematics returned an invalid pose")
        relative = _rotation_matrix(pose[3:]) @ target_rotation.T
        rotation_vector, _ = cv2.Rodrigues(relative)
        return np.concatenate(
            [
                pose[:3] - target[:3],
                float(characteristic_length_m) * rotation_vector.reshape(3),
            ]
        )

    margin = 1e-6
    solution = least_squares(
        residual,
        np.clip(seed, limits[:, 0] + margin, limits[:, 1] - margin),
        bounds=(limits[:, 0] + margin, limits[:, 1] - margin),
        x_scale="jac",
        max_nfev=1000,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    joints = np.asarray(solution.x, dtype=np.float64)
    achieved = np.asarray(forward_kinematics(joints.tolist()), dtype=np.float64)
    position_error = float(np.linalg.norm(achieved[:3] - target[:3]))
    orientation_error = rotation_error_rad(achieved[3:], target[3:])
    if (
        not solution.success
        or position_error > float(position_tolerance_m)
        or orientation_error > float(orientation_tolerance_rad)
    ):
        raise RuntimeError(
            "theoretical-pose IK failed: success=%s position_error_m=%.6f "
            "orientation_error_rad=%.6f"
            % (solution.success, position_error, orientation_error)
        )
    return joints


def _rotation_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Return ``Rz(yaw) @ Ry(pitch) @ Rx(roll)`` for one RPY triple."""
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def numerical_jacobian_condition(
    joint_rad: Sequence[float],
    forward_kinematics: Callable[[list[float]], Sequence[float]],
    characteristic_length_m: float = 0.25,
    epsilon_rad: float = 1e-5,
) -> float:
    """Estimate the dimensionless six-axis Jacobian condition number.

    Translational rows are measured in metres/radian. Angular rows are scaled
    by one arm-sized characteristic length so translation and rotation have
    comparable influence on the singular-value test.
    """
    joints = np.asarray(joint_rad, dtype=np.float64)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError("joint_rad must contain six finite values")
    if characteristic_length_m <= 0.0 or epsilon_rad <= 0.0:
        raise ValueError("Jacobian scales must be positive")
    jacobian = np.zeros((6, 6), dtype=np.float64)
    for index in range(6):
        plus = joints.copy()
        minus = joints.copy()
        plus[index] += epsilon_rad
        minus[index] -= epsilon_rad
        pose_plus = np.asarray(forward_kinematics(plus.tolist()), dtype=np.float64)
        pose_minus = np.asarray(
            forward_kinematics(minus.tolist()), dtype=np.float64
        )
        if pose_plus.shape != (6,) or pose_minus.shape != (6,):
            raise ValueError("forward kinematics must return a six-value pose")
        jacobian[:3, index] = (
            pose_plus[:3] - pose_minus[:3]
        ) / (2.0 * epsilon_rad)
        rotation_delta = _rotation_matrix(pose_plus[3:]) @ _rotation_matrix(
            pose_minus[3:]
        ).T
        rotation_vector, _ = cv2.Rodrigues(rotation_delta)
        jacobian[3:, index] = (
            characteristic_length_m
            * rotation_vector.reshape(3)
            / (2.0 * epsilon_rad)
        )
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    if singular_values[-1] <= 1e-9:
        return float("inf")
    return float(singular_values[0] / singular_values[-1])
