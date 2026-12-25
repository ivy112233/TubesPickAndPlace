"""T_a_b maps column coordinates in frame b into frame a; lengths are metres."""

import warnings

import numpy as np
from scipy.spatial.transform import Rotation


def rigid(value):
    """Reject reflections, scaled rotations, nonfinite and malformed matrices."""
    value = np.asarray(value, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1., atol=1e-6)):
        raise ValueError("Expected a finite rigid 4x4 transform in metres")
    return value


def from_pose(pose):
    """Convert [x,y,z,roll,pitch,yaw]; R = Rz(yaw) Ry(pitch) Rx(roll)."""
    pose = np.asarray(pose, float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("Pose needs six finite values in metres/radians")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def pose_distance(first, second):
    """Return translation norm (m) and geodesic rotation distance (rad)."""
    first, second = rigid(first), rigid(second)
    return (float(np.linalg.norm(first[:3, 3] - second[:3, 3])),
            float(Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()))


def finite_vector(value, size, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} requires {size} finite values")
    return array.copy()


def vertical_tilt_rad(pose):
    """Return tool +Z tilt from base -Z."""
    return float(np.arccos(np.clip(-from_pose(pose)[2, 2], -1.0, 1.0)))


def euler_xyz(rotation):
    """Return an equivalent Euler representation at the pitch singularity."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
        return rotation.as_euler("xyz").tolist()
