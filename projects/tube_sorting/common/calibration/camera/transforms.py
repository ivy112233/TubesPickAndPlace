"""T_a_b maps column coordinates in frame b into frame a; lengths are metres."""

import numpy as np
from scipy.spatial.transform import Rotation


from common.geometry import from_pose, pose_distance, rigid


def inverse(value):
    value = rigid(value)
    result = np.eye(4)
    result[:3, :3] = value[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ value[:3, 3]
    return result


def transform_points(transform, points):
    transform = rigid(transform)
    points = np.asarray(points, float)
    if points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("Points must contain finite xyz coordinates")
    return points @ transform[:3, :3].T + transform[:3, 3]


def mean_transform(values):
    values = np.asarray([rigid(value) for value in values])
    result = np.eye(4)
    result[:3, :3] = Rotation.from_matrix(values[:, :3, :3]).mean().as_matrix()
    result[:3, 3] = values[:, :3, 3].mean(axis=0)
    return result
