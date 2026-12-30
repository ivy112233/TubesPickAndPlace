"""Conservative interiors of the PiPER-X arm and stock gripper for top-view masking."""
import cv2
import numpy as np
from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh

from common.geometry import from_pose


# Centreline samples in the SDK's link frames, in mm: x, y, z, inner radius.
# Based on the PiPER-X link3, link4 and gripper_base meshes and checked against
# the B-arm recording. Deliberately leave the fingers and the gap between the
# wrist housing and gripper unprotected: the operator can appear in that gap.
_LINK3 = ((88, -15, 1, 14), (162, -9, 5, 12), (210, -5, 6, 11),
          (238, -2, 4, 16), (273, 0, 1, 23))
_LINK4 = ((20, -9, -3, 12), (29, -29, -2, 12), (40, -54, 0, 13),
          (56, -56, 0, 16), (68, -56, 0, 14))
_GRIPPER = ((14, 0, 23, 10), (15, -4, 47, 13), (10, -13, 54, 14),
            (0, -34, 55, 12), (0, -53, 55, 7))
_MM = np.asarray(_LINK3 + _LINK4 + _GRIPPER, dtype=float)
_ARM_END = len(_LINK3) + len(_LINK4)
_ANGLES = np.arange(16) * (2 * np.pi / 16)
_RING = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1)


def centers(joints):
    """Use the same SDK modified-DH offsets as piper_x_flange_fk, in metres."""
    mdh = get_mdh("piper_x")
    result = []
    for index, samples in ((3, _LINK3), (4, _LINK4), (6, _GRIPPER)):
        transform = from_pose(fk_from_mdh(mdh[:index], list(joints[:index])))
        local = np.asarray(samples, dtype=float)[:, :3] * .001
        result.append(local @ transform[:3, :3].T + transform[:3, 3])
    return np.concatenate(result)


def protect(stencil, joints, geometry):
    """Clear only the interior of each projected segment. Never bridge the two parts."""
    points = centers(joints)
    depth = points @ geometry.transform[2, :3] + geometry.t[2]
    if np.any(depth <= _MM[:, 3] * .001):
        return  # Invalid camera geometry: keep the full hand mask.
    uv = geometry.project(np.zeros(3), points)
    radius = .001 * _MM[:, 3] * min(geometry.k[0, 0], geometry.k[1, 1]) / depth
    rings = np.rint(uv[:, None, :] + radius[:, None, None] * _RING).astype(np.int32)
    for part in (rings[:_ARM_END], rings[_ARM_END:]):
        for start, end in zip(part, part[1:]):
            hull = cv2.convexHull(np.vstack((start, end)))
            cv2.fillConvexPoly(stencil, hull, 0)
