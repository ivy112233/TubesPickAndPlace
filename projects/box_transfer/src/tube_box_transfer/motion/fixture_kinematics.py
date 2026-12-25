"""Piper X kinematics and motion settings for the fixed box fixture."""

import math

import numpy as np
from scipy.spatial.transform import Rotation
from common.kinematics import EaikIK, piper_x_flange_fk
from common.geometry import euler_xyz
from common.trajectory import plan_line

from .tool import TCP_TRANSLATION_M

TCP_OFFSET = (*TCP_TRANSLATION_M, 0.0, 0.0, 0.0)
POSITION_TOLERANCE_M = 0.003
ORIENTATION_TOLERANCE_RAD = math.radians(2)
LINE_SPEED_M_S = 0.0075
FIXTURE_SPEED_M_S = {"P1": 0.014, "P2": 0.012, "P4": 0.024, "P5": 0.028}
LINE_RATE_HZ = 30.0
LINE_LEAD_M = 0.001


def tcp_pose(point):
    return [*point.xyz_m, *euler_xyz(Rotation.from_quat(point.quat_xyzw))]


def offset_pose(pose, offset_z_m):
    rotation = Rotation.from_euler("xyz", pose[3:])
    xyz = np.asarray(pose[:3]) + rotation.apply([0.0, 0.0, offset_z_m])
    return [*xyz.tolist(), *pose[3:]]


def fixture_ik(joint_limits):
    return EaikIK(
        {
            "arm": {"joint_limits_rad": list(joint_limits.values())},
            "transport": {
                "ik_position_tolerance_m": 0.0005,
                "ik_orientation_tolerance_rad": 0.005,
            },
        },
        piper_x_flange_fk(),
    )


def fixture_line(solver, start, goal, seed):
    return plan_line(
        solver, tcp_pose(start), tcp_pose(goal), seed,
        to_flange=lambda pose: offset_pose(pose, -TCP_OFFSET[2]),
        to_tcp=lambda pose: offset_pose(pose, TCP_OFFSET[2]),
        speed_m_s=FIXTURE_SPEED_M_S.get(goal.name, LINE_SPEED_M_S), rate_hz=LINE_RATE_HZ, acceleration_s=0.5,
        # P1 can settle 0.8 mm behind a command with a 1 mm lead cap.
        # Fine targets (0.06 mm on P1, 0.20 mm on P2) fit under the lead cap.
        waypoint_subdivisions={"P1": 8, "P2": 2}.get(goal.name, 1),
        position_tolerance_m=POSITION_TOLERANCE_M,
        orientation_tolerance_rad=ORIENTATION_TOLERANCE_RAD,
    )
