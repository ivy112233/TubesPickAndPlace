"""Analytical grasp travel: high-pose MoveJ, then one MoveJ to servo height."""

import numpy as np

from tube_sorting.common.recording.storage import json_value
from tube_sorting.common.kinematics.model import PiperModel
from tube_sorting.common.motion.service import Transport
from tube_sorting.common.workflow.types import finite_vector, slot_indices
from tube_sorting.common.workflow.errors import TaskError


def plan_approach(config, settings, current, target):
    """Solve the high joint endpoint and precheck the following vertical path.

    Keep the established high and low endpoints, solving each analytically.
    Joint samples are diagnostic only, never intermediate motion commands
    or a certified SDK/collision trajectory.
    """
    planner = Transport(PiperModel(config), config)
    low = finite_vector(target["target_flange_pose_m_rad"], 6, "grasp approach")
    high = low.copy()
    high[2] += settings["grasp"]["tracking_high_above_approach_m"]
    row, col = slot_indices(target["slot"])
    corners = config["rack_teaching"]["boxes"]["1"]["corners"]
    available = [(name, corner) for name, corner in corners.items()
                 if corner.get("joint_rad") is not None]
    available.sort(key=lambda item: np.linalg.norm(
        np.asarray(slot_indices(item[0])) - [row, col]))
    seeds = [current.joint_rad] + [corner["joint_rad"] for _, corner in available]
    high_q = planner.ik.solve(high, seeds)
    count = max(1, int(np.ceil(np.max(np.abs(high_q-current.joint_rad)) / .05)))
    joint_samples = np.linspace(current.joint_rad, high_q, count + 1)
    nominal_poses = np.asarray([planner.hardware.fk(q) for q in joint_samples])
    poses, joints = planner.ik.path(high, low, high_q)
    limits = np.asarray(config["arm"]["joint_limits_rad"])
    all_joints = np.vstack([joint_samples, joints])
    if (not np.isfinite(all_joints).all() or np.any(all_joints < limits[:, 0])
            or np.any(all_joints > limits[:, 1])):
        raise TaskError("motion", "joint_limit", "Grasp approach exceeds joint limits")
    return json_value({
        "kind": "grasp_eaik_movej_high_then_movej_down", "motion_backend": "eaik_movej",
        "command_reference": "piper_flange", "collision_certified": False,
        "high_flange_pose_m_rad": high, "high_joint_target_rad": high_q,
        "start_joint_rad": current.joint_rad,
        "nominal_joint_path": joint_samples,
        "nominal_joint_path_flange_poses": nominal_poses,
        "joint_path_is_sdk_trajectory": False,
        "segments": [{"start_tcp": high, "tcp_path": poses, "joint_path": joints}],
        "sample_count": len(all_joints),
        "minimum_joint_limit_margin_rad": float(np.minimum(
            all_joints-limits[:, 0], limits[:, 1]-all_joints).min()),
    })
