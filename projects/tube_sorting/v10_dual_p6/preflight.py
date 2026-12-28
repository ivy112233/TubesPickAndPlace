"""Static IK and clearance checks only. No driver, no synthetic camera or physics."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
from ppo.policy_io import Reading, ga
from tube_sorting.common.kinematics.kinematics import vertical_pose
from tube_sorting.common.pressing.placement_press import press_plan
from tube_sorting.common.workflow import central_insert as insert
from tube_sorting.common.workflow.types import RobotSnapshot
from v5_dual import placement
from v5_dual.preview import PlanOnly

from .controller import Cycle, Prepared
from .frames import j4_margin_mm
from .policy import YAW, Policy


def press_path(planner, ctx: dict, released: RobotSnapshot) -> tuple[list, RobotSnapshot]:
    """Start from the release feedback; the original insertion module checks all three legs."""
    post = insert._press_context(planner, ctx, released)
    points = press_plan(
        vertical_pose(released.tcp_pose),
        released.tcp_pose,
        {"flange_z_m": insert.PRESS_Z_M, "lift_m": insert.LIFT_COMMAND_M},
    )
    rows = []
    previous = released
    for name, target in points:
        segment = insert._plan(planner, previous, post, target[2])
        path = np.array(segment["tcp_path"])
        rows.append(
            {
                "name": name,
                "start_pose": previous.tcp_pose,
                "end_pose": path[-1],
                "joint_margin_rad": segment["minimum_joint_limit_margin_rad"],
                "max_command_xy_change_mm": float(
                    np.linalg.norm(path[:, :2] - released.tcp_pose[:2], axis=1).max() * 1000
                ),
            }
        )
        previous = replace(
            previous, joint_rad=np.asarray(segment["joint_path"][-1]), tcp_pose=path[-1]
        )
    return rows, previous


def nominal(cfg, prepared: Prepared, start: Reading, policy: Policy) -> dict:
    """Check the same station corridors without treating a planned knot as attained on hardware."""
    plan = deepcopy(prepared)
    profile, reg = plan.profile, plan.reg
    io = PlanOnly(start.width, profile)
    route = Cycle(cfg, plan, start, io, policy)
    route.approach()
    route.gate.source_checked = True
    route.move("pick_K1", reg.centres[0], route.heights[0, 1])
    grip_z = route.heights[0, 2]
    # Apply the same nominal K1 descent as the live controller. The centre
    # used to test the stopped pose is still grip_z.
    command = plan.planes.correction(
        0,
        1,
        route.current.pose,
        np.zeros(3),
        route.rotations[0],
        straight_pick=plan.optics is not None,
    )
    command_z = command["target_z_m"]
    route.move("pick_K2", reg.centres[0], command_z)
    route.gate.closed = True
    io.width = profile["held_width_m"]
    route.move("lift", reg.centres[0], command_z + 0.0366)
    route.gate.lifted = True
    route.move("rise", reg.centres[0], reg.carry_m)
    route.sweep(0, "back", to_observation=True)
    ga.verify_observation_pose(cfg, route.current.pose, route.current.q)
    route.gate.transport = True
    route.sweep(1, "leave", to_observation=False)
    route.gate.arrived = True
    if plan.planes.low:
        route.move("low_first_view", reg.centres[1], route.heights[1, 0])
    route.move("place_K1", reg.centres[1], route.heights[1, 1])
    destination = plan.planes.correction(
        1, 1, route.current.pose, np.zeros(3), route.rotations[1],
        straight_place=YAW[reg.pair[1]] == 0,
    )
    route.move("place_K2", reg.centres[1], destination["target_z_m"])
    route.correct(1, 2, np.zeros(3))
    current = route.current
    snap = RobotSnapshot(current.q, current.pose, io.width, current.stamp)
    ctx, approach = placement.prepare(cfg, profile, snap, route.insert_xy)
    bottom = replace(
        snap,
        tcp_pose=np.array(approach["down"]["tcp_path"][-1]),
        joint_rad=np.array(approach["down"]["joint_path"][-1]),
    )
    legs, last = press_path(ga.Transport(ga.PiperModel(cfg), cfg), ctx, bottom)
    io.width = insert.OPEN_WIDTH_M
    route.return_empty(Reading(last.tcp_pose, last.joint_rad, io.width, 0.0))
    ga.verify_start(cfg, route.current.pose, route.current.q, io.width)
    gauge = profile["rack_batch"]
    span = np.asarray(profile["tube_length_range_m"])
    depth = (
        span
        + profile["reference_close_z_m"]
        + gauge["target_grid_m"][2]
        - gauge["source_top_m"][2]
        - insert.RELEASE_Z_M
    )
    nominal_depth = depth + grip_z - profile["reference_close_z_m"]
    return {
        "kind": "nominal_kinematics_only",
        "pair": reg.pair,
        "centres_m": reg.centres,
        "network_levels_mm": plan.planes.levels_mm,
        "camera_planes_m": route.heights,
        "low_approach": plan.planes.low,
        "j4_trim_margin_mm": plan.trim_margin_mm,
        "source_j4_margin_mm": j4_margin_mm(cfg, reg, start, 0),
        "segments": io.segments,
        "motion": route.report(),
        "release_m": bottom.tcp_pose,
        "place_goal_z_mm": 1000 * destination["target_z_m"],
        "place_bias_mm": destination["descent_bias_mm"],
        "place_grid_xy_mm": plan.place.grid.centres[1] * 1000,
        "place_aim_xy_mm": reg.centres[1] * 1000,
        "crossing_z_mm": 1000 * gauge["crossing_z_m"],
        "reference_close_z_mm": 1000 * profile["reference_close_z_m"],
        "nominal_close_z_mm": 1000 * grip_z,
        "descent_goal_z_mm": 1000 * command_z,
        "descent_bias_mm": command["descent_bias_mm"],
        "length_interval_mm": 1000 * span,
        "source_mouth_z_mm": 1000 * gauge["source_top_m"][2],
        "target_grid_z_mm": 1000 * gauge["target_grid_m"][2],
        "no_slip_depth_reference_mm": 1000 * depth,
        "no_slip_depth_nominal_mm": 1000 * nominal_depth,
        "press": legs,
        "jaw_commands_m": {
            "alignment": insert.OPEN_WIDTH_M,
            "grip": profile["grip_width_m"],
            "release": insert.RELEASE_WIDTH_M,
            "reclose": 0.0,
        },
        "sequence": [
            "insert",
            "release",
            "lift_after_release",
            "close_for_press",
            "press_down",
            "press_retreat",
            "reopen_after_press",
        ],
        "hardware_operated": False,
        "collision_certified": False,
        "seating_verified": False,
    }
