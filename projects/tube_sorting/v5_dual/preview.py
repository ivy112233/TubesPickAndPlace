"""Kinematic planning only, with no camera, driver or device owner."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from ppo import live, vision
from ppo.policy_io import Reading, Registration, ga
from tube_sorting.common.workflow.central_auto import OPEN_WIDTH_M
from tube_sorting.common.workflow.types import RobotSnapshot
from . import placement
from .route import Route


def locate(survey, pair: tuple[str, str], base_profile: dict, start: Reading) -> tuple:
    survey.pair = pair
    survey.marks = vision.select_side(survey.side_fields, pair)
    ref, profile = live.geometry(survey, base_profile)
    return Registration(survey, ref, start.pose), profile


class PlanOnly:
    def __init__(self, width: float, profile: dict):
        self.width = width
        self.profile = profile
        self.segments = []

    def record(self, kind: str, **fields) -> None:
        if kind == "segment":
            self.segments.append(fields)

    def stationary(self, state: Reading) -> Reading:
        return state

    def issue(self, k, q, p, pct, feedback) -> None:
        # Motion.send has already computed FK and checked joint margins,
        # workspace and slew for this tick. No feedback is simulated in planning.
        pass

    def settle(self, p: np.ndarray, q: np.ndarray, check) -> Reading:
        return Reading(p.copy(), q.copy(), self.width, 0.)


def nominal_path(cfg, reg: Registration, profile: dict, start: Reading) -> dict:
    """Plan the nominal geometry before pickup, without manufacturing actor input."""
    io = PlanOnly(start.width, profile)
    route = Route(cfg, deepcopy(reg), start, io)
    route.sweep(0, "approach", to_observation=False)
    route.move("source_view", reg.centres[0], route.heights[0, 0])
    route.gate.source_checked = True
    route.move("pick_K1", reg.centres[0], route.heights[0, 1])
    grip_z = route.heights[0, 2]
    route.move("pick_K2", reg.centres[0], grip_z)
    route.gate.closed = True
    io.width = profile["held_width_m"]
    route.move("lift", reg.centres[0], grip_z + .0366)
    route.gate.lifted = True
    route.move("rise", reg.centres[0], reg.carry_m)
    route.sweep(0, "back", to_observation=True)
    ga.verify_observation_pose(cfg, route.current.pose, route.current.q)
    route.gate.transport = True
    route.sweep(1, "leave", to_observation=False)
    route.gate.arrived = True
    route.move("place_K1", reg.centres[1], route.heights[1, 1])
    route.move("place_K2", reg.centres[1], reg.align_m)
    route.correct(1, 2, np.zeros(3))
    r = route.current
    snap = RobotSnapshot(r.q, r.pose, io.width, r.stamp)
    _, plan = placement.prepare(cfg, profile, snap, route.insert_xy)
    io.width = OPEN_WIDTH_M
    pose = np.r_[route.insert_xy, plan["high_z_m"], route.reg.down]
    q = route.ik.solve(pose, [r.q], continuity_seed=r.q)
    route.return_empty(Reading(pose, q, io.width, 0.))
    ga.verify_start(cfg, route.current.pose, route.current.q, io.width)
    return dict(pair=reg.pair, centres_m=reg.centres, camera_planes_m=route.heights,
                segments=io.segments, motion=route.report(), insertion=plan,
                kind="nominal_kinematics", collision_certified=False)
