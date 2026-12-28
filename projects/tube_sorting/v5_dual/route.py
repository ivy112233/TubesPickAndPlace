"""V5 Cartesian corrections and the two joint sweeps through the real OBS3."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import json
from math import ceil

import numpy as np
from scipy.spatial.transform import Rotation
from tube_sorting.common.motion.service import linear_samples
from ppo import motion
from ppo.control import TIP
from ppo.policy_io import Reading, Registration, ga, require, tool_xyz, wrap
from ppo.spline import RATE_HZ, Spline

from .policy import ROOT, YAW
from .servo import cmd_start, encoder, stream_delta
from .workflow import HEIGHT_MM

THETA = json.loads((ROOT / "assets/plant.json").read_bytes())["theta"]


@dataclass
class Segment:
    k: int
    name: str
    commands: np.ndarray


def turn(slot: str) -> np.ndarray:
    """V5 uses Rz(yaw) on the residual, even though the wrist points down."""
    r = np.eye(3)
    r[:2, :2] = ga.BASIS
    return r @ Rotation.from_euler("z", YAW[slot], degrees=True).as_matrix()


def planes(reg: Registration, profile: dict) -> np.ndarray:
    # Keep the entire original confirm_close window [-0.32, 0.32] mm
    # in the station workspace. The lower face is the taught V4 grip
    # plane. This is a fixed frame translation, never an action clamp.
    grip_z = profile["reference_close_z_m"] + .00032
    return np.array([grip_z + HEIGHT_MM[0] * .001,
                     [reg.carry_m, reg.align_m + (HEIGHT_MM[1, 1] - HEIGHT_MM[1, 2]) * .001,
                      reg.align_m]])


def correction(stage: int, k: int, action: np.ndarray, rotation: np.ndarray,
               height_mm: float) -> tuple[np.ndarray, float]:
    h = HEIGHT_MM[stage]
    # At placement K2 Guided.stream aligns at 29.8 above the V5 datum,
    # then the station performs its own axial insertion.
    target = h[k + 1] if k < 2 else (29.8 if stage else 0.)
    step = stream_delta(rotation @ action, h[k], target, height_mm, .26)
    return step[:2], height_mm + step[2] - target


class Route(motion.Motion):
    """Use the workcell's existing timing, measured tracking and endpoint checks."""

    def __init__(self, cfg, reg: Registration, start: Reading, io):
        self.obs_q = np.array(cfg["survey_seed"]["joint_rad"])
        self.path_step = cfg["transport"]["path_step_m"]
        self.current = start
        self.arc = None
        self.heights = planes(reg, io.profile)
        self.rotations = [turn(slot) for slot in reg.pair]
        self._orient(reg, 0)
        super().__init__(cfg, reg, motion.Gates(), start, False, io)

    @staticmethod
    def _orient(reg: Registration, stage: int) -> None:
        reg.yaw_rad = np.deg2rad(YAW[reg.pair[stage]])
        reg.down = wrap(ga.DOWN + [0., 0., reg.yaw_rad])

    def check(self, p: np.ndarray, q: np.ndarray, measured: bool) -> None:
        self.check_joints(q)
        if self.arc is not None:
            # The original loaded transfer goes straight across. The V5 route
            # instead follows the OBS3 approach volume of the active rack in
            # either direction. Loaded travel also keeps the transfer floor.
            motion.workspace(p, self.arc, motion.Gates(), measured=measured)
            if self.gate.closed and not self.gate.released:
                require(self.gate.lifted and p[2] >= motion.TRANSFER_MIN + self.reg.extra_m,
                        "持管回观察位或离开观察位时转运净空不足")
        else:
            motion.workspace(p, self.reg, self.gate, measured=measured)

    def _segment(self, name: str, commands: np.ndarray) -> Segment:
        for q in commands:
            self.check(self.model.fk(q), q, False)
        return Segment(self.barriers, name, commands)

    def _execute(self, segment: Segment) -> None:
        self.io.record("segment", name=segment.name, k=segment.k, ticks=len(segment.commands))
        self.spline = Spline(self.current.q)
        for q in segment.commands:
            self.send(self.spline.sample(q), segment.k)
        self.current = self.settle(segment)

    def _start(self) -> None:
        self.current = self.io.stationary(self.current)
        self.anchor_at_rest(self.current)

    def sweep(self, stage: int, name: str, *, to_observation: bool) -> None:
        self._orient(self.reg, stage)
        self.arc = copy(self.reg)
        self.arc.axis = np.roll(self.reg.axis, -stage, axis=0)
        self._start()
        q0 = self.current.q
        if to_observation:
            target = self.obs_q
        else:
            p = np.r_[self.reg.centres[stage], self.reg.carry_m, self.reg.down]
            target = self.ik.solve(p, [q0])
        # Same quintic as Dual.sweep. Peak slope is 15/8 at t=1/2.
        row = self.reg.pair[stage][1]
        seconds = 1.45 if name == "approach" else {"J": 3.9, "H": 3.9, "G": 3.25}.get(row, 2.85)
        _, linear = motion.timing(self.model.fk(q0), self.model.fk(target), target - q0, False)
        n = max(ceil(seconds * RATE_HZ), ceil(15 * linear / 8))
        t = np.arange(1, n + 1, dtype=float)[:, None] / n
        commands = q0 + (target - q0) * (t**3 * (10 - 15*t + 6*t**2))
        self._execute(self._segment(name, commands))
        self.arc = None

    def return_empty(self, start: Reading) -> None:
        # The vertical MoveL press ends outside the streamed MoveJ reference.
        # Restart the empty-jaw route at its independently verified endpoint.
        self.current = start
        self.goal = self.command = start.pose.copy()
        self.last_q = start.q.copy()
        self.gate.released = True
        self.arc = copy(self.reg)
        self.arc.axis = self.reg.axis[::-1]
        self.move("rise_empty", tool_xyz(start.pose)[:2], self.reg.carry_m)
        self.sweep(1, "return_empty", to_observation=True)

    def move(self, name: str, xy: np.ndarray, z_m: float, *, trim: bool = False) -> None:
        self._start()
        goal = np.r_[xy, z_m, self.reg.down]
        q = self.current.q
        p = self.model.fk(q)
        chunks = []
        knots = [goal] if trim else linear_samples(p, goal, self.path_step)
        for point in knots:
            target = self.ik.solve(point, [q], continuity_seed=q)
            d, r = ga.distance(self.model.fk(target), point)
            require(d <= .0005 and r <= .005, "IK residual")
            if trim:
                target = cmd_start(encoder(q), target, THETA)
                point = self.model.fk(target)
            _, n = motion.timing(p, point, target - q, False)
            if trim:
                n = max(7, ceil(1.5 * n))
                t = np.arange(1, n + 1, dtype=float)[:, None] / n
                chunk = q + (target - q) * t*t*(3-2*t)
            else:
                chunk = np.linspace(q, target, n + 1)[1:]
            chunks.append(chunk)
            p, q = point, target
        self._execute(self._segment(name, np.vstack(chunks)))

    def tcp(self) -> np.ndarray:
        return tool_xyz(self.model.fk(encoder(self.current.q)))

    def height_mm(self, stage: int, k: int) -> float:
        actual = self.tcp()[2] + TIP[2]
        return HEIGHT_MM[stage, k] + (actual - self.heights[stage, k])*1000

    def trim(self, stage: int, action: np.ndarray) -> None:
        tip = self.tcp()
        delta = self.rotations[stage] @ action
        goal = tip + delta * .001
        self.reg.observe_slot(stage, goal[:2])
        self.move("micro", goal[:2], goal[2] + TIP[2], trim=True)
        self.io.record("micro_response", stage=stage, requested_mm=delta,
                       actual_mm=1000*(self.tcp()-tip))

    def correct(self, stage: int, k: int, action: np.ndarray) -> None:
        rotation = self.rotations[stage]
        xy_mm, dz = correction(stage, k, action, rotation, self.height_mm(stage, k))
        xy = self.tcp()[:2] + .001 * xy_mm
        z = self.heights[stage, min(k + 1, 2)] + dz * .001
        if stage == 1 and k == 2:
            # The end of the insert is 0.13 mm toward the jaw's negative X.
            self.insert_xy = xy - .00013 * rotation[:2, 0]
            xy = xy - .00022 * rotation[:2, 0]
        self.reg.observe_slot(stage, xy)
        self.io.record("correction", stage=stage, k=k, local_mm=action,
                       base_xy_mm=xy_mm, dz_mm=dz, target_xy_m=xy, target_z_m=z)
        self.move(f"correct_{stage}_{k}", xy, z)

    def retry(self, stage: int) -> None:
        self.move("retry", self.tcp()[:2], self.heights[stage, 1])
