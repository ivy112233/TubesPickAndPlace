"""One order; the same control flow drives recorded RGB tests and a live pair."""
from __future__ import annotations

import numpy as np

from ppo import motion
from ppo.policy_io import ga, require, tool_xyz
from .policy import Pair
from .route import Route
from .servo import clip_step


class Cycle(Route):
    def __init__(self, cfg, reg, start, io, actor: Pair):
        super().__init__(cfg, reg, start, io)
        self.cfg = cfg
        self.actor = actor
        self.counts = [0, 0]

    def approach(self) -> None:
        self.sweep(0, "approach", to_observation=False)
        self.move("source_view", self.reg.centres[0], self.heights[0, 0])

    def observe(self, stage: int, k: int) -> np.ndarray:
        require(self.actor.part == stage, "策略交接顺序不符")
        if self.counts[stage] >= 10:
            raise ValueError("vision_budget")
        self.current = self.io.stationary(self.current)
        label = f"{'place' if stage else 'pick'}_{self.counts[stage]:02d}_K{k}"
        wrist, side = self.io.photo(label, self.current)
        raw = self.actor.step(wrist, side)
        self.current = self.io.stationary(self.current)
        self.counts[stage] += 1
        if stage == 0:
            self.gate.source_checked = True
        self.io.record("v5_rgb", label=label, part=stage, k=k, q=self.current.q,
                       pose=self.current.pose, raw_mm=raw, bounded_mm=clip_step(3 * stage + k, raw),
                       template_scores=self.actor.match, height_mm=self.height_mm(stage, k))
        return raw

    def close_and_lift(self) -> None:
        self.io.pick(self.current)
        self.gate.closed = True
        self.move("lift", self.tcp()[:2], self.current.pose[2] + .0366)
        self.io.confirm_lift(self.current)
        self.gate.lifted = True
        self.move("rise", self.tcp()[:2], self.reg.carry_m)
        self.io.clearance(self.current)

    def return_loaded(self) -> None:
        self.sweep(0, "back", to_observation=True)
        self.current = self.io.stationary(self.current)
        ga.verify_observation_pose(self.cfg, self.current.pose, self.current.q)
        self.io.held_at_observation(self.current)
        self.gate.transport = True

    def leave_observation(self) -> None:
        self.sweep(1, "leave", to_observation=False)
        self.gate.arrived = True
        self.io.over_destination(self.current)

    def insert_release_press(self) -> None:
        self.current = self.io.stationary(self.current)
        motion.upright(self.current.pose, self.reg)
        require(np.linalg.norm(tool_xyz(self.current.pose)[:2] - self.insert_xy) <= motion.ARRIVAL_M,
                "目标孔轴线与实际夹爪位置不符")
        self.gate.dest_checked = True
        post = self.io.place(self.current, self.insert_xy)
        self.return_empty(post)

    def check_result(self) -> dict:
        self.current = self.io.stationary(self.current)
        ga.verify_start(self.cfg, self.current.pose, self.current.q, self.current.width)
        return dict(motion=self.report(), decisions=self.counts, result=self.io.result())
