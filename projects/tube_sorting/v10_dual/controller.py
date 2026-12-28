"""V10 control interface. Uses an existing station lease. No device creation or startup."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ppo.policy_io import Reading, Registration, ga, require
from v5_dual.cycle import Cycle as StationCycle
from v5_dual.servo import clip_step

from .frames import Planes, j4_margin_mm
from .policy import History, Order, Policy
from .survey import Survey


@dataclass
class Prepared:
    order: Order
    reg: Registration
    profile: dict
    planes: Planes
    trim_margin_mm: float

    @property
    def targets_m(self) -> np.ndarray:
        batch = self.profile["rack_batch"]
        return np.array([batch["source_top_m"][:2], batch["target_grid_m"][:2]])

    def decision(
        self, actor: History, pose: np.ndarray, k: int, wrist_rgb: np.ndarray, side_rgb: np.ndarray
    ) -> dict:
        part = actor.part
        memory = self.planes.memory(self.order, self.targets_m, pose, part, k)
        y = actor.step(wrist_rgb, side_rgb, k, memory)
        return {
            "part": part,
            "k": k,
            "model": y.model,
            "fine": y.fine,
            "memory": memory,
            "height_mm": self.planes.height_mm(part, k, pose),
            "recurrent_mm": y.recurrent_mm,
            "hidden_norm": y.hidden_norm,
            "raw_mm": y.raw_mm,
            "bounded_mm": clip_step(3 * part + k, y.raw_mm),
        }


def prepare(cfg, survey: Survey, start: Reading, profile: dict) -> Prepared:
    ga.verify_start(cfg, start.pose, start.q, start.width)
    reg, profile = survey.register_order(start, profile)
    margin = j4_margin_mm(cfg, reg, start, 1)
    return Prepared(survey.order, reg, profile, Planes.station(reg, profile, margin < 0), margin)


class Cycle(StationCycle):
    """Keep the existing station check, sweep, grip, held-return and press methods."""

    def __init__(self, cfg, plan: Prepared, start: Reading, io, policy: Policy):
        actor = History(policy, plan.order, low=plan.planes.low)
        super().__init__(cfg, plan.reg, start, io, actor)
        self.plan = plan
        self.heights = plan.planes.flange_m

    def height_mm(self, stage: int, k: int) -> float:
        return self.plan.planes.height_mm(stage, k, self.current.pose)

    def observe(self, stage: int, k: int) -> np.ndarray:
        require(self.actor.part == stage, "策略交接顺序不符")
        require(self.counts[stage] < 10, "vision_budget")
        self.current = self.io.stationary(self.current)
        label = f"{'place' if stage else 'pick'}_{self.counts[stage]:02d}_K{k}"
        frames = self.io.photo(label, self.current)
        sample = self.current
        decision = self.plan.decision(self.actor, sample.pose, k, *frames)
        self.current = self.io.stationary(sample)
        self.counts[stage] += 1
        if not stage:
            self.gate.source_checked = True
        self.io.record(
            "v10_rgb",
            label=label,
            q=sample.q,
            pose=sample.pose,
            after_inference_pose=self.current.pose,
            **decision,
        )
        return decision["raw_mm"]

    def correct(self, stage: int, k: int, action: np.ndarray) -> None:
        command = self.plan.planes.correction(
            stage, k, self.current.pose, action, self.rotations[stage]
        )
        if stage == 1 and k == 2:
            self.insert_xy = command["insert_xy_m"]
        self.reg.observe_slot(stage, command["target_xy_m"])
        self.io.record("correction", stage=stage, k=k, local_mm=action, **command)
        self.move(f"correct_{stage}_{k}", command["target_xy_m"], command["target_z_m"])

    def leave_observation(self) -> None:
        # The lower first camera plane is used only after reaching the original high transfer.
        super().leave_observation()
        if self.plan.planes.low:
            self.move("low_first_view", self.reg.centres[1], self.heights[1, 0])
