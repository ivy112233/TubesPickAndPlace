"""V10 control interface. Uses an existing station lease. No device creation or startup."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ppo import motion
from ppo.policy_io import Reading, Registration, ga, require
from ppo.spline import Spline
from tube_sorting.common.motion.service import linear_samples
from v5_dual.cycle import Cycle as StationCycle
from v5_dual.servo import clip_step

from .frames import Planes, j4_margin_mm
from .paired import PAIR, paired_path
from .pick_optics import PickOptics
from .policy import YAW, History, Order, Policy
from .survey import Survey

PICK_SEGMENTS = {
    "source_view",
    "micro",
    "correct_0_0",
    "correct_0_1",
    "correct_0_2",
    "retry",
    "pick_K1",
    "pick_K2",
}


@dataclass
class Prepared:
    order: Order
    reg: Registration
    profile: dict
    planes: Planes
    trim_margin_mm: float
    optics: PickOptics | None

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
        control = y.raw_mm.copy()
        rim = None
        if part == 0 and self.optics is not None:
            levels = self.planes.levels_mm[0]
            fraction = (levels[k] - levels[-1]) / (levels[0] - levels[-1])
            rim = self.optics.measure(
                wrist_rgb,
                1000 * pose[2],
                fraction,
                clip_step(k, y.raw_mm)[:2] if k else np.zeros(2),
            )
            control[:2] = rim["xy_mm"]
        return {
            "part": part,
            "control_mm": control,
            "pick_rim": rim,
            "k": k,
            "model": y.model,
            "fine": y.fine,
            "memory": memory,
            "height_mm": self.planes.height_mm(part, k, pose),
            "recurrent_mm": y.recurrent_mm,
            "hidden_norm": y.hidden_norm,
            "raw_mm": y.raw_mm,
            "bounded_mm": clip_step(3 * part + k, control),
        }


def prepare(cfg, survey: Survey, start: Reading, profile: dict) -> Prepared:
    ga.verify_start(cfg, start.pose, start.q, start.width)
    reg, profile = survey.register_order(start, profile)
    margin = j4_margin_mm(cfg, reg, start, 1)
    optics = PickOptics(survey) if YAW[survey.order.pair[0]] == 0 else None
    return Prepared(
        survey.order, reg, profile, Planes.station(reg, profile, margin < 0), margin, optics
    )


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
        if k == 2:
            # The live workflow uses the second stationary sample for the height gate.
            decision["confirmation_height_mm"] = self.height_mm(stage, k)
        self.counts[stage] += 1
        if not stage:
            self.gate.source_checked = True
        if stage == 0 and k == 0 and decision["pick_rim"] is not None:
            xy = decision["pick_rim"]["xy_mm"]
            if self.counts[0] == 1:
                self.initial_rim_mm = xy
            else:
                # Same upper view, before and after trim. Observation only.
                decision["optical_trim_base_mm"] = self.rotations[0][:2, :2] @ (
                    self.initial_rim_mm - xy
                )
        self.io.record(
            "v10_rgb",
            label=label,
            q=sample.q,
            pose=sample.pose,
            after_inference_pose=self.current.pose,
            **decision,
        )
        return decision["control_mm"]

    def correct(self, stage: int, k: int, action: np.ndarray) -> None:
        command = self.plan.planes.correction(
            stage,
            k,
            self.current.pose,
            action,
            self.rotations[stage],
            straight_pick=self.plan.optics is not None,
        )
        if stage == 1 and k == 2:
            self.insert_xy = command["insert_xy_m"]
        self.reg.observe_slot(stage, command["target_xy_m"])
        self.io.record("correction", stage=stage, k=k, local_mm=action, **command)
        self.move(f"correct_{stage}_{k}", command["target_xy_m"], command["target_z_m"])

    def _start(self) -> None:
        self.previous_issued = self.last_q.copy()
        super()._start()

    def move(self, name: str, xy: np.ndarray, z_m: float, *, trim: bool = False) -> None:
        # Only the two open, straight-wrist descents. Use the original high
        # starting Z for the horizontal reference and one continuous spline.
        if self.plan.optics is None or name not in (
            "correct_0_0",
            "correct_0_1",
            "pick_K1",
            "pick_K2",
        ):
            return super().move(name, xy, z_m, trim=trim)
        self._start()
        q = self.current.q
        start = self.model.fk(q)
        above = np.r_[xy, start[2], self.reg.down]
        goal = np.r_[xy, z_m, self.reg.down]
        chunks = []
        prior = start
        for point in (above, *linear_samples(above, goal, self.path_step)):
            target = self.ik.solve(point, [q], continuity_seed=q)
            d, r = ga.distance(self.model.fk(target), point)
            require(d <= 0.0005 and r <= 0.005, "IK residual")
            _, n = motion.timing(prior, point, target - q, False)
            if not chunks and name in ("correct_0_1", "pick_K2"):
                # The first horizontal leg may start from the last issued
                # J1/J6 pair rather than the measured pair. Budget the station's
                # native travel time from both possible starts to the same pose.
                anchor = q.copy()
                anchor[PAIR] = self.previous_issued[PAIR]
                _, paired_ticks = motion.timing(self.model.fk(anchor), point, target - anchor, False)
                n = max(n, paired_ticks)
            chunks.append(np.linspace(q, target, n + 1)[1:])
            prior, q = point, target
        self._execute(self._segment(name, np.vstack(chunks)), lead=len(chunks[0]))

    def _execute(self, segment, *, lead: int | None = None) -> None:
        if (
            self.plan.optics is None
            or self.actor.part != 0
            or self.gate.closed
            or segment.name not in PICK_SEGMENTS
        ):
            return super()._execute(segment)
        start = self.current.q
        origin, knots, path = paired_path(self.previous_issued, start, segment.commands, lead=lead)
        for q in path:
            self.check(self.model.fk(q), q, False)
        self.io.record("segment", name=segment.name, k=segment.k, ticks=len(knots))
        self.io.record(
            "p0_pair",
            lead_ticks=lead,
            k=segment.k,
            previous_rad=self.previous_issued[PAIR],
            measured_rad=start[PAIR],
            first_rad=path[0, PAIR],
            target_rad=path[-1, PAIR],
        )
        self.spline = Spline(origin)
        for knot in knots:
            self.send(self.spline.sample(knot), segment.k)
        self.current = self.settle(segment)
        self.io.record(
            "p0_response",
            segment_name=segment.name,
            target_z_mm=1000 * self.command[2],
            stopped_z_mm=1000 * self.current.pose[2],
            k=segment.k,
            requested_mrad=1000 * (self.last_q - start)[PAIR],
            observed_mrad=1000 * (self.current.q - start)[PAIR],
        )

    def leave_observation(self) -> None:
        # The lower first camera plane is used only after reaching the original high transfer.
        super().leave_observation()
        if self.plan.planes.low:
            self.move("low_first_view", self.reg.centres[1], self.heights[1, 0])
