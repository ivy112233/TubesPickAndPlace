"""V10 control interface. Uses an existing station lease. No device creation or startup."""

from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
from math import ceil
import time

import numpy as np
from ppo import motion
from ppo.hardware import MAX_GAP
from ppo.policy_io import Reading, Registration, ga, require, tool_xyz
from ppo.spline import Spline
from tube_sorting.common.motion.service import linear_samples
from v5_dual.cycle import Cycle as StationCycle
from v5_dual.servo import clip_step, confirm_insert

from .capture import (
    STILL_LABELS,
    calibrated_review,
    frame_hashes,
    needs_still_review,
    paired_capture,
    still_result,
    witness,
)
from .frames import RELEASE_OFFSET_M, Planes, j4_margin_mm
from .paired import PAIR, checked_samples, joined_start, paired_path
from .pick_optics import PickOptics
from .place_optics import INSERT_XY_MM, PlaceOptics
from .policy import YAW, History, Order, Policy
from .survey import Survey

# Same timing and rotation envelope as PiperHardware.wait_for_tcp_still.
PLACE_STILL_S = .6
PLACE_STILL_ROT_RAD = .002
PLACE_STILL_TIMEOUT_S = 5.


def _same_stop(current: Reading, prior: Reading, limit: float) -> bool:
    delta, angle = ga.distance(current.pose, prior.pose)
    return (delta <= limit and angle <= PLACE_STILL_ROT_RAD
            and np.max(np.abs(current.q - prior.q)) <= .005)  # Live.stationary


VISION_BUDGET = 10
# V5: up to two K0 views, then two passes of K1 / axis photo / K2.
# Only the two unreserved views are available across the entire order.
EXTRA_HIGH_VIEWS = VISION_BUDGET - (2 + 2 * 3)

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
    place: PlaceOptics

    @property
    def targets_m(self) -> np.ndarray:
        batch = self.profile["rack_batch"]
        return np.array([batch["source_top_m"][:2], self.reg.centres[1]])

    def decision(
        self,
        actor: History,
        pose: np.ndarray,
        k: int,
        wrist_rgb: np.ndarray,
        side_rgb: np.ndarray,
        *,
        at_rest: bool = False,
        bank_seed: bool = False,
    ) -> dict:
        part = actor.part
        memory = self.planes.memory(self.order, self.targets_m, pose, part, k)
        y = actor.step(wrist_rgb, side_rgb, k, memory)
        control = y.raw_mm.copy()
        rim = place_rim = None
        if part == 0 and self.optics is not None:
            levels = self.planes.levels_mm[0]
            fraction = (levels[k] - levels[-1]) / (levels[0] - levels[-1])
            rim = self.optics.measure(
                wrist_rgb,
                1000 * pose[2],
                fraction,
                clip_step(k, y.raw_mm)[:2] if k else np.zeros(2),
                bank_seed=bank_seed,
            )
            control[:2] = rim["xy_mm"]
        if part == 1:
            place_rim = self.place.measure(wrist_rgb, pose, self.reg)
            control[:2] = place_rim["xy_mm"]
        return {
            "part": part,
            "control_mm": control,
            "pick_rim": rim,
            **({"rgb_sha256": frame_hashes(wrist_rgb, side_rgb)} if not part and k == 2 else {}),
            "pick_capture": (
                witness(wrist_rgb, rim, self.optics, 1000 * pose[2], at_rest=at_rest)
                if part == 0 and k == 2 and rim is not None
                else None
            ),
            "place_rim": place_rim,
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
    grid, profile = survey.register_order(start, profile)
    place = PlaceOptics(survey, grid)
    reg = place.register(survey, start, profile)
    margin = j4_margin_mm(cfg, reg, start, 1)
    optics = PickOptics(survey) if YAW[survey.order.pair[0]] == 0 else None
    planes = Planes.station(reg, profile, margin < 0)
    place.high_plane(planes, reg, profile["rack_batch"])
    return Prepared(survey.order, reg, profile, planes, margin, optics, place)


class Cycle(StationCycle):
    """Keep the existing station check, sweep, grip, held-return and press methods."""

    def __init__(self, cfg, plan: Prepared, start: Reading, io, policy: Policy):
        self.high_centering = False
        self.place_aim_m = None
        self.extra_views_left = EXTRA_HIGH_VIEWS
        actor = History(policy, plan.order, low=plan.planes.low)
        super().__init__(cfg, plan.reg, start, io, actor)
        self.plan = plan
        self.heights = plan.planes.flange_m
        self.pick_views = []
        self.capture_confirmed = False
        self.review_due = False
        self.after_pick_correction = False

    def check(self, p: np.ndarray, q: np.ndarray, measured: bool) -> None:
        super().check(p, q, measured)
        if self.high_centering:
            require(p[2] > self.crossing_m, "高位纠偏没有跨管净空，禁止水平纠偏或下降")

    def feedback(self, sample: Reading) -> None:
        try:
            super().feedback(sample)
        except ValueError as exc:
            if self.gate.arrived and str(exc).startswith("Outside destination axis:"):
                # The rejected pre-send poll has no command row. Preserve it separately.
                self.io.record(
                    "place_axis_stop", slot=self.reg.pair[1], reason=str(exc),
                    pose=sample.pose, q=sample.q, stamp=sample.stamp,
                    width_m=sample.width, force_n=sample.force,
                    axis_xy_m=self.reg.axis[1].copy(), tcp_xy_m=tool_xyz(sample.pose)[:2],
                    last_command_pose=self.command, last_command_q=self.last_q,
                )
            raise

    def height_mm(self, stage: int, k: int) -> float:
        return self.plan.planes.height_mm(stage, k, self.current.pose)

    def observe(self, stage: int, k: int) -> np.ndarray:
        require(self.actor.part == stage, "策略交接顺序不符")
        require(self.counts[stage] < VISION_BUDGET, "vision_budget")
        self.current = self.io.stationary(self.current)
        label = f"{'place' if stage else 'pick'}_{self.counts[stage]:02d}_K{k}"
        frames = self.io.photo(label, self.current)
        sample = self.current
        if k == 2:
            # Rechecks are alternative observations of this K2 step. History.step
            # assigns a new hidden tensor, never mutating the incoming tensor.
            self.before_k2 = copy(self.actor)
        decision = self.plan.decision(self.actor, sample.pose, k, *frames)
        self.current = self.io.stationary(sample)
        if k == 2:
            # The live workflow uses the second stationary sample for the height gate.
            decision["confirmation_height_mm"] = self.height_mm(stage, k)
            if not stage:
                self.pick_views.append(dict(label=label, **decision))
                pair = paired_capture(self.pick_views)
                self.capture_confirmed = bool(pair and pair["confirmed"])
                selected = None
                if len(self.pick_views) == 1 or self.after_pick_correction:
                    selected = calibrated_review(self.pick_views[-1])
                self.review_due = selected is not None or (
                    not self.after_pick_correction and needs_still_review(self.pick_views, pair)
                )
                if selected is not None:
                    key = "correction_review" if self.after_pick_correction else "first_review"
                    decision[key] = selected
                if pair is not None:
                    decision["paired_capture"] = pair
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
        if stage == 1:
            self.place_row = decision["place_rim"]
            self.plan.place.check_identity(self.place_row)
            if k < 2:
                require(self.current.pose[2] > self.crossing_m, "高位对孔没有跨管净空")
        return decision["control_mm"]

    def insert_release_press(self, *, authorized_pair: tuple[str, str]) -> None:
        """Recheck the corrected stop with new RGB, without further lateral motion."""
        io = self.io
        require(authorized_pair == self.reg.pair == io.rig.pair, "自动放置授权与当前孔位不符")
        stopped = self.finish_trim(self.current, phase="place")
        anchor = io.stationary(stopped)
        frames = io.photo("aligned_view", anchor)
        io.stationary(anchor)
        decision = self.plan.decision(copy(self.before_k2), anchor.pose, 2, *frames)
        row = decision["place_rim"]
        self.plan.place.check_identity(row)
        io.verify_binding()
        self.current = io.stationary(anchor)
        self.feedback(self.current)
        height = self.height_mm(1, 2)
        control = decision["control_mm"]
        # Compare the actual planned release point with the fresh estimate in
        # the same base frame. The 0.22 mm approach bias applies only to K2.
        observed = np.asarray(row["xy_m"]) - RELEASE_OFFSET_M * self.rotations[1][:2, 0]
        axis_error = float(1000 * np.linalg.norm(observed - self.insert_xy))
        xy = float(np.linalg.norm(control[:2]))
        accepted = bool(confirm_insert(control, height) and axis_error <= INSERT_XY_MM)
        io.record(
            "place_recheck", slot=authorized_pair[1], label="aligned_view",
            pose=anchor.pose, q=anchor.q, after_inference_pose=self.current.pose,
            control_mm=control, raw_mm=decision["raw_mm"], model_z_mm=float(control[2]),
            xy_mm=xy, height_mm=height, inliers=row["inliers"], accepted=accepted,
            observed_release_xy_m=observed, planned_release_xy_m=self.insert_xy,
            axis_error_mm=axis_error, stamp=anchor.stamp,
        )
        require(accepted, "放置停稳复核未通过，未自动浅插")
        super().insert_release_press()

    def review_at_rest(self) -> bool:
        if not self.review_due:
            return False
        self.review_due = False
        anchor = self.current
        first = len(self.pick_views) == 1
        self.io.record(
            "pick_still_start", parent=self.pick_views[-1]["label"],
            pose=anchor.pose, first_stop=first, after_correction=self.after_pick_correction,
        )
        fresh = []
        for label in STILL_LABELS:
            # Every stop check uses the same final pose, not a drifting sequence.
            sample = self.io.stationary(anchor)
            frames = self.io.photo(label, sample)
            decision = self.plan.decision(
                copy(self.before_k2), sample.pose, 2, *frames, at_rest=True, bank_seed=first
            )
            self.current = self.io.stationary(anchor)
            row = dict(
                label=label,
                pose=sample.pose,
                q=sample.q,
                after_inference_pose=self.current.pose,
                confirmation_height_mm=self.height_mm(0, 2),
                **decision,
            )
            fresh.append(row)
            self.io.record("pick_still_frame", **row)
        self.current = self.io.stationary(anchor)
        height = self.height_mm(0, 2)
        result = still_result(self.pick_views, fresh, height)
        self.io.record("pick_still_result", stopped_height_mm=height, **result)
        return result["confirmed"]

    def close_and_lift(self) -> None:
        # The tube was acquired at the stopped flange height, not the nominal GRIP.
        self.crossing_m = (
            self.plan.profile["rack_batch"]["crossing_z_m"]
            + self.current.pose[2]
            - self.reg.grip_z_m
        )
        super().close_and_lift()

    def _center_view(self, xy: np.ndarray, attempt: int) -> dict:
        # Keep P12's first command. Later targets are absolute aims from the
        # latest stopped image, with no accumulated demand or extra GRU step.
        first = attempt == 1
        name = "place_center" if first else "place_recenter"
        label = f"axis_{self.counts[1]:02d}_K1"
        if not first:
            label += f"_{attempt:02d}"
            self.extra_views_left -= 1
        start = self.current
        require(start.pose[2] > self.crossing_m, "高位对孔没有跨管净空")
        self.reg.observe_slot(1, xy)
        self.io.record(
            "place_center", target_xy_m=xy, start_pose=start.pose, attempt=attempt,
            segment_name=name, label=label, extra_views_left=self.extra_views_left,
        )
        self.high_centering = True
        try:
            self.move(name, xy, start.pose[2], trim=first)
        finally:
            self.high_centering = False
        sample = self.io.stationary(self.current)
        self.current = sample
        require(sample.pose[2] > self.crossing_m, "高位对孔没有跨管净空")
        wrist, _ = self.io.photo(label, sample)
        row = self.plan.place.measure(wrist, sample.pose, self.reg)
        self.current = self.io.stationary(sample)
        tip = tool_xyz(self.current.pose)[:2]
        self.io.record(
            "place_axis", label=label, pose=sample.pose, q=sample.q,
            after_inference_pose=self.current.pose, place_rim=row, attempt=attempt,
            extra_views_left=self.extra_views_left,
            stopped_error_mm=float(np.linalg.norm(np.asarray(row["xy_m"]) - tip) * 1000),
            actual_xy_mm=1000 * (tip - tool_xyz(start.pose)[:2]),
            observed_mrad=1000 * (self.current.q - start.q)[PAIR],
        )
        return row

    def _verify_high(self, k: int, action: np.ndarray) -> None:
        eye = self.plan.place
        row = self.place_row
        aim = self.place_aim_m
        if k == 1:
            for attempt in range(1, 2 + self.extra_views_left):
                # Use the same post-inference stop as the final gate. A tiny
                # difference between the two stationary polls can straddle it.
                tip = tool_xyz(self.current.pose)[:2]
                delta = np.asarray(row["xy_m"]) - tip
                if np.linalg.norm(delta) * 1000 <= INSERT_XY_MM:
                    break
                if attempt == 1 and row["error_m"] * 1000 > INSERT_XY_MM:
                    xy = self.tcp()[:2] + (self.rotations[1] @ action)[:2] * 0.001
                else:
                    # Re-check the original slot, height and arrival envelope.
                    # The measured aim is already in the base frame.
                    eye.check_high(row, self.current.pose, self.crossing_m, final=False)
                    step = clip_step(4, np.r_[1000 * delta, 0.0])
                    xy = tip + step[:2] * 0.001
                row = self._center_view(xy, attempt)
                aim = xy
        error = eye.check_high(row, self.current.pose, self.crossing_m, final=k == 1)
        # Only publish the latest absolute high command after its stopped image passed.
        # A retry that returns vertically to this same aim can verify it again.
        if k == 1:
            self.place_aim_m = aim
        self.io.record(
            "place_verified",
            k=k,
            slot=eye.slot,
            error_mm=error,
            stopped_z_m=self.current.pose[2],
            crossing_z_m=self.crossing_m,
        )

    def correct(self, stage: int, k: int, action: np.ndarray) -> None:
        if stage == 1 and k < 2:
            self._verify_high(k, action)
            if k == 1:
                # No new lateral action through the mouth plane. Retain the actor's Z.
                action = np.array([0.0, 0.0, action[2]])
        command = self.plan.planes.correction(
            stage,
            k,
            self.current.pose,
            action,
            self.rotations[stage],
            straight_pick=self.plan.optics is not None,
            straight_place=YAW[self.reg.pair[1]] == 0,
        )
        # Preserve the feedback-based station corridor. Only the command origin
        # changes. Neither current.pose nor the low image goes through this offset.
        self.reg.observe_slot(stage, command["target_xy_m"])
        if stage == 1 and k in (1, 2) and self.place_aim_m is not None:
            tip = tool_xyz(self.current.pose)[:2]
            delta = self.place_aim_m - tip
            command["feedback_target_xy_m"] = command["target_xy_m"]
            command["target_xy_m"] = self.place_aim_m if k == 1 else command["target_xy_m"] + delta
            if k == 2:
                command["insert_xy_m"] = command["insert_xy_m"] + delta
            require(self.reg.valid_slot(1, command["target_xy_m"]), "高位参考越出原放置孔")
        if stage == 1 and k == 2:
            self.insert_xy = command["insert_xy_m"]
        self.io.record("correction", stage=stage, k=k, local_mm=action, **command)
        self.move(f"correct_{stage}_{k}", command["target_xy_m"], command["target_z_m"])
        if stage == 0:
            self.after_pick_correction = k == 2
        if stage == 1 and k == 1:
            self.io.record(
                "place_descent",
                goal_mm=1000 * command["target_z_m"],
                stopped_mm=1000 * self.current.pose[2],
                high_aim_m=self.place_aim_m,
                stopped_tip_xy_m=tool_xyz(self.current.pose)[:2],
            )

    def _start(self) -> None:
        self.previous_issued = self.last_q.copy()
        super()._start()

    def move(self, name: str, xy: np.ndarray, z_m: float, *, trim: bool = False) -> None:
        if self.place_aim_m is not None and name in ("correct_1_1", "correct_1_2", "retry"):
            return self._on_place_axis(name, self.place_aim_m if name == "retry" else xy, z_m)
        # Approach K1 only above the mouth plane.
        straight_pick = self.plan.optics is not None and name in (
            "correct_0_0",
            "correct_0_1",
            "pick_K1",
            "pick_K2",
        )
        if not straight_pick and name not in ("correct_1_0", "place_K1"):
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
                _, paired_ticks = motion.timing(
                    self.model.fk(anchor), point, target - anchor, False
                )
                n = max(n, paired_ticks)
            chunks.append(np.linspace(q, target, n + 1)[1:])
            prior, q = point, target
        self._execute(self._segment(name, np.vstack(chunks)), lead=len(chunks[0]))

    def _on_place_axis(self, name: str, xy: np.ndarray, z_m: float) -> None:
        """Keep the checked K1 reference through the unchanged vertical / K2 actions."""
        self._start()  # Full stationary, FK and tracking checks still use the measured sample.
        measured = self.current.q
        q = self.previous_issued
        start = prior = self.model.fk(q)
        if name == "correct_1_1":
            require(self.current.pose[2] > self.crossing_m, "高位对孔没有跨管净空")
            # The high trim may include feed-forward. Its intended XY, not the
            # temporary joint boost, defines the vertical line.
            start = np.r_[xy, prior[2], self.reg.down]
        chunks = []
        for point in linear_samples(start, np.r_[xy, z_m, self.reg.down], self.path_step):
            target = self.ik.solve(point, [q], continuity_seed=q)
            d, r = ga.distance(self.model.fk(target), point)
            require(d <= 0.0005 and r <= 0.005, "IK residual")
            _, n = motion.timing(prior, point, target - q, False)
            if not chunks:
                _, rest_ticks = motion.timing(self.model.fk(measured), point, target - measured, False)
                n = max(n, rest_ticks)
                origin = q = joined_start(q, measured, target, n)
            chunks.append(np.linspace(q, target, n + 1)[1:])
            prior, q = point, target
        self._axis_stream(name, xy, origin, np.vstack(chunks))

    def _axis_stream(self, name, xy, origin, knots):
        measured = self.current.q
        segment = self._segment(name, knots)
        path = checked_samples(self.previous_issued, measured, origin, segment.commands, slice(None))
        for joint in path:
            self.check(self.model.fk(joint), joint, False)
        self.io.record("segment", name=name, k=segment.k, ticks=len(segment.commands))
        self.io.record(
            "place_reference", k=segment.k, segment_name=name, slot=self.reg.pair[1],
            high_aim_m=self.place_aim_m, target_xy_m=xy, feedback_axis_m=self.reg.axis[1].copy(),
            previous_rad=self.previous_issued, measured_rad=measured, first_rad=path[0],
            target_rad=path[-1],
        )
        self.spline = Spline(origin)
        for knot in segment.commands:
            self.send(self.spline.sample(knot), segment.k)
        self.current = self.settle(segment)

    def _held_reference(self, start: float, limit: float) -> Reading:
        """Observe one fresh station window under the normal held-motion checks.

        Use an actual terminal sample as the reference for the photo. A median
        between two alternating poses can incorrectly declare them stationary.
        The duration, angular span and timeout are the station driver defaults.
        """
        io = self.io
        samples = deque()
        keys = ("joint", "tcp", "status", "grip")
        last = np.array([io.old_stamps[key] for key in keys])
        while time.monotonic() - start < PLACE_STILL_TIMEOUT_S:
            state = io.read()  # watchdog, cancellation, fresh CAN data, held width and force
            self.feedback(state)  # actual rack axis, joint limits and path tracking
            stamps = np.array([io.old_stamps[key] for key in keys])
            if np.all(stamps > last):
                last = stamps
                now = time.monotonic()
                # Never bridge an unobserved interval with two isolated poses.
                if samples and now - samples[-1][0] > MAX_GAP:
                    samples.clear()
                samples.append((now, state))
                io.record(
                    "place_trim_sample", pose=state.pose, q=state.q, can_stamps=io.old_stamps.copy(),
                    width_m=state.width, force_n=state.force,
                )
                while len(samples) > 1 and now - samples[1][0] >= PLACE_STILL_S:
                    samples.popleft()
                if (now - samples[0][0] >= PLACE_STILL_S
                        and all(_same_stop(state, prior, limit) for _, prior in samples)):
                    return state
            time.sleep(.02)  # same read cadence as Live.settle
        raise TimeoutError("放置微调未取得连续停稳反馈，未拍确认图")

    def finish_trim(self, arrival: Reading, *, phase: str) -> Reading:
        """Settle the previous command before exposing a post-trim image. Never resend it."""
        io = self.io
        start = time.monotonic()
        deadline = start + io.opts["servo"]["capture_timeout_s"]
        limit = self.cfg["arm"]["motion_stable_delta_m"]
        io.record(
            f"{phase}_trim_arrival", pose=arrival.pose, q=arrival.q, stamp=arrival.stamp,
            target_pose=self.command, target_q=self.last_q,
        )
        io.check()
        held = self._held_reference(start, limit) if phase == "place" else None
        proof = held.pose if held is not None else io.driver.wait_for_tcp_still(translation_span_m=limit)

        def at_rest(sample: Reading) -> None:
            self.feedback(sample)
            if held is not None:
                if not _same_stop(held, sample, limit):
                    raise motion.StationaryMotion("放置微调停稳后反馈再次变化，停止取景")
                return
            delta, _ = ga.distance(proof, sample.pose)
            if delta > limit:
                raise motion.StationaryMotion(
                    f"微调静止窗口结束后又移动 {delta * 1000:.3f} mm，停止取景"
                )

        # Live.settle is read-only. Motion.settle would transmit two more knots.
        ready = io.settle(self.command, self.last_q, at_rest, deadline=deadline)
        io.record(
            f"{phase}_trim_ready", pose=ready.pose, q=ready.q, stamp=ready.stamp,
            window_end_pose=proof, elapsed_s=time.monotonic() - start,
            shift_mm=1000 * (ready.pose[:3] - arrival.pose[:3]),
            shift_mrad=1000 * (ready.q - arrival.q),
        )
        return ready

    def _execute(self, segment, *, lead: int | None = None) -> None:
        if segment.name == "place_center" and self.place_aim_m is not None:
            # The original retry has returned to the high plane. Preserve the
            # original trim endpoint and easing, starting from both references.
            previous = self.previous_issued
            goal = segment.commands[-1]
            _, ticks = motion.timing(
                self.model.fk(previous), self.model.fk(goal), goal - previous, False
            )
            n = max(len(segment.commands), ceil(1.5 * ticks))
            origin = joined_start(previous, self.current.q, goal, n, smooth=True)
            t = np.arange(1, n + 1, dtype=float)[:, None] / n
            knots = origin + (goal - origin) * t * t * (3 - 2 * t)
            return self._axis_stream(segment.name, self.reg.axis[1].copy(), origin, knots)
        recenter = segment.name == "place_recenter"
        if not recenter and (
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
            "place_pair" if recenter else "p0_pair",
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
        if segment.name == "micro":
            self.current = self.finish_trim(self.current, phase="pick")
        self.io.record(
            "place_response" if recenter else "p0_response",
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
