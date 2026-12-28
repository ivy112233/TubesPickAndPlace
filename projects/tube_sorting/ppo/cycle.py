"""Grid02 pose/jaw policy with visual input updates and bounded grasp and placement XY refinement."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
import time

import numpy as np

from .approach import ALPHA
from .xy_feedback import fine_response
from .sensing import Alignment, InconsistentWristMeasurements
from .policy_io import (Action, BASE_MM, CLOSED_BAND, GRIP,
                        H, OPEN_BAND, Policy, RELEASE_WIDTH_M, RELEASE_Z_M, Registration, SERVO_Z_M,
                        ga, require, tool_xyz)
from .motion import Gates, Motion, StationaryMotion, TOL, TRANSFER_MIN, XY_TOL, upright
from tube_sorting.common.workflow.central_insert import _release_z_ok, LIFT_CLEARANCE_M, LIFT_COMMAND_M
from tube_sorting.common.workflow.errors import TaskError

MAX_FINE = 6


def fine_scale(g: dict, delta: np.ndarray, error: np.ndarray, scale: float) -> float:
    """Preserve the original PPO step checks and bound only the extra gain."""
    length = float(np.linalg.norm(delta))
    residual = np.linalg.norm(error)
    limit = min(g["fine_step_m"], g["near_target_max_step_m"])
    # A vector rescaled to the limit can round just above it in the norm.
    require(0. < length <= limit + np.finfo(float).eps and np.linalg.norm(error-delta) < residual,
            "PPO correction not bounded or not toward the target")
    # Try the largest requested step first, then back off one gain level at a time.
    while scale > 1.:
        gain = min(scale, limit / length)
        if np.linalg.norm(error-gain*delta) < residual:
            return gain
        scale /= g["response_scale"]
    return 1.


def validate_against_preview(a: Action, approved: np.ndarray) -> None:
    require(a.k < len(approved), "PPO exceeded the approved trajectory")
    d, r = ga.distance(a.target, approved[a.k])
    require(d < .004 and r < .02, f"Live target departed from preflight at {a.k}")


class Cycle:
    def __init__(self, cfg, actor, reg: Registration, io, start, *, dry: bool,
                 preview: np.ndarray | None = None, pick_only: bool = False):
        require(not (dry and pick_only), "Cannot combine dry and pick-only")
        self.pick_only = pick_only
        if reg.station:
            ga.verify_observation_pose(cfg, start.pose, start.q)
        else:
            ga.verify_start(cfg, start.pose, start.q, start.width)
        self.reg, self.io, self.dry = reg, io, dry
        self.capture_timeout = cfg["arm"]["motion_timeout_s"]
        self.policy = Policy(actor, reg, dry, io.profile["grip_width_m"])
        self.gate = Gates(started=reg.station)
        if reg.station and not dry:
            self.gate.withdrawal_tol_m = cfg["arm"]["motion_position_tolerance_m"]
        self.motion = Motion(cfg, reg, self.gate, start, dry, io)
        self.preview = preview
        self.observed = [None, None]
        self.fused = [None, None]
        self.events = {}
        self.path = []
        self.release_z = None
        self.last_height = None
        self.last_jaw = None

    def update_view(self, k: int, state) -> None:
        if self.dry or self.gate.dest_checked:
            return
        j = int(self.gate.transport)
        if self.gate.source_checked and not j:
            return
        if self.observed[j] is None:
            xy = self.io.approach(j, k, state)
            if xy is not None:
                require(self.reg.valid_slot(j, xy, moving=True), "Unverified fused slot")
                self.fused[j] = xy
        xy = self.fused[j]
        if xy is not None:
            fused = self.reg.axis[j] + ALPHA * (xy - self.reg.axis[j])
            if j == 1 and self.observed[j] is not None and self.reg.live:
                # A large close-view correction must not move the loaded
                # corridor beyond the current tool before the arm can respond.
                tip = tool_xyz(state.pose)[:2]
                distance = np.linalg.norm(fused - tip)
                if distance > XY_TOL:
                    fused = tip + (fused - tip) * ((XY_TOL - np.finfo(float).eps) / distance)
            self.reg.observe_slot(j, fused)
            self.io.record("visual_input", k=k, slot=self.reg.pair[j], measured_xy_m=xy,
                           filtered_xy_m=self.reg.axis[j].copy())

    def _capture(self, event: str, a: Action, state, *, attempt: int = 0, anchor=None):
        """Repeat the whole wrist observation at the same command, without moving again."""
        deadline = time.monotonic() + self.capture_timeout
        retake = 0
        while time.monotonic() < deadline:
            try:
                if attempt:
                    measured = self.io.image_check(event, state, attempt, retake=retake)
                elif retake:
                    measured = self.io.event(event, a, state, retake=retake)
                else:
                    measured = self.io.event(event, a, state)
            except (StationaryMotion, InconsistentWristMeasurements, TaskError) as exc:
                if isinstance(exc, TaskError):
                    if not (event.startswith("source") and exc.category == "recognition"
                            and exc.code == "mouth_rim_missing"):
                        raise
                    reason = "未识别到管口内缘"
                else:
                    reason = "拍照期间检测到位移" if isinstance(exc, StationaryMotion) else str(exc)
                retake += 1
                self.io.record("wrist_retake", event=event, k=a.k, attempt=attempt,
                               retake=retake, reason=str(exc))
                print(f"{event} {reason}，等待停稳后重拍整组（第 {retake} 次）", flush=True)
                # Motion.settle also sends the terminal spline points. Only wait here.
                state = self.io.settle(self.motion.command, self.motion.last_q,
                                       self.motion.feedback, deadline=deadline)
                j = int(event.startswith("dest"))
                height = self.reg.align_m if j else SERVO_Z_M
                upright(state.pose, self.reg)
                require(abs(state.pose[2]-height) <= TOL
                        and np.linalg.norm(tool_xyz(state.pose)[:2]-self.reg.axis[j]) <= XY_TOL
                        and (anchor is None or abs(state.pose[2]-anchor[2]) <= TOL),
                        "Wrist left inspection pose before retake")
                continue
            if time.monotonic() < deadline:
                return state, measured
            break
        raise TimeoutError(f"{event} 等待停稳及拍照超过 {self.capture_timeout:g} 秒")

    def refine(self, a: Action, state, result: Alignment, *, destination: bool = False):
        """Use only PPO XY while stopped at the inspection height."""
        j = int(destination)
        slot = self.reg.pair[j]
        if destination:
            require(not self.dry and self.gate.closed and self.gate.lifted and self.gate.arrived
                    and not self.gate.dest_checked and not self.gate.released and a.u[6] <= CLOSED_BAND
                    and self.observed[1] is not None, "Invalid placement fine phase")
            height, event = self.reg.align_m, "dest_verified"
        else:
            require(not self.dry and not self.gate.closed and not self.gate.source_checked
                    and a.u[6] >= OPEN_BAND and self.observed[0] is not None, "Invalid fine phase")
            height, event = SERVO_Z_M, "source_verified"

        def position(pose):
            return tool_xyz(pose)[:2] if destination else pose[:2]

        anchor = state.pose.copy()
        scale = 1.
        previous_responded = False
        attempt = rounds = 0
        response_deadline = time.monotonic() + self.capture_timeout
        while True:
            require(isinstance(result, Alignment) and self.reg.valid_slot(j, result.xy_m),
                    f"Missing verified {slot} measurement")
            if result.aligned:
                # Preserve the measured hole axis for the independent release check.
                self.reg.observe_slot(j, result.xy_m if destination else state.pose[:2])
                self.fused[j] = None
                if destination:
                    self.io.report.update(destination_verified=True, verified_step=a.k,
                                          verified_xy_m=result.xy_m)
                return state
            residual = (f"{result.peak_m*1000:.4f} mm" if destination else f"{result.peak_px:.3f} px")
            require(rounds < MAX_FINE, f"{slot} {MAX_FINE} 轮有效精调后仍未对准，残差 {residual}")
            if time.monotonic() >= response_deadline:
                raise TimeoutError(f"{slot} 精调连续 {self.capture_timeout:g} 秒无有效响应")
            g = self.io.opts["grasp"]
            sample = self.io.stationary(state)
            self.motion.anchor_at_rest(sample)
            upright(sample.pose, self.reg)
            require(abs(sample.pose[2]-anchor[2]) <= TOL and abs(sample.pose[2]-height) <= TOL,
                    f"{slot} inspection height changed")
            current = position(sample.pose)
            error = result.xy_m - current
            # Fuse the confirmed pair from the actual rest position. Never blend
            # against a previous demand that the real arm may not have reached.
            weight = 1.-(1.-ALPHA)**g["consecutive_aligned"]
            policy = copy(self.policy)
            if destination:
                # The approved path ends at the alignment knot. Re-evaluate
                # that knot with fresh feedback, never advance into insertion.
                policy.step = a.k
                limit = min(g["fine_step_m"], g["near_target_max_step_m"])
                if weight * np.linalg.norm(error) > limit:
                    weight = limit / np.linalg.norm(error)
            self.reg.observe_slot(j, current + weight * error)
            probe = policy.infer(sample, False)
            if destination:
                require(probe.k == a.k and probe.u[6] <= CLOSED_BAND, "PPO requested early release")
            else:
                require(probe.k == a.k+1 and probe.u[6] >= OPEN_BAND, "PPO requested early close")
            if self.preview is not None:
                validate_against_preview(probe, self.preview)
            # Convert the PPO tip command back to a flange XY at the held attitude.
            delta = position(probe.target) - current
            if destination and np.linalg.norm(delta) > limit:
                delta = delta * (limit / np.linalg.norm(delta))
            applied = fine_scale(g, delta, error, scale)
            if applied > 1. and not self.reg.valid_slot(j, current + applied * delta):
                applied = 1.
            target = anchor.copy()
            target[:2] += current + applied * delta - position(anchor)
            step = replace(probe, k=a.k, target=target, physical=target)
            if self.preview is not None:
                validate_against_preview(step, self.preview)
            # Every command needs a unique log and image ID, even if the arm stalls.
            attempt += 1
            report = self.io.report.setdefault("dest_fine", {}) if destination else self.io.report
            self.io.record("fine", slot=slot, k=a.k, probe_k=probe.k, attempt=attempt, pose=sample.pose,
                           target=target, obs=probe.obs, raw=probe.raw, error_m=error,
                           axis_m=self.reg.axis[j].copy(), ppo_delta_m=delta, scale=applied)
            report["fine_attempts"] = attempt
            self.motion.move(step)
            state = self.motion.settle(step)
            upright(state.pose, self.reg)
            require(abs(state.pose[2]-height) <= TOL and abs(state.pose[2]-anchor[2]) <= TOL
                    and np.linalg.norm(tool_xyz(state.pose)[:2]-self.reg.axis[j]) <= XY_TOL,
                    f"{slot} refinement left inspection pose")
            self.policy.last = np.r_[self.reg.measured(target, False), self.policy.last[6]]
            state, result = self._capture(event, step, state, attempt=attempt, anchor=anchor)
            after = position(self.io.stationary(state).pose)
            response = fine_response(g, position(target)-current, after-current,
                                     applied, error, result.xy_m-after, result.aligned,
                                     previous_responded=previous_responded)
            previous_responded = response["responded"] and not response["crossed_target"]
            scale = response["next_scale"]
            if response["responded"]:
                rounds += 1
                response_deadline = time.monotonic() + self.capture_timeout
            report["fine_rounds"] = rounds
            self.io.record("fine_response", slot=slot, k=a.k, attempt=attempt, fine_rounds=rounds, **response)
            report.setdefault("fine_responses", []).append(response)
            status = "有效" if response["responded"] else "不足，本次不计入轮次"
            change = f"，下次请求 K={scale:.2f}" if not result.aligned and rounds < MAX_FINE else ""
            print(f"{slot} 第 {attempt} 次指令，有效精调 {rounds}/{MAX_FINE}，K={applied:.2f}，"
                  f"指令 {response['command_m']*1000:.3f} mm，"
                  f"沿指令位移 {response['along_command_m']*1000:.3f} mm，"
                  f"阈值 {response['threshold_m']*1000:.3f} mm，"
                  f"R={response['response_fraction']:.1%}，响应{status}{change}", flush=True)

    def checkpoint(self, event: str, a: Action, *, settled=None):
        require(event not in self.events, "Repeated interlock " + event)
        # An empty raised run records virtual events. Never move the jaws or
        # acquire a contact baseline during that run.
        physical = not self.dry
        if settled is not None:
            require(event == "release" and physical and self.events.get("dest_verified") == a.k,
                    "Release must use the just-verified stop")
            state = settled
        elif event == "initial_open":
            state = self.io.read()
        elif physical or event == "withdrawn":
            state = self.motion.settle(a)
        else:
            state = None
        p = state.pose if physical else a.physical
        d = np.linalg.norm(self.reg.axis - tool_xyz(p)[:2], axis=1)
        if event != "initial_open":
            upright(p, self.reg)
        if event.startswith("source"):
            require(abs(p[2] - SERVO_Z_M) <= TOL and d[0] <= XY_TOL, "source wrist pose")
        elif event == "close":
            require(d[0] <= .001 and abs(p[2] - GRIP) <= TOL and self.gate.source_checked,
                    "Off-axis, incorrect depth or unconfirmed grip")
        elif event == "lift":
            require(d[0] <= XY_TOL and abs(p[2] - GRIP - .03674) <= TOL, "Lift proof height")
        elif event in ("clearance", "over_destination"):
            j = int(event == "over_destination")
            require(d[j] <= XY_TOL and p[2] >= TRANSFER_MIN + self.reg.extra_m, "High transfer checkpoint")
        elif event.startswith("dest"):
            require(abs(p[2] - self.reg.align_m) <= TOL and d[1] <= XY_TOL, "destination wrist pose")
        elif event == "release":
            require(self.gate.dest_checked and self.gate.lifted and d[1] <= .001
                    and (abs(p[2]-self.reg.align_m) <= TOL if physical else _release_z_ok(p[2])),
                    "Release outside verified alignment")
            self.release_z = float(p[2])
        elif event == "withdrawn":
            require(self.gate.released and d[1] <= XY_TOL
                    and p[2] - self.release_z >= LIFT_CLEARANCE_M,
                    "Insufficient open-jaw withdrawal")
        if physical:
            if event in ("source_view", "source_verified", "dest_view", "dest_verified"):
                state, measured = self._capture(event, a, state)
                p = state.pose
            else:
                measured = self.io.event(event, a, state)
            if event in ("source_view", "dest_view"):
                j = int(event == "dest_view")
                require(self.reg.valid_slot(j, measured), "Wrist update outside V4 limits")
                self.fused[j] = measured
            elif event == "source_verified":
                state = self.refine(a, state, measured)
                p = state.pose
            elif event == "dest_verified":
                if isinstance(measured, Alignment):
                    state = self.refine(a, state, measured, destination=True)
                    p = state.pose
                else:
                    self.reg.observe_slot(1, measured)
                    self.fused[1] = None
            elif event == "release":
                state = measured
                p = state.pose
        self.events[event] = a.k
        demand = RELEASE_WIDTH_M * 1000 if physical and event in ("release", "withdrawn") else a.u[6]
        self.io.record("event", name=event, k=a.k, demand_mm=demand,
                       pose=p, dry_projection=self.dry)
        return state

    def drop_and_withdraw(self, a: Action, state) -> None:
        """End actor control at the verified stop. No more loaded motion."""
        require(not self.dry and not self.pick_only and not self.gate.released
                and self.gate.arrived and a.u[6] <= CLOSED_BAND, "Invalid drop phase")
        opened = self.checkpoint("release", a, settled=state)
        require(abs(opened.width - RELEASE_WIDTH_M) <= self.io.profile["width_tol_m"],
                "Open jaw not confirmed")
        self.gate.released = True
        self.release_z = float(opened.pose[2])
        self.motion.anchor_at_rest(opened)
        # Preserve the measured XY and wrist rotation. Each knot is below the
        # 14 mm continuity limit. The spline runs without a stop between knots.
        for fraction in (.5, 1.):
            target = opened.pose.copy()
            target[2] += fraction * LIFT_COMMAND_M
            step = replace(a, target=target, physical=target)
            self.io.record("withdrawal", k=a.k, target=target)
            self.motion.move(step)
        self.checkpoint("withdrawn", step)

    def vision(self, j: int, a: Action, distance: float) -> None:
        name = "dest" if j else "source"
        height = self.reg.align_m if j else SERVO_Z_M
        first = self.observed[j]
        if first is None:
            if abs(a.physical[2] - height) <= .0005 and distance <= .0006:
                self.checkpoint(name + "_view", a)
                self.observed[j] = a.k
        elif a.k >= first + 2:
            # Two real decisions see the near view before its independent check.
            verified = self.checkpoint(name + "_verified", a)
            if j:
                self.gate.dest_checked = True
                if not self.dry:
                    self.drop_and_withdraw(a, verified)
            else:
                self.gate.source_checked = True

    def advance(self, a: Action) -> None:
        z, jaw = a.physical[2], a.u[6]
        g = self.gate
        distance = np.linalg.norm(self.reg.axis - tool_xyz(a.physical)[:2], axis=1)
        if not g.started:
            require(a.k == 0 and jaw >= OPEN_BAND, "No initial open demand")
            self.checkpoint("initial_open", a)
            g.started = True
        if not g.closed:
            require(jaw >= OPEN_BAND or (g.source_checked and abs(z - GRIP) <= TOL),
                    "Closing before verified grasp depth")
        elif not g.released:
            require(jaw <= CLOSED_BAND or
                    (self.dry and g.dest_checked and jaw > self.last_jaw and _release_z_ok(z)),
                    "PPO requested premature opening")
            if g.arrived:
                require(z <= self.last_height + .001, "Destination approach reversed")
        else:
            require(jaw >= self.last_jaw - .05 and z >= self.last_height - .001
                    and (z <= RELEASE_Z_M + TOL or jaw >= OPEN_BAND),
                    "Reclosing or withdrawing before open")
        self.motion.move(a)
        if not g.source_checked:
            self.vision(0, a, distance[0])
        elif not g.closed:
            if jaw <= CLOSED_BAND:
                self.checkpoint("close", a)
                g.closed = True
        elif not g.lifted:
            if z >= GRIP + .0366:
                self.checkpoint("lift", a)
                g.lifted = True
        elif not g.transport:
            if z >= self.reg.carry_m - .0002:
                self.checkpoint("clearance", a)
                g.transport = not self.pick_only
        elif not g.arrived:
            if distance[1] <= .0004 and z >= TRANSFER_MIN + self.reg.extra_m:
                self.checkpoint("over_destination", a)
                g.arrived = True
        elif not g.dest_checked:
            self.vision(1, a, distance[1])
        elif self.dry and not g.released and jaw > CLOSED_BAND:
            self.checkpoint("release", a)
            g.released = True
        self.last_height, self.last_jaw = z, jaw

    def run(self) -> dict:
        for k in range(H):
            state = self.io.read()
            self.motion.feedback(state)
            self.update_view(k, state)
            a = self.policy.infer(state, self.gate.released)
            if self.preview is not None:
                validate_against_preview(a, self.preview)
            self.path.append(a.target)
            self.io.record("policy", k=k, obs=a.obs, raw=a.raw, action=a.u, target=a.target,
                           physical=a.physical, pose=state.pose, q=state.q,
                           width_m=state.width, force_n=state.force, source_s=state.stamp)
            self.advance(a)
            if not self.dry and self.gate.released:
                require("withdrawn" in self.events, "Incomplete open-jaw withdrawal")
                return dict(steps=self.policy.step, events=self.events, motion=self.motion.report(),
                            last_target=self.motion.command, last_joint=self.motion.last_q,
                            dry=False, placement="drop_at_alignment", release_z_m=self.release_z,
                            release_command_sent=True, seating_verified=False, press_executed=False)
            if self.pick_only and "clearance" in self.events:
                require(self.gate.lifted and not self.gate.transport and a.u[6] <= CLOSED_BAND,
                        "Incomplete pick or unexpected transfer")
                return dict(steps=self.policy.step, events=self.events, motion=self.motion.report(),
                            last_target=self.motion.command, last_joint=self.motion.last_q,
                            dry=False, pick_only=True, transfer_started=False,
                            release_command_sent=False, seating_verified=False, press_executed=False)
        require(not self.pick_only, "PPO did not finish the pick")
        require(self.dry and self.gate.released and self.last_jaw >= OPEN_BAND
                and a.u[2] >= BASE_MM + 24., "Incomplete policy episode")
        self.checkpoint("withdrawn", a)
        return dict(steps=self.policy.step, events=self.events, motion=self.motion.report(),
                    last_target=self.motion.command, last_joint=self.motion.last_q,
                    dry=self.dry, release_command_sent=not self.dry and self.gate.released,
                    seating_verified=False, press_executed=False)
