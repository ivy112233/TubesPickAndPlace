"""V4 adapter. Construct only after operator authorization and full live preflight."""
from __future__ import annotations

from collections import deque
import time

import cv2
import numpy as np

from .policy_io import (Action, OPEN_BAND, CLOSED_BAND, Reading, Registration, ga, require)
from .motion import LOCAL_SPEED, TRANSFER_MIN, TRANSFER_SPEED, TOL, StationaryMotion
from .spline import PERIOD, POLICY_HZ
from .telemetry import StreamLog
from .approach import Approach, live_views
from .live import wrist_measurement
from .sensing import (Alignment, InconsistentWristMeasurements, aperture, check_mouth,
                      detect_mouth, lift_evidence, lift_sample)
from .execute import held
from .vision import save_rgb
from tube_sorting.common.hardware.piper_driver import _feedback_stamp, _message_values
from tube_sorting.common.recording.central_pick import CentralPickEvidence, CONTACT_INTERVAL_S, CONTACT_SAMPLES
from tube_sorting.common.workflow import central_auto, central_insert
from tube_sorting.common.workflow.central_grip import ForceGrip

MAX_GAP = 2 / POLICY_HZ  # stop if two policy intervals elapse in an active stream


class Clock:
    """Software pacing with a minimum interval and no catch-up bursts."""

    def __init__(self, now=time.monotonic, sleep=time.sleep):
        self.now, self.sleep = now, sleep
        self.last = None
        self.not_before = 0.
        self.intervals = []

    def issue(self) -> float:
        t = self.now()
        if self.last is not None:
            deadline = max(self.last + PERIOD, self.not_before)
            while t < deadline:
                self.sleep(deadline - t)
                t = self.now()
            require(t - self.last <= MAX_GAP, "Joint stream stalled")
            self.intervals.append(t-self.last)
        self.last = t
        return t

    def pause(self) -> None:
        self.last = None
        self.not_before = 0.


class Tracking:
    """Check convergence to an issued reference, never to a proposed waypoint."""

    def __init__(self):
        self.peak_m = 0.
        self.count = 0
        self.reset()

    def reset(self) -> None:
        # CAN samples and command completion use the same host wall clock.
        # A separate monotonic clock times failure to close an existing error.
        self.sent = deque(maxlen=int(np.ceil(MAX_GAP / PERIOD)) + 2)
        self.reference = self.anchor = None
        self.last_sample = -np.inf
        self.error_m = None

    def issued(self, completed: float, xyz: np.ndarray) -> None:
        self.sent.append((completed, xyz[:3].copy()))

    def observe(self, stamp: float, pose: np.ndarray, now: float) -> None:
        if stamp <= self.last_sample:
            return
        self.last_sample = stamp
        while self.sent and self.sent[0][0] <= stamp:
            self.reference = self.sent.popleft()[1]
        if self.reference is None:
            return
        xyz = pose[:3]
        error = self.error_m = float(np.linalg.norm(self.reference - xyz))
        self.peak_m = max(self.peak_m, error)
        self.count += 1
        if error <= TOL:
            self.anchor = None
            return
        if self.anchor is not None:
            target, initial, since = self.anchor
            remaining = float(np.linalg.norm(target - xyz))
            if remaining > TOL and initial - remaining < central_insert.PROGRESS_M:
                require(now - since < central_insert.PROGRESS_WINDOW_S,
                        f"已发轨迹跟踪停滞，当前误差 {error*1000:.2f} mm，"
                        f"{now-since:.3f} s 内向已发参考点靠近 {(initial-remaining)*1000:.2f} mm")
                return
        # Keep this point fixed until it is reached or measurable progress
        # toward it has occurred. A moving reference cannot reset the timer.
        self.anchor = self.reference, error, now


class Live:
    def __init__(self, rig, device, opts: dict, profile: dict, reg: Registration,
                 pitch: float | None, start: Reading, dry: bool, stream, *, press=False, pick_only=False,
                 references=None):
        require(not (dry and press), "No press on dry run")
        require(not pick_only or not (dry or press), "Invalid pick-only mode")
        self.pick_only = pick_only
        self.press, self.post = press, None
        self.rig, self.dev, self.opts = rig, device, opts
        self.driver = device.arm.driver
        self.model = ga.PiperModel(rig.config)
        self.profile, self.reg, self.pitch = profile, reg, pitch
        self.dry, self.stream = dry, stream
        self.clock = Clock()
        self.old_stamps = {}
        self.previous = start
        self.last_pct = LOCAL_SPEED
        self.width = start.width
        self.grip = None
        self.hold_forces = deque(maxlen=CONTACT_SAMPLES)
        self.opened = self.transferring = False
        self.last_lift_sample = 0.
        self.baseline = None
        self.tracking = Tracking()
        self.report = dict(jaw_requests=[], grip_attempted=False, release_attempted=False,
                           press_requested=press, press_executed=False,
                           release_verified=False, seating_verified=False)
        self.evidence = None if dry else CentralPickEvidence(device, rig.out, profile["grip_width_m"])
        self.tracker = None
        if not dry and reg.live:
            references = live_views(rig.survey)
        if not dry and references is not None:
            self.tracker = Approach(references, rig.out, self.record)
        self.last_wrist = (-1, -np.inf)
        self.report.update(fine_attempts=0, fine_rounds=0, source_checks=[])

    def approach(self, j: int, k: int, state: Reading):
        if self.tracker is not None:
            frame = getattr(self.rig.wrist, "latest", None)
            return self.tracker.update(j, k, state.pose, frame, self.reg)

    def record(self, kind: str, **fields) -> None:
        if kind == "event" and fields.get("name") in ("clearance", "over_destination"):
            self.tracking.reset()
        self.stream.write(ga.encode(dict(kind=kind, t=time.monotonic(), **fields)) + "\n")
        if kind in ("jaw_request", "post_press"):
            # These events occur at verified rest. Persist intent before actuation.
            self.stream.flush()
            self.check()

    def close(self) -> None:
        if self.tracker is not None:
            self.tracker.close()
            self.report.update(approach_attempts=self.tracker.tries,
                               approach_samples=[len(s) for s in self.tracker.samples])
        if self.evidence is not None:
            self.evidence.close()
        dt = self.clock.intervals
        if dt:
            self.report["timing"] = dict(min_ms=1000*min(dt), max_ms=1000*max(dt),
                                         median_ms=1000*np.median(dt), p95_ms=1000*np.percentile(dt, 95))
        self.report["tracking"] = dict(samples=self.tracking.count, peak_error_mm=1000*self.tracking.peak_m)
        ga.save(self.rig.out / "io.json", self.report)

    def check(self) -> None:
        if isinstance(self.stream, StreamLog):
            self.stream.check()
        self.rig.check()
        self.dev.guard.raise_if_failed()
        self.dev.check()

    def read(self) -> Reading:
        """Read cached messages. Never call the blocking 3-frame V4 snapshot at 120 Hz."""
        self.check()
        robot = self.driver.robot
        if self.reg.station or self.report["jaw_requests"]:
            row = self.dev.pick_feedback()  # V4 also verifies enabled width mode.
        else:
            # Before the first authorized open (and throughout a dry run) the
            # empty jaw may still be passive. Never enable it just to read it.
            tcp = robot.get_tcp_pose()
            msg = self.driver.gripper.get_gripper_status()
            require(msg is not None, "Missing gripper status")
            flags = msg.msg.foc_status
            require(not (flags.voltage_too_low or flags.motor_overheating or flags.driver_overcurrent
                         or flags.driver_overheating or flags.sensor_status or flags.driver_error_status),
                    "Gripper fault")
            width = float(msg.msg.value)
            require(-.001 <= width <= .012, "Unexpected empty jaw width")
            row = dict(flange_pose=_message_values(tcp, "TCP"), tcp_source_s=_feedback_stamp(tcp),
                       gripper_source_s=_feedback_stamp(msg), width_m=width,
                       force_n=getattr(msg.msg, "force", None))
        joint, status = robot.get_joint_angles(), robot.get_arm_status()
        require(status is not None and int(status.msg.arm_status) == int(status.msg.err_code) == 0,
                "Controller fault or emergency stop")
        stamps = dict(joint=_feedback_stamp(joint), status=_feedback_stamp(status),
                      tcp=row["tcp_source_s"], grip=row["gripper_source_s"])
        now = time.time()
        for name, stamp in stamps.items():
            require(stamp is not None and -.02 <= now - stamp <= MAX_GAP
                    and stamp >= self.old_stamps.get(name, -np.inf),
                    "Stale/regressing CAN " + name)
        self.old_stamps = stamps
        q = _message_values(joint, "joint")
        pose = np.asarray(row["flange_pose"])
        d, r = ga.distance(pose, self.model.fk(q))
        require(d <= .005 and r <= .03, "Joint and flange samples disagree")
        if self.grip is not None and not self.opened:
            try:
                if central_auto.fixed_width_grip(self.profile):
                    central_auto.check_fixed_hold(row, self.profile)
                else:
                    held(row, self.profile, self.hold_forces)
            except ValueError as exc:
                self.report["grip_stop"] = dict(reason=str(exc), width_m=row["width_m"],
                                                force_n=row["force_n"], can_stamps=stamps)
                raise
        elif not self.reg.station or self.opened:
            require(abs(row["width_m"] - self.width) <= self.opts["gripper_tolerance_m"],
                    "Unexpected open-jaw motion")
        self.previous = Reading(pose, q, row["width_m"], stamps["joint"], row["force_n"])
        if self.tracker is not None:
            self.tracker.sample(stamps["tcp"], pose)
        return self.previous

    def watch_contact(self) -> None:
        if self.grip is None or self.opened or self.transferring:
            return
        now = time.monotonic()
        if now - self.last_lift_sample >= CONTACT_INTERVAL_S:
            self.grip.lift()
            self.last_lift_sample = now

    def observe_tracking(self, k: int, state: Reading) -> None:
        try:
            self.tracking.observe(self.old_stamps["tcp"], state.pose, time.monotonic())
        except ValueError as exc:
            self.report["tracking_stop"] = dict(k=k, measured_pose=state.pose,
                    issued_xyz=self.tracking.reference, anchor=self.tracking.anchor,
                    can_stamps=self.old_stamps.copy(), reason=str(exc))
            raise

    def issue(self, k: int, q: np.ndarray, p: np.ndarray, pct: int, check) -> None:
        state = self.read()
        check(state)
        if self.clock.last is not None:
            require(time.monotonic()-self.clock.last <= MAX_GAP, "Joint stream stalled")
        require(not self.report.get("destination_verified") or self.opened,
                "No arm movement between alignment and release")
        self.observe_tracking(k, state)
        self.watch_contact()
        require(not self.pick_only or pct == LOCAL_SPEED, "Pick-only speed must be 10%")
        require(pct == LOCAL_SPEED or (pct == TRANSFER_SPEED and
                min(p[2], state.pose[2]) >= TRANSFER_MIN + self.reg.extra_m
                and (self.dry or self.transferring)),
                "Invalid high-speed demand")
        if pct != self.last_pct:
            self.check()
            self.driver.robot.set_speed_percent(pct)
            self.last_pct = pct
        self.dev.moving = True
        sent = self.clock.issue()
        self.check()
        require(time.time() - min(self.old_stamps.values()) <= MAX_GAP,
                "Sample became stale before joint dispatch")
        # V4 guards driver health and serializes this call against its watchdog.
        # Deliberately use the ordinary speed-limited joint controller.
        self.driver.command_joint_target_nowait(q)
        done = time.monotonic()
        completed_wall = time.time()
        self.tracking.issued(completed_wall, p)
        self.last_issued_s = completed_wall
        require(done - sent <= MAX_GAP, "Joint send timeout")
        if done - sent >= PERIOD:
            self.clock.not_before = done + PERIOD
        self.record("command", k=k, q=q, pose=p, percent=pct, issued_s=sent,
                    completed_s=done, completed_wall_s=completed_wall, tracking_error_m=self.tracking.error_m,
                    measured_pose=state.pose, measured_q=state.q, width_m=state.width,
                    force_n=state.force, can_stamps=self.old_stamps)

    def settle(self, p: np.ndarray, q: np.ndarray, check, *, deadline: float | None = None) -> Reading:
        self.clock.pause()
        self.tracking.reset()
        stable = 0
        since = -np.inf
        previous = None
        if deadline is None:
            deadline = time.monotonic() + self.rig.config["arm"]["motion_timeout_s"]
        while time.monotonic() < deadline:
            state = self.read()
            check(state)
            self.watch_contact()
            status = self.driver.robot.get_arm_status()
            require(status is not None, "Missing arrival status")
            stamps = np.array([state.stamp, self.old_stamps["tcp"], _feedback_stamp(status)])
            d, r = ga.distance(p, state.pose)
            if np.all(stamps > since):
                stopped = (status.msg.motion_status == 0 and d <= TOL and r <= .02
                           and np.max(abs(q-state.q)) <= .005)
                still = (previous is not None and np.linalg.norm(state.pose[:3]-previous[:3])
                         <= self.rig.config["arm"]["motion_stable_delta_m"])
                stable = stable+1 if stopped and still else 0
                since, previous = stamps, state.pose
                if stable >= 3:
                    self.dev.moving = False
                    return state
            time.sleep(.02)
        raise TimeoutError("Timed out waiting for a verified safety checkpoint")

    def pair(self, label: str, *, after_s=None, side_after_s=None):
        self.check()
        before = time.monotonic()
        while True:
            w, s = self.rig.next_pair()
            now = time.monotonic()
            number, stamp = w.source_frame_number, w.source_timestamp_ms
            require(number > self.last_wrist[0] and stamp > self.last_wrist[1],
                    "Repeated or regressing wrist exposure")
            self.last_wrist = (number, stamp)
            if ((after_s is None or stamp*.001 > after_s)
                    and (side_after_s is None or s.source_timestamp_ms*.001 > side_after_s)):
                break
            require(now-before < .25, "Missing post-settle camera exposure")
            self.check()
        require(before < w.timestamp <= now and max(now-w.timestamp, now-s.timestamp) <= MAX_GAP,
                "Old paired camera image")
        self.record("rgb", label=label, wrist=w.source_frame_number, side=s.source_frame_number,
                    exposure_s=stamp*.001, side_exposure_s=s.source_timestamp_ms*.001,
                    separation_ms=abs(w.source_timestamp_ms - s.source_timestamp_ms))
        out = self.rig.out
        require(cv2.imwrite(str(out / (label+"_wrist.png")), w.color), "Image save failure")
        side = cv2.cvtColor(s.color, cv2.COLOR_BGR2RGB)
        save_rgb(out / (label+"_side.png"), side)
        return w, side

    def stationary(self, state: Reading) -> Reading:
        now = self.read()
        d, r = ga.distance(now.pose, state.pose)
        limit = self.rig.config["arm"]["motion_stable_delta_m"]
        joints = np.abs(now.q - state.q)
        if not (d <= limit and r <= .005 and joints.max() <= .005):
            j = int(joints.argmax())
            raise StationaryMotion(
                f"Motion during stationary check: position {d*1000:.6f}/{limit*1000:g} mm, "
                f"rotation {r:.8f}/0.005 rad, J{j+1} {joints[j]:.8f}/0.005 rad")
        return now

    def image_check(self, event: str, state: Reading, attempt: int = 0, *,
                    retake: int = 0) -> np.ndarray | Alignment:
        if self.tracker is not None:
            self.tracker.barrier()
        source = event.startswith("source")
        verify = not event.endswith("_view")
        prefix = f"{event}_retry{attempt}" if attempt else event
        if retake:
            prefix += f"_retake{retake}"
        g = self.opts["grasp"]
        require(g["consecutive_aligned"] >= 2, "Need two independent wrist exposures")
        results = []
        errors = []
        # The post-processing sample also brackets the next exposure.
        self.stationary(state)
        for i in range(g["consecutive_aligned"]):
            label = f"{prefix}_{i}"
            w, _ = self.pair(label, after_s=state.stamp)
            current = self.stationary(state)
            if self.reg.live:
                row = wrist_measurement(w, current.pose, self.rig.survey, self.opts,
                                        source=source, verify=verify)
            elif source:
                row = detect_mouth(w.color, current.pose, self.opts, self.pitch,
                                   self.rig.wrist.serial, w.source_frame_number, w.timestamp, verify=verify)
            else:
                row = aperture(w.color, current.pose, self.rig.survey, self.reg, verify=verify)
            row["slot"] = self.reg.pair[int(not source)]
            self.record("measurement", label=label, pose=current.pose, source_s=current.stamp, **row)
            if source:
                check_mouth(row, g, strict=False)
                errors.append(row["residual_px"])
            elif self.reg.live:
                errors.append(row["error_m"])
            require(self.reg.valid_slot(int(not source), row["xy_m"]),
                    f"{row['slot']} 腕部定位超出所选孔位范围，停止")
            overlay = w.color.copy()
            cv2.drawMarker(overlay, tuple(np.rint(row["pixel_uv"]).astype(int)),
                           (0, 220, 255), cv2.MARKER_CROSS, 22, 2)
            require(cv2.imwrite(str(self.rig.out / (label+"_mark.png")), overlay), "Mark save failure")
            results.append(row["xy_m"])
            self.stationary(state)
        xy = np.median(results, axis=0)
        spread = np.max(np.linalg.norm(np.asarray(results)-xy, axis=1))
        if spread > .0005:
            raise InconsistentWristMeasurements(
                f"腕部定位不一致，距中值最大偏差 {spread*1000:.3f} mm，限值 0.5 mm")
        if source and verify:
            aligned = max(errors) <= g["tolerance_px"]
            proof = dict(attempt=attempt, aligned=aligned, residuals_px=errors, xy_m=xy)
            self.report["source_checks"].append(proof)
            self.record("source_check", **proof)
            print(f"{self.reg.pair[0]} 复核 {attempt}，最大误差 {max(errors):.3f} px，"
                  + ("对准通过" if aligned else "尚未对准"), flush=True)
            return Alignment(xy, aligned, max(errors))
        if not source and self.reg.live and verify:
            peak = max(errors)
            aligned = peak <= .001
            proof = dict(attempt=attempt, aligned=aligned, residuals_m=errors, xy_m=xy)
            self.report.setdefault("dest_checks", []).append(proof)
            self.record("dest_check", **proof)
            print(f"{self.reg.pair[1]} 对孔复核 {attempt}，最大误差 {peak*1000:.4f} mm，"
                  + ("对准通过" if aligned else "尚未对准"), flush=True)
            return Alignment(xy, aligned, peak_m=peak)
        return xy

    def jaw(self, action: Action, width: float, *, close=False) -> None:
        self.check()
        force = self.opts["grip_force_n"] if close else self.opts["gripper_force_n"]
        open_demand = action.u[6] >= OPEN_BAND
        closed_demand = action.u[6] <= CLOSED_BAND
        require(not self.dry and ((close and width == self.profile["grip_width_m"]
                and closed_demand and force == .3) or
                (not close and force == 1. and
                 ((width == self.reg.open_m and action.k == 0 and open_demand)
                  or (not self.pick_only and width == self.reg.release_m and self.transferring and not self.opened
                      and self.report.get("destination_verified") and self.report["release_attempted"]
                      and closed_demand)))), "Unauthorized jaw request")
        request = dict(k=action.k, actor_mm=action.u[6], width_m=width, force_n=force)
        if action.k and width == self.reg.release_m:
            request["trigger"] = "dest_verified"
        self.report["jaw_requests"].append(request)
        self.record("jaw_request", **request)
        self.dev.arm.move_gripper(width, force, grasp=close, tolerance_m=self.opts["gripper_tolerance_m"])
        self.width = width

    def close_grip(self, a: Action, state: Reading) -> None:
        e = self.evidence
        e.checkpoint("after_descent", state.pose, None if self.reg.station else self.reg.open_m)
        grip = getattr(self, "grip_type", ForceGrip)(e, self.opts, self.profile, self.report)
        now = self.stationary(state)
        require(abs(now.pose[2] - self.reg.grip_z_m) <= TOL
                and np.linalg.norm(self.reg.rack_xyz(now.pose)[:2] - self.reg.axis[0]) <= .001,
                "Moved before grasp")
        self.report["grip_attempted"] = True
        self.jaw(a, e.target_m, close=True)
        grip.settle_close(state.pose)
        if self.reg.live:
            self.profile["held_width_m"] = grip.log["after_close"]["width_m"]
            self.report["held_width_m"] = self.profile["held_width_m"]
        self.grip = grip
        self.baseline = self.lift_frame("before_lift", state)
        self.report["contact_confirmed"] = True

    def lift_frame(self, label: str, state: Reading) -> tuple[np.ndarray, float]:
        current = self.stationary(state)
        _, image = self.pair(label, side_after_s=current.stamp)
        self.stationary(state)
        return lift_sample(self.rig.survey.marks, image)

    def confirm_lift(self, state: Reading) -> None:
        self.grip.settle("force_lift")
        proof = lift_evidence(self.baseline, self.lift_frame("lift", state))
        proof["slot"] = self.reg.pair[0]
        path = self.rig.out / "shaft.json"
        if proof["shadow_candidate"] or proof["difference_candidate"]:
            ga.save(self.rig.out / "shaft_candidate.json", proof)
            print("D415 检出疑似管身，保持原位采集第二帧复核。", flush=True)
            second = lift_evidence(self.baseline, self.lift_frame("lift_confirm", state))
            proof["confirmation"] = second
            proof["detected"] = (second["shadow_candidate"] or second["difference_candidate"]
                                 or second["raw_detected"])
        ga.save(path, proof)
        if not proof["detected"]:
            review = getattr(self.rig, "review_lift", None)
            require(review is not None, "D415 未确认抬升，请核实夹持状态并查看 shaft.json")
            self.report["lift_confirmation"] = "pending"
            require(review(lambda: self.stationary(state)), "操作员未确认抬升")
            self.stationary(state)
        method = "d415" if proof["detected"] else "operator"
        self.report.update(lift_confirmed=True, lift_confirmation=method)
        self.record("lift_confirmation", method=method, slot=proof["slot"])

    def release(self, a: Action, state: Reading) -> Reading:
        require(self.transferring and self.grip is not None and not self.opened
                and self.report.get("lift_confirmed") and self.report.get("destination_verified")
                and not self.report["release_attempted"] and self.report["verified_step"] == a.k,
                "Missing grip, lift or destination evidence")
        # Open at the verified alignment stop without sending another joint target.
        e = self.evidence
        e.checkpoint("before_release", state.pose, self.profile["held_width_m"])
        central_auto.check_station(e.samples, "before_release", self.profile)
        now = self.stationary(state)
        axis_error_m = float(np.linalg.norm(self.reg.rack_xyz(now.pose)[:2] - self.reg.axis[1]))
        self.report["release_axis_error_m"] = axis_error_m
        def at_release(z):
            return abs(z - self.reg.align_m) <= TOL

        require(at_release(now.pose[2]) and axis_error_m <= .001,
                "Alignment changed before opening")
        if self.press:
            from .post_press import check_plans, press_context
            check_plans(self.rig.config, self.rig.survey, self.reg, self.profile, now, self.rig.out)
            now = self.stationary(state)
            require(abs(now.pose[2] - self.reg.align_m) <= TOL
                    and np.linalg.norm(self.reg.rack_xyz(now.pose)[:2]-self.reg.axis[1]) <= .001,
                    "Alignment lost during press preflight")
        action = "对孔通过，原位开爪自由落管"
        print(f"[PPO] {self.reg.pair[1]} {action}，Z={now.pose[2]*1000:.2f} mm", flush=True)
        self.report.update(release_attempted=True,
                           placement="drop_at_alignment")
        self.jaw(a, self.reg.release_m)
        self.opened = True
        # No visual decision follows release. Keep fresh pose and jaw feedback.
        e.capture_images = False
        e.checkpoint("after_release", state.pose, self.reg.release_m)
        central_auto.check_station(e.samples, "after_release", self.profile, open_width_m=self.reg.release_m)
        released = self.stationary(state)
        if self.press:
            # Recompute clearance from the actual opening. The press and return
            # are planned from the measured high stop before the jaws close.
            self.post = press_context(self.rig.config, self.rig.survey, self.reg, self.profile, released)
        else:
            require(at_release(released.pose[2]) and
                    np.linalg.norm(self.reg.rack_xyz(released.pose)[:2] - self.reg.axis[1]) <= .001,
                    "Release pose changed during opening")
        self.report.update(release_verified=True, release_z_m=released.pose[2])
        return released

    def event(self, name: str, a: Action, state: Reading, *, retake: int = 0):
        require(not self.dry, "No physical contact event on dry run")
        self.check()
        e = self.evidence
        label = name.replace("_verified", "_checking")
        print(f"[PPO {a.k:03d}] {label}  Z={1000*state.pose[2]:.1f} mm", flush=True)
        if name == "initial_open":
            self.jaw(a, self.reg.open_m)
            self.dev.verify_pose(state.pose, self.reg.open_m)
        elif name in ("source_view", "source_verified", "dest_view", "dest_entry", "dest_verified"):
            xy = self.image_check(name, state, retake=retake)
            if name == "dest_verified" and not self.reg.live:
                self.report.update(destination_verified=True, verified_step=a.k, verified_xy_m=xy)
            return xy
        elif name == "close":
            self.close_grip(a, state)
        elif name == "lift":
            self.confirm_lift(state)
        elif name == "clearance":
            self.grip.settle("force_lift")
            for key in ("after_lift", "before_transfer"):
                e.checkpoint(key, state.pose, self.profile["held_width_m"])
                self.grip.record_hold(key)
            require(self.report["lift_confirmed"], "No independent lift proof")
            self.report["contact"] = central_auto.confirm_pick(e, self.profile,
                                                              visual_lift=self.report["lift_confirmed"])
            self.transferring = not self.pick_only
        elif name == "over_destination":
            e.checkpoint("at_hover", state.pose, self.profile["held_width_m"])
            central_auto.check_station(e.samples, "at_hover", self.profile)
        elif name == "release":
            return self.release(a, state)
        elif name == "withdrawn":
            e.checkpoint("retreat", state.pose, self.reg.release_m)
            central_auto.check_station(e.samples, "retreat", self.profile, open_width_m=self.reg.release_m)
        else:
            raise ValueError("Unknown actor event")
        self.stationary(state)
