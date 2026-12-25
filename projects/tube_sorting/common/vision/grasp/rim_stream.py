"""Continuously track a target and independently measure its pale mouth rim."""

import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from typing import Iterator

import numpy as np

from tube_sorting.common.workflow.errors import ExecutionCancelled, TaskError
from tube_sorting.common.workflow.types import Frame, TubeCenter, finite_vector

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def prediction_center(frame, hint, pitch, tracking=None, *, seed_rack_z_m=None):
    """Represent a TAPIR prediction (or initial projected seed), never a rim measurement."""
    hint = finite_vector(hint, 2, "tracking centre")
    height, width = frame.color.shape[:2]
    diagnostics = {"hint_px": hint, "pitch_px": pitch,
                   "center_semantics": "tapir_prediction" if tracking is not None else "slot_projection_seed"}
    if tracking is None and seed_rack_z_m is not None:
        diagnostics.update(center_semantics="mouth_projection_seed", rack_z_m=seed_rack_z_m)
    if tracking is not None:
        diagnostics["tracking"] = dict(tracking)
    if not (0 <= hint[0] < width and 0 <= hint[1] < height):
        raise TaskError("recognition", "tracking_out_of_frame", "TAPIR centre left the D435 image",
                        frame_number=frame.number, center_px=hint.tolist())
    source = ("v1_6_tracking_prediction" if tracking is not None
              and tracking.get("backend") == "v1_6_optical_flow" else diagnostics["center_semantics"])
    return TubeCenter(hint, max(1.01, .3 * pitch), frame.number, frame.captured_at,
                      source,
                      float((tracking or {}).get("mean_confidence", 1.)), diagnostics)


class RimStream:
    """Track approach continuously; servo waits for post-request measured frames."""

    def __init__(self, devices, tracker, estimator, pitch, timeout_s, record,
                 *, startup_timeout_s=30., warmup_frames=3, tapir_only=False,
                 jaw_switch=None, record_occlusion=None, recovery_output=None,
                 recovery_factory=None, keep_recovery_in_rim=False,
                 stop_tracking_after_first_rim=False):
        if not np.isfinite(startup_timeout_s) or startup_timeout_s <= 0:
            raise ValueError("Tracking startup timeout must be finite and positive")
        if type(warmup_frames) is not int or warmup_frames < 1:
            raise ValueError("Tracking warmup requires a positive frame count")
        if stop_tracking_after_first_rim and (not keep_recovery_in_rim or jaw_switch is None):
            raise ValueError("Rim-only handoff requires the observation-2 recovery/measurement prior")
        self.devices, self.tracker, self.estimator = devices, tracker, estimator
        self.pitch, self.timeout_s, self.record = pitch, timeout_s, record
        self.startup_timeout_s, self.warmup_frames = startup_timeout_s, warmup_frames
        self.tapir_only = tapir_only
        self.rim_requested_at = None
        self.rim_measurement_deadline = None
        self.keep_recovery_in_rim = keep_recovery_in_rim
        self.measurement_recovery_started = False
        self.stop_tracking_after_first_rim = stop_tracking_after_first_rim
        self.rim_only = False
        self.measurement_pause_requested = False
        self.measurement_paused = False
        self.jaw_switch, self.record_occlusion = jaw_switch, record_occlusion
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest = self.error = self.thread = None
        self.started_at = None
        self.startup = {"state": "not_started", "stage": "not_started"}
        self.recovery = None
        if jaw_switch is not None:
            from .tracking_recovery import TrackingRecovery
            factory = recovery_factory or TrackingRecovery
            self.recovery = factory(tracker, devices, jaw_switch, recovery_output)
            jaw_switch.recovery = self.recovery
            devices.tracking_feedback_enabled = True

    def start(self, frame, center):
        """Start one inference owner; the caller never initializes query state."""
        if self.thread is not None:
            raise RuntimeError("Grasp vision stream already started")
        self.initial_frame, self.initial_measurement = frame, center
        self.initial_center = center.center_px.copy()
        self.initial_frame_time = frame.captured_at
        self.started_at = time.monotonic()
        self.startup = {"state": "starting", "stage": "starting",
                        "warmup_frames": 0 if getattr(self.tracker, "prewarmed", False) else self.warmup_frames,
                        "timeout_s": self.startup_timeout_s}
        owner = getattr(self.tracker, "inference_worker", None)
        if owner is not None:
            self.thread = owner.submit(self._run)
        else:
            self.thread = threading.Thread(target=self._run, name="v4-grasp-rim", daemon=True)
            self.thread.start()
        return self

    def startup_status(self):
        """Read progress/timing without accessing the CUDA model."""
        with self.condition:
            status = dict(self.startup)
            if self.started_at is not None:
                status["elapsed_s"] = status.get(
                    "ready_elapsed_s", time.monotonic() - self.started_at)
            status["worker_alive"] = self.thread is not None and self.thread.is_alive()
            return status

    def _startup_stage(self, stage):
        with self.condition:
            self.startup["stage"] = stage
            self.condition.notify_all()
        logger.debug(f"[tracking-startup] {stage}")

    def _check_cancelled(self):
        if self.stop.is_set():
            return False
        check = getattr(self.devices, "check_tracking_cancelled", None) or getattr(self.devices, "check", None)
        if check is not None:
            check()
        return not self.stop.is_set()

    def _observe_tracking(self, frame, valid):
        if self.jaw_switch is None:
            return False
        control = self.jaw_switch
        count = self.tracker.diagnostics.get("visible_points")
        capture = control.should_capture_low(count, self.tracker.diagnostics)
        if capture:
            # Finish pairing before pending=True becomes visible to the motion owner.
            self.recovery.capture_low(frame, self.pitch*self.tracker.scale)
        return control.observe(frame, self.tracker.diagnostics, valid)

    def _run(self):
        try:
            with self.condition:
                self.startup["worker_thread_id"] = threading.get_ident()
            if not self._check_cancelled():
                return
            preloaded = bool(getattr(self.tracker, "prewarmed", False))
            self._startup_stage("seeding_current_target_on_preloaded_gpu" if preloaded else
                                "initializing_" + getattr(self.tracker, "backend", "tapir"))
            started = time.monotonic()
            self.tracker.initialize(self.initial_frame, self.initial_measurement)
            with self.condition:
                self.startup["initialization_s"] = time.monotonic() - started
                self.startup["persistent_gpu_owner"] = getattr(self.tracker, "inference_worker", None) is not None
                self.startup["gpu_preload_thread_id"] = (None if not self.startup["persistent_gpu_owner"] else
                                                          self.tracker.inference_worker.worker.ident)
            if preloaded:
                logger.debug(f"[tracking-startup] current_target_seed_ready "
                      f"elapsed={self.startup['initialization_s']:.3f}s; "
                      f"persistent_gpu_owner={self.startup['persistent_gpu_owner']}")
            if not self._check_cancelled():
                return
            started = time.monotonic()
            if not getattr(self.tracker, "prewarmed", False):
                self._startup_stage("warming_up_" + getattr(self.tracker, "backend", "tapir"))
                for index in range(self.warmup_frames):
                    if not self._check_cancelled():
                        return
                    # Artificial warmup frames never authorize actual motion.
                    warm_frame = replace(self.initial_frame,
                                         number=self.initial_frame.number + index + 1)
                    self.tracker.advance(warm_frame)
                if not self._check_cancelled():
                    return
                # Discard artificial causal history, on the same CUDA owner.
                self.tracker.initialize(self.initial_frame, self.initial_measurement)
            with self.condition:
                self.startup["warmup_s"] = time.monotonic() - started
                self.startup["model_preloaded"] = bool(getattr(self.tracker, "prewarmed", False))
            if not self._check_cancelled():
                return
            self._startup_stage("awaiting_first_fresh_measurement")
            previous_frame_time = self.initial_frame_time
            while self._check_cancelled():
                if not self._wait_for_measurement_resume():
                    return
                # Change modes only on the inference owner, between frames.
                # Keep the TAPIR owner; only the observation-2 workflow retains
                # its hold/reseed control during measured-rim servo.
                with self.condition:
                    if self.rim_requested_at is not None:
                        self.tapir_only = False
                        if not self.keep_recovery_in_rim:
                            self.jaw_switch = None
                        elif not self.measurement_recovery_started:
                            self.recovery.begin_measurements()
                            self.jaw_switch.resume_measurements(deadline=self.rim_measurement_deadline)
                            self.measurement_recovery_started = True
                recovery = self.recovery if self.jaw_switch is not None else None
                frame = self.devices.next_frame()
                if not self._check_cancelled():
                    return
                if (previous_frame_time is not None and frame.captured_at <= previous_frame_time):
                    raise TaskError("recognition", "tracking_frame_regressed", "Wrist timestamp did not advance")
                previous_frame_time = frame.captured_at
                if self.rim_only:
                    hint, pitch, prior_source = self.recovery.measurement_prior(frame, None, self.pitch)
                    center = self.estimator.estimate(frame, hint, pitch)
                    center.diagnostics.update(rim_prior_source=prior_source,
                                              tracking={"backend": "disabled_after_rim_handoff"})
                    self.recovery.remember(frame, center)
                    self.record(frame, center)
                    with self.condition:
                        self.latest = (frame, center)
                        self.condition.notify_all()
                    continue
                try:
                    process_frame = True if recovery is None else recovery.before_frame(frame)
                except Exception:
                    action = None if recovery is None else recovery.action_diagnostics
                    if action is not None and action[0] == frame.number:
                        self.estimator.last_diagnostics = (frame, action[1])
                        if self.record_occlusion is not None:
                            self.record_occlusion(frame, action[1])
                    raise
                if recovery is not None and recovery.pitch_override is not None:
                    self.pitch = recovery.pitch_override
                    recovery.pitch_override = None
                if not process_frame:
                    self.jaw_switch.heartbeat(frame)
                    diagnostics = {"center_semantics": "tapir_occluded", "tracking": {},
                                   "error": "TAPIR paused during held-pose tracking recovery",
                                   "jaw_switch": self.jaw_switch.state()}
                    action = recovery.action_diagnostics
                    if action is not None and action[0] == frame.number:
                        diagnostics = action[1]
                    self.estimator.last_diagnostics = (frame, diagnostics)
                    if self.record_occlusion is not None:
                        self.record_occlusion(frame, diagnostics)
                    continue
                try:
                    hint = self.tracker.advance(frame)
                except Exception as error:
                    diagnostics = {"center_semantics": "tapir_failure", "error": str(error),
                                   "tracking": dict(getattr(self.tracker, "diagnostics", {}))}
                    self.estimator.last_diagnostics = (frame, diagnostics)
                    if self._observe_tracking(frame, False):
                        diagnostics["center_semantics"] = "tapir_occluded"
                        diagnostics["jaw_switch"] = self.jaw_switch.state()
                        if self.record_occlusion is not None:
                            self.record_occlusion(frame, diagnostics)
                        self.jaw_switch.grace()
                        continue
                    raise
                if self.jaw_switch is not None:
                    valid = (not self.jaw_switch.recovering
                             or self.tracker.diagnostics.get("inlier_points", 0) >= 6)
                    recovering = self._observe_tracking(frame, valid)
                    if recovering and getattr(self.jaw_switch, "suppress_pending_predictions", False):
                        diagnostics = {"center_semantics": "tapir_occluded",
                                       "tracking": dict(self.tracker.diagnostics),
                                       "error": "Low effective points; holding for measured-mouth reseed"}
                        if self.record_occlusion is not None:
                            self.record_occlusion(frame, diagnostics)
                        continue
                if not self._check_cancelled():
                    return
                scale = self.tracker.scale
                if not np.isfinite(scale) or scale <= 0:
                    raise TaskError("recognition", "tracking_scale_invalid", "Invalid TAPIR scale")
                pitch = self.pitch * scale
                if self.tapir_only:
                    center = prediction_center(frame, hint, pitch, self.tracker.diagnostics)
                    self.estimator.last_diagnostics = (frame, center.diagnostics)
                else:
                    prior_source = "tapir"
                    if self.keep_recovery_in_rim and recovery is not None:
                        hint, pitch, prior_source = recovery.measurement_prior(frame, hint, pitch)
                    try:
                        center = self.estimator.estimate(frame, hint, pitch)
                    except Exception:
                        if self.estimator.last_diagnostics is not None:
                            _, diagnostics = self.estimator.last_diagnostics
                            diagnostics.update(tracking=dict(self.tracker.diagnostics),
                                               rim_prior_source=prior_source)
                        raise
                    center.diagnostics["rim_prior_source"] = prior_source
                if (self.rim_requested_at is None
                        and not -.02 <= time.monotonic() - frame.captured_at <= self.timeout_s):
                    raise TaskError("recognition", "tracking_stale", "Rim measurement exceeded its time budget")
                center.diagnostics["tracking"] = dict(self.tracker.diagnostics)
                if recovery is not None:
                    recovery.remember(frame, center)
                retire = self.stop_tracking_after_first_rim and center.source == "pale_rim_ransac"
                if retire:
                    center.diagnostics["tracking_retired_after_this_frame"] = True
                if self.jaw_switch is not None:
                    center.diagnostics["jaw_switch"] = self.jaw_switch.state()
                if not self._check_cancelled():
                    return
                with self.condition:
                    self.latest = (frame, center)
                    published = getattr(self.jaw_switch, "published", None)
                    if published is not None:
                        published(frame, measured=center.source == "pale_rim_ransac")
                    if retire:
                        # Publish/acknowledge before retiring the control the motion
                        # owner is waiting on. The condition keeps servo waiting
                        # until TAPIR/control retirement is complete.
                        with self.jaw_switch.lock:
                            self.jaw_switch.enabled = False
                            self.jaw_switch.mode, self.jaw_switch.stage = "final", "rim_only"
                        self.jaw_switch = None
                        self.keep_recovery_in_rim = False
                        self.rim_only = True
                    if (self.startup["state"] == "starting"
                            and (recovery is None or recovery.latest is not None)
                            and -.02 <= time.monotonic() - frame.captured_at <= self.timeout_s):
                        self.startup.update(
                            state="ready", stage="ready",
                            ready_elapsed_s=time.monotonic() - self.started_at,
                            first_frame_number=frame.number,
                            first_frame_captured_at=frame.captured_at,
                            first_frame_age_s=time.monotonic() - frame.captured_at)
                    self.condition.notify_all()
                # Image/JSON persistence must not precede the recovered-result
                # publication handshake used by the motion owner's watchdog.
                self.record(frame, center)
        except Exception as error:
            if self.jaw_switch is not None:
                with self.jaw_switch.lock:
                    self.jaw_switch.error = error
            with self.condition:
                self.error = error
                if self.startup["state"] != "ready":
                    self.startup.update(state="failed", error=str(error))
                self.condition.notify_all()
        finally:
            if self.recovery is not None:
                try:
                    self.recovery.persist_latest()
                except Exception as error:
                    with self.condition:
                        self.error = error
                        self.condition.notify_all()

    def wait_ready(self, service=None):
        """Allow cold start, then require a fresh, ordinary measured frame."""
        if self.started_at is None:
            raise RuntimeError("Grasp vision stream has not started")
        if service is not None:
            deadline = self.started_at + self.startup_timeout_s
            while True:
                self._check_cancelled()
                if time.monotonic() >= deadline:
                    raise TaskError("recognition", "tracking_startup_timeout",
                                    "Tracking startup produced no fresh centre", startup=self.startup_status())
                service()  # Outside the condition: inference must keep publishing.
                try:
                    return self._wait(deadline=min(deadline, time.monotonic()+.05), require_ready=True)
                except TaskError as error:
                    if error.code != "tracking_timeout" or self.error is error:
                        raise
        return self._wait(deadline=self.started_at + self.startup_timeout_s,
                          startup=True)

    def check(self):
        """Propagate worker errors; retain the age watchdog only during tracking."""
        with self.condition:
            if self.error is not None:
                raise self.error
            if self.rim_requested_at is not None:
                if self.stop.is_set() or (self.thread is not None and not self.thread.is_alive()):
                    raise TaskError("recognition", "rim_worker_stopped", "Mouth measurement worker stopped")
                # get() waits for a new post-settle image with its own deadline.
                # Detection/logging duration is not a missing-camera heartbeat.
                return
            if self.jaw_switch is not None and self.jaw_switch.grace():
                return
            if self.latest is None or time.monotonic() - self.latest[0].captured_at > self.timeout_s:
                raise TaskError("recognition", "tracking_stale", "No fresh measured rim centre")

    def get(self, *, after=None, captured_after=None, wait_s=3.):
        deadline = time.monotonic() + wait_s
        if not self.keep_recovery_in_rim or self.rim_requested_at is None:
            return self._wait(deadline=deadline, after=after, captured_after=captured_after)
        while True:
            self.service_recovery()  # Outside the vision condition; owner thread only.
            if time.monotonic() >= deadline:
                raise TaskError("recognition", "tracking_timeout", "No fresh rim before the measurement deadline")
            try:
                return self._wait(deadline=min(deadline, time.monotonic() + .05),
                                  after=after, captured_after=captured_after)
            except TaskError as error:
                if (error.code != "tracking_timeout" or self.error is error
                        or time.monotonic() >= deadline or self.stop.is_set()):
                    raise

    def service_recovery(self):
        """Let the motion owner handle a measured-rim recovery without a new XY target."""
        if self.keep_recovery_in_rim and self.rim_requested_at is not None and self.jaw_switch is not None:
            return self.jaw_switch.service()
        return False

    def _wait_for_measurement_resume(self) -> bool:
        """Acknowledge pause on the visual owner, after its in-flight work ends."""
        with self.condition:
            while self.measurement_pause_requested:
                if not self._check_cancelled():
                    return False
                self.measurement_paused = True
                self.latest = None
                self.condition.notify_all()
                self.condition.wait(.05)
            self.measurement_paused = False
            self.condition.notify_all()
        return self._check_cancelled()

    @contextmanager
    def pause_measurements(self, *, timeout_s: float) -> Iterator[None]:
        """Pause across a jaw-width change; resume only after the motion owner settles."""
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Invalid measurement pause timeout")
        deadline = time.monotonic() + timeout_s
        with self.condition:
            if self.rim_requested_at is None or self.thread is None:
                raise RuntimeError("Measurement pause requires the measured-rim stage")
            if self.measurement_pause_requested:
                raise RuntimeError("Measurement pause is already active")
            self.measurement_pause_requested = True
            self.condition.notify_all()
        try:
            with self.condition:
                while not self.measurement_paused:
                    if not self._check_cancelled():
                        raise ExecutionCancelled("Measurement pause cancelled")
                    if self.error is not None:
                        raise self.error
                    if not self.thread.is_alive():
                        raise TaskError("recognition", "rim_worker_stopped", "Mouth measurement worker stopped")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TaskError("recognition", "rim_pause_timeout", "Measurement pause deadline expired")
                    self.condition.wait(min(.05, remaining))
            yield
        finally:
            with self.condition:
                self.latest = None
                self.measurement_pause_requested = False
                self.condition.notify_all()

    def enable_rim_measurements(self, *, timeout_s: float) -> tuple[Frame, TubeCenter]:
        """At the verified coarse pose, require a new measured rim before servo."""
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Rim handoff timeout must be finite and positive")
        with self.condition:
            if self.startup["state"] != "ready" or self.stop.is_set():
                raise RuntimeError("Rim handoff requires a running, ready tracker")
            if self.jaw_switch is not None:
                state = self.jaw_switch.state()
                if state["mode"] != "final" or state["recovering"] or state["pending"]:
                    raise RuntimeError("Finalize the tracking jaw width before rim handoff")
            self.rim_requested_at = time.monotonic()
            requested_at = self.rim_requested_at
            self.rim_measurement_deadline = requested_at + timeout_s
        deadline = self.rim_measurement_deadline
        after = None
        while True:
            frame, center = self.get(after=after, captured_after=requested_at,
                                     wait_s=max(.001, deadline - time.monotonic()))
            if center.source == "pale_rim_ransac":
                return frame, center
            # An in-flight prediction may finish after the request. It cannot
            # satisfy the handoff or become a servo input.
            after = frame.number

    def _wait(self, *, deadline, startup=False, after=None, captured_after=None, require_ready=False):
        with self.condition:
            while True:
                if not self._check_cancelled():
                    raise ExecutionCancelled("Grasp vision wait cancelled")
                if self.error is not None:
                    raise self.error
                if startup and time.monotonic() >= deadline:
                    raise TaskError(
                        "recognition", "tracking_startup_timeout",
                        "Tracking startup produced no fresh measured rim centre",
                        startup=self.startup_status())
                if self.latest is not None:
                    frame, center = self.latest
                    if ((not (startup or require_ready) or self.startup["state"] == "ready")
                            and (after is None or frame.number > after)
                            and (captured_after is None or frame.captured_at >= captured_after)
                            and (self.rim_requested_at is not None and not (startup or require_ready)
                                 or -.02 <= time.monotonic() - frame.captured_at <= self.timeout_s)):
                        return frame, center
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.stop.is_set():
                    if startup:
                        raise TaskError(
                            "recognition", "tracking_startup_timeout",
                            "Tracking startup produced no fresh measured rim centre",
                            startup=self.startup_status())
                    raise TaskError("recognition", "tracking_timeout", "No current measured rim centre")
                self.condition.wait(min(.05, remaining))

    def close(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        if self.thread is not None:
            # A CUDA call cannot be interrupted by a Python Event. Drain the
            # remaining cold-start budget on cancellation instead of abandoning
            # an initializer that legitimately takes more than four seconds.
            remaining = (0. if self.started_at is None else
                         self.started_at + self.startup_timeout_s - time.monotonic())
            self.thread.join(timeout=max(4., remaining))
            if self.thread.is_alive():
                raise RuntimeError("Grasp vision worker did not stop")
        if self.recovery is not None:
            self.recovery.close()
            self.devices.tracking_feedback_enabled = False
