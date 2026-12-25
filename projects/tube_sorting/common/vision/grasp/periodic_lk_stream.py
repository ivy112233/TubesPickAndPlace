"""Predicted LK with asynchronous periodic rim correction and bounded native history."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import cv2
import numpy as np

from .periodic_lk import FlowOnlyLK, compact
from .inner_rim import InnerRimCenter
from tube_sorting.common.workflow.errors import ExecutionCancelled, TaskError
from tube_sorting.common.workflow.types import Frame


STARTUP_MAX_AGE_S = .050
STARTUP_REQUIRED_FRAMES = 3
MAX_OUTPUT_AGE_S = .250
# Keep a detector update on the tracked side of the inter-mouth midpoint.
# The F5/F4 switch started at 0.448 pitch. Check both images in their own scale.
MAX_CORRECTION_PITCH = .25


def fresh_tracker(options, frame, measurement, pitch, transform=None, dt=None, *, max_level=3):
    """Initialize new real corners; preserve motion without inventing detector velocity."""
    tracker = FlowOnlyLK(options, window=21, levels=max_level, prediction=True, transform="similarity")
    tracker.seed(frame, measurement, pitch)
    if transform is not None:
        previous = cv2.transform(tracker.points, cv2.invertAffineTransform(np.asarray(transform)))
        tracker.velocity = ((tracker.points-previous)/dt).reshape(-1, 2)
    return tracker


class CorrectionEngine:
    """One LK writer; one bounded background detector; timestamp-aligned catch-up."""

    def __init__(self, options, frame, measurement, pitch, *, event=lambda *a, **k: None,
                 interval=5, history_frames=180, executor=None, detector=None, max_level=3):
        self.options, self.event = options, event
        self.tracker = fresh_tracker(options, frame, measurement, pitch, max_level=max_level)
        self.history = deque([frame], maxlen=history_frames)
        self.interval, self.updates = interval, 0
        self.executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="rim-detect")
        self.detector = detector or InnerRimCenter(options)
        self.future = self.job = None
        self.result = {"accepted": True, "center_px": measurement["center_px"],
                       "flow_ellipse": compact(measurement), "scale_px": pitch,
                       "current_points_px": self.tracker.points.reshape(-1, 2), "seed": True}

    def _detect(self, frame, hint, pitch):
        start = time.monotonic()
        try:
            found = self.detector.estimate(frame, hint, pitch)
            result = {"measurement": compact(found.diagnostics)}
        except TaskError as error:
            diag = self.detector.last_diagnostics[1] if self.detector.last_diagnostics else {}
            result = {"rejected": str(error), "diagnostics": {k: diag[k] for k in (
                "roi", "pitch_px", "rejected_candidates_by_condition", "error") if k in diag}}
        return {**result, "detection_ms": 1000*(time.monotonic()-start)}

    def _apply_ready(self, current):
        if self.future is None or not self.future.done():
            return
        detection = self.future.result()  # Unexpected worker faults fail the run.
        job = self.job
        self.future = self.job = None
        meta = {"source_frame_number": job["frame"].number, "source_captured_at": job["frame"].captured_at,
                "current_frame_number": current.number, "latency_s": time.monotonic()-job["submitted_at"], **detection}
        if "rejected" in detection:
            self.event("detection_rejected", **meta)
            return
        history = list(self.history)
        if job["frame"].number < history[0].number:
            self.event("correction_rejected", reason="source frame evicted from bounded history", **meta)
            return
        measurement = detection["measurement"]
        source_delta = float(np.linalg.norm(np.asarray(measurement["center_px"]) - job["center_px"]))
        source_limit = MAX_CORRECTION_PITCH * job["pitch"]
        meta.update(source_correction_px=source_delta, source_limit_px=source_limit)
        if not (np.isfinite([source_delta, source_limit]).all() and source_delta < source_limit):
            self.event("correction_rejected", reason="source correction outside tracked mouth", **meta)
            return
        ratio = np.sqrt(np.prod(measurement["ellipse_axes_px"])/np.prod(job["ellipse_axes_px"]))
        try:
            candidate = fresh_tracker(self.options, job["frame"], measurement, job["pitch"]*ratio,
                                      job["transform"], job["dt"], max_level=self.tracker.levels)
            count = 0
            candidate_result = {"center_px": measurement["center_px"], "flow_ellipse": measurement}
            for frame in history:
                if frame.number <= job["frame"].number:
                    continue
                if frame.number != candidate.previous.number+1:
                    raise RuntimeError("Correction history has a source frame gap")
                candidate_result = candidate.advance(frame)
                if not candidate_result["accepted"]:
                    raise RuntimeError(candidate_result["error"])
                count += 1
            if candidate.previous.number != current.number:
                raise RuntimeError("Correction did not catch up to the current frame")
        except (RuntimeError, ValueError, cv2.error) as error:
            self.event("correction_rejected", reason=str(error), **meta)
            return
        # Commit only the tracker already advanced to the current image. Never
        # publish a delayed detector center as a current-frame measurement.
        current_delta = float(np.linalg.norm(np.subtract(candidate_result["center_px"], self.result["center_px"])))
        current_limit = MAX_CORRECTION_PITCH * self.tracker.scale_px
        meta.update(current_correction_px=current_delta, current_limit_px=current_limit)
        if not (np.isfinite([current_delta, current_limit]).all() and current_delta < current_limit):
            self.event("correction_rejected", reason="replayed correction outside tracked mouth", **meta)
            return
        self.tracker = candidate
        self.result = {**candidate_result, "accepted": True, "scale_px": candidate.scale_px,
                       "current_points_px": candidate.points.reshape(-1, 2),
                       "correction_source_frame": job["frame"].number}
        self.event("correction_applied", replayed_frames=count, center_px=self.result["center_px"], **meta)

    def advance(self, frame):
        if frame.number != self.tracker.previous.number+1:
            raise TaskError("recognition", "lk_frame_gap", "Native LK input has a missing/reordered frame")
        dt = frame.captured_at-self.tracker.previous.captured_at
        result = self.tracker.advance(frame)
        if not result["accepted"]:
            self.event("lk_failure", source_frame_number=frame.number, captured_at=frame.captured_at,
                       previous_frame_number=self.tracker.previous.number,
                       previous_center_px=self.tracker.measurement["center_px"], **result)
            raise TaskError("recognition", "lk_lost", result["error"], frame_number=frame.number)
        self.result = result
        self.history.append(frame)
        self.updates += 1
        self._apply_ready(frame)
        if self.updates % self.interval == 0:
            if self.future is not None:
                self.event("detection_busy_skipped", source_frame_number=frame.number)
            else:
                # After an applied correction use its current similarity motion.
                transform = np.asarray(self.result.get("point_transform", result["point_transform"]))
                self.job = {"frame": frame, "pitch": self.tracker.scale_px,
                            "center_px": np.asarray(self.result["center_px"]).copy(),
                            "ellipse_axes_px": np.asarray(self.tracker.measurement["ellipse_axes_px"]).copy(),
                            "transform": transform.copy(), "dt": dt, "submitted_at": time.monotonic()}
                self.future = self.executor.submit(self._detect, frame, self.job["center_px"].copy(), self.tracker.scale_px)
                self.event("detection_submitted", source_frame_number=frame.number, captured_at=frame.captured_at)
        return self.result

    def close(self):
        if self.future is not None:
            self.event("detection_discarded_on_close", source_frame_number=self.job["frame"].number)
        self.executor.shutdown(wait=True, cancel_futures=True)


class LiveLKStream:
    """Subscribe to the existing LiveCamera owner; capture callbacks only enqueue."""

    def __init__(self, devices, options, recorder, *, capacity=180, max_age_s=MAX_OUTPUT_AGE_S,
                 on_result=None, on_event=None, max_level=3):
        self.devices, self.options, self.recorder = devices, options, recorder
        self.max_level = max_level
        self.capacity, self.max_age_s = capacity, max_age_s
        self.startup_max_age_s = min(STARTUP_MAX_AGE_S, max_age_s)
        self.startup_streak = 0
        self.on_result, self.on_event = on_result, on_event
        self.condition = threading.Condition()
        self.pending = deque()
        self.active = False
        self.closed = False
        self.error = self.latest = self.engine = self.thread = None
        devices.camera.subscribe(self.receive)

    def receive(self, sample):
        with self.condition:
            if self.closed or self.error is not None:
                return
            if sample.source_frame_number is None:
                self.error = RuntimeError("Native camera frame number is required")
            elif len(self.pending) >= self.capacity:
                if self.active:
                    self.error = RuntimeError("LK input queue overflow; no frames silently dropped")
                else:
                    self.pending.popleft()  # bounded pre-initialization look-back
            if self.error is None:
                self.pending.append(Frame("wrist", str(self.devices.config["camera"]["serial"]),
                                          sample.source_frame_number, sample.timestamp, sample.color,
                                          sample.source_timestamp_ms))
            self.condition.notify_all()

    def start(self, frame, measurement, pitch):
        with self.condition:
            self.check(require_ready=False)
            if not any(f.number == frame.number and f.captured_at == frame.captured_at for f in self.pending):
                raise RuntimeError("Seed not found in native camera history")
            self.pending = deque(f for f in self.pending if f.number > frame.number)
            self.engine = CorrectionEngine(self.options, frame, measurement, pitch, event=self._event,
                                           history_frames=self.capacity, max_level=self.max_level)
            self.latest = (frame, self.engine.result)
            if self.on_result is not None:
                self.on_result(frame, self.engine.result)
            self.active = True
            self.thread = threading.Thread(target=self._run, name="live-predicted-lk", daemon=True)
            self.thread.start()

    def _run(self):
        try:
            while True:
                with self.condition:
                    while not self.pending and not self.closed:
                        self.condition.wait(.05)
                    if self.closed:
                        return
                    frame = self.pending.popleft()
                result = self.engine.advance(frame)
                self.recorder.event("lk_result", source_frame_number=frame.number,
                                    image_host_monotonic_s=frame.captured_at, **result)
                self._publish_result(frame, result)
                if self.on_result is not None:
                    self.on_result(frame, result)
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def _publish_result(self, frame, result):
        # CorrectionEngine enforces consecutive native frames. Count each accepted
        # update once here, never the seed or repeated polls of the same result.
        with self.condition:
            age = time.monotonic() - frame.captured_at
            if 0 <= age <= self.startup_max_age_s:
                self.startup_streak = min(self.startup_streak + 1, STARTUP_REQUIRED_FRAMES)
            else:
                self.startup_streak = 0
            self.latest = (frame, result)
            self.condition.notify_all()

    def _event(self, kind, **values):
        self.recorder.event(kind, **values)
        if self.on_event is not None:
            self.on_event(kind, **values)

    def check(self, *, require_ready=True):
        self.recorder.check()
        if self.devices.cancel_event is not None and self.devices.cancel_event.is_set():
            raise ExecutionCancelled("LK alignment cancelled")
        if self.error is not None:
            raise self.error
        if self.devices.camera.error is not None:
            raise self.devices.camera.error
        if require_ready:
            if self.latest is None or time.monotonic()-self.latest[0].captured_at > self.max_age_s:
                raise TaskError("recognition", "lk_stale", "LK output is older than 250ms")

    def wait_ready(self, timeout_s=10.):
        deadline = time.monotonic()+timeout_s
        with self.condition:
            while True:
                self.check(require_ready=False)
                now = time.monotonic()
                if self.closed:
                    raise RuntimeError("LK stream closed before approach")
                if now >= deadline:
                    raise RuntimeError(f"LK failed to catch up before approach: need {STARTUP_REQUIRED_FRAMES} "
                                       f"consecutive results within {self.startup_max_age_s * 1000:g} ms")
                if (self.startup_streak >= STARTUP_REQUIRED_FRAMES
                        and 0 <= now - self.latest[0].captured_at <= self.startup_max_age_s):
                    return self.latest
                self.condition.wait(min(.02, deadline - now))

    def current(self):
        with self.condition:
            self.check()
            return self.latest

    def close(self):
        self.devices.camera.unsubscribe(self.receive)
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.thread:
            self.thread.join(timeout=10.)
            if self.thread.is_alive():
                raise RuntimeError("LK worker did not stop")
        if self.engine:
            self.engine.close()
        # A final frame can fail between the last arrival check and unsubscribe.
        # Complete cleanup, then surface that fault before allowing servo/grasp.
        if self.error is not None:
            raise self.error
