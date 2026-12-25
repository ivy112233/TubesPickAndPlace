"""Keep causal tracking and center estimation alive during blocking motion."""

import threading
import time
from dataclasses import replace

import numpy as np

from tube_sorting.common.workflow.errors import TaskError


class CenterStream:
    def __init__(self, cameras, tracker, estimator, roi_size, *, roi_min=16, timeout_s=.25, recorder=None):
        self.cameras, self.tracker, self.estimator = cameras, tracker, estimator
        self.roi_size, self.timeout_s, self.recorder = roi_size, timeout_s, recorder
        self.roi_min = min(roi_min, roi_size)
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest = None
        self.error = None
        self.thread = None

    def start(self, frame, center):
        self.tracker.initialize(frame, center)
        self.initial_roi_size = center.diagnostics.get("roi_size_px", self.roi_size)
        self.last_number = frame.number
        self.thread = threading.Thread(target=self._run, name="v4-center", daemon=True)
        self.thread.start()
        return self

    def _run(self):
        try:
            while not self.stop.is_set():
                frame = self.cameras.get("wrist", after=self.last_number)
                self.last_number = frame.number
                hint = self.tracker.advance(frame)
                scale = getattr(self.tracker, "scale", 1.)
                if not np.isfinite(scale) or scale <= 0:
                    raise TaskError("recognition", "tracking_scale_invalid", "Current tracking scale is invalid")
                size = int(np.clip(round(self.initial_roi_size*scale), self.roi_min, self.roi_size))
                center = self.estimator.estimate(frame, hint, size)
                tracking = getattr(self.tracker, "diagnostics", {"center_px":hint, "scale":scale})
                center = replace(center, diagnostics=dict(center.diagnostics, tracking=tracking, roi_size_px=size))
                if self.recorder is not None:
                    self.recorder.event("tracking", phase="GRASP", frame_number=frame.number,
                                        captured_at=frame.captured_at, center_px=center.center_px,
                                        tracking=tracking, roi_size_px=size)
                with self.condition:
                    self.latest = (frame, center)
                    self.condition.notify_all()
                # Synthetic sources produce frames without a sensor clock.
                if str(frame.serial).startswith("SYNTHETIC"):
                    self.stop.wait(.01)
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def get(self, *, after=None, captured_after=None, wait_s=2.):
        deadline = time.monotonic() + wait_s
        with self.condition:
            while True:
                if self.error is not None:
                    raise self.error
                if self.latest is not None:
                    frame, center = self.latest
                    if ((after is None or frame.number != after)
                            and (captured_after is None or frame.captured_at >= captured_after)
                            and time.monotonic()-frame.captured_at <= self.timeout_s):
                        return frame, center
                remaining = deadline-time.monotonic()
                if remaining <= 0 or self.stop.is_set():
                    raise TaskError("recognition", "tracking_timeout", "No current center estimate from the causal tracking stream")
                self.condition.wait(min(remaining, .05))

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                raise RuntimeError("Center worker did not stop")
