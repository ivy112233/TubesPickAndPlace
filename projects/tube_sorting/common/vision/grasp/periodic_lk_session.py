"""Owned approach-only LK recording/display adapter for the full cycle."""

from collections import Counter
from pathlib import Path
import hashlib
import time
import threading

import numpy as np

from .periodic_lk_stream import MAX_OUTPUT_AGE_S, STARTUP_MAX_AGE_S, STARTUP_REQUIRED_FRAMES, LiveLKStream
from tube_sorting.common.recording.continuous_rgb import ContinuousRGBRecorder
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.errors import TaskError
from tube_sorting.common.workflow.types import TubeCenter


class PeriodicLKSession:
    """Use the existing LiveCamera subscription; no second SDK/camera/CAN owner."""

    def __init__(self, devices, settings, output, evidence):
        self.devices, self.settings, self.output, self.evidence = devices, settings, Path(output), evidence
        self.counts = Counter()
        self.closed = False
        self.capture_lock = threading.Lock()
        self.accepting = True
        self.recorder = ContinuousRGBRecorder(self.output / "lk_capture", devices.config["camera"],
                                             cancel_event=devices.cancel_event, queue_size=512)
        subscribed = False
        try:
            self.record_phase("lk_seed_capture")
            protocol = {"window": 21, "max_level": settings.get("lk_max_level", 3),
                        "transform": "similarity", "prediction": True,
                        "detection_interval_frames": 5, "busy_policy": "skip_no_queue",
                        "minimum_points": 4, "maximum_fb_error_px": 1.5, "maximum_output_age_s": MAX_OUTPUT_AGE_S,
                        "startup_max_age_s": STARTUP_MAX_AGE_S, "startup_required_frames": STARTUP_REQUIRED_FRAMES,
                        "opencv_threads": 1, "detector": settings["detector"],
                        "camera": devices.config["camera"], "code_sha256": {}}
            for path in (Path(__file__), Path(__file__).with_name("periodic_lk.py"),
                         Path(__file__).with_name("periodic_lk_stream.py")):
                protocol["code_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            atomic_json(self.output / "lk_protocol.json", protocol)
            self.recorder.event("algorithm", **protocol)
            self.devices.camera.subscribe(self.submit)
            subscribed = True
            self.stream = LiveLKStream(devices, settings["detector"], self.recorder,
                                       max_level=protocol["max_level"],
                                       on_result=self._publish, on_event=self._event)
        except Exception:
            with self.capture_lock:
                self.accepting = False
            if subscribed:
                self.devices.camera.unsubscribe(self.submit)
            self.recorder.close("initialization_failed")
            raise

    def record_phase(self, phase):
        self.recorder.event("phase", phase=phase)

    def submit(self, sample):
        with self.capture_lock:
            if self.accepting:
                self.recorder.submit(sample)

    def _event(self, kind, **values):
        self.counts[kind] += 1
        notify = self.devices.on_status
        if notify is not None:
            notify(lk_status={"event": kind, "counts": dict(self.counts),
                              "detection_ms": values.get("detection_ms"),
                              "correction_px": values.get("current_correction_px"),
                              "error": values.get("error", values.get("reason"))})

    def _publish(self, frame, result):
        diagnostics = {**result.get("flow_ellipse", {}), "center_px": result["center_px"],
                       "hint_px": result["center_px"], "center_semantics": "lk_prediction",
                       "pitch_px": result["scale_px"],
                       "tracking": {"backend": "periodic_lk", "visible_points": result.get("next_points"),
                                    "prediction_used": result.get("prediction_used"), "counts": dict(self.counts)},
                       "points_px": result.get("current_points_px", result.get("to_points_px", [])),
                       "output_age_ms": 1000*(time.monotonic()-frame.captured_at)}
        center = TubeCenter(np.asarray(result["center_px"]), max(1.01, result["scale_px"]*.2),
                            frame.number, frame.captured_at, "lk_prediction", diagnostics=diagnostics)
        self.evidence.record(frame, center)

    def start(self, frame, measurement, pitch):
        self.stream.start(frame, measurement, pitch)

    def wait_ready(self, timeout_s):
        frame, result = self.stream.wait_ready(timeout_s)
        self.recorder.event("lk_startup_ready", source_frame_number=frame.number,
                            output_age_ms=1000 * (time.monotonic() - frame.captured_at))
        return frame, result

    def check(self):
        self.stream.check()

    def current(self):
        return self.stream.current()

    def close(self):
        if self.closed:
            return
        self.closed = True
        error = None
        try:
            self.stream.close()
        except Exception as caught:
            error = caught
        finally:
            with self.capture_lock:
                self.accepting = False
                self.recorder.stop_frames()
            self.devices.camera.unsubscribe(self.submit)
            capture = self.recorder.close("tracking_stopped")
            atomic_json(self.output / "lk_summary.json", {"counts": dict(self.counts), "capture": capture,
                         "error": str(error) if error else None})
        if not capture["recording_complete"]:
            raise TaskError("hardware", "lk_recording_incomplete", "LK original recording incomplete",
                            capture=capture) from error
        if error is not None:
            raise error
