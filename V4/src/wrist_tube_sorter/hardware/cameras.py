"""A single background owner per serial, with shared latest frames."""

import threading
import time

from ..workflow.errors import TaskError
from ..workflow.types import Frame


class CameraHub:
    def __init__(self, config, on_frame=None):
        self.config = config
        self.on_frame = on_frame
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.latest = {}
        self.errors = {}
        self.drivers = {}
        self.threads = []

    def start(self):
        # Lazy import: simulation and offline tools never load the SDK.
        from .realsense_driver import WristCamera
        serials = [str(self.config[key]["serial"]) for key in ["camera", "side_camera"]]
        if len(set(serials)) != len(serials):
            raise ValueError("Each camera role requires a distinct serial number")
        try:
            for role, key, model in [("wrist", "camera", "D435"), ("side", "side_camera", "D415")]:
                c = self.config[key]
                args = {name: c[name] for name in ["serial", "width", "height", "fps", "warmup_frames", "start_attempts", "frame_timeout_ms", "start_retry_delay_s"]}
                for name in ["auto_exposure", "exposure", "gain"]:
                    if name in c:
                        args[name] = c[name]
                driver = WristCamera(**args, expected_model=model, role=role, with_depth=False)
                self.drivers[role] = driver
                driver.start()
                thread = threading.Thread(target=self._capture, args=(role, driver), name=f"v4-{role}", daemon=True)
                self.threads.append(thread)
                thread.start()
        except Exception:
            self.close()
            raise

    def _capture(self, role, driver):
        try:
            while not self.stop_event.is_set():
                sample = driver.capture()
                frame = Frame(role, driver.serial, sample.source_frame_number,
                              sample.timestamp, sample.color, sample.source_timestamp_ms,
                              None)
                with self.condition:
                    self.latest[role] = frame
                    self.condition.notify_all()
                if self.on_frame:
                    self.on_frame(frame)
        except Exception as error:
            if not self.stop_event.is_set():
                with self.condition:
                    self.errors[role] = error
                    self.condition.notify_all()

    def get(self, role="wrist", *, after=None, timeout_s=2., captured_after=None):
        deadline = time.monotonic() + timeout_s
        with self.condition:
            while True:
                if role in self.errors:
                    raise TaskError("hardware", "camera_failed", f"{role}: {self.errors[role]}") from self.errors[role]
                frame = self.latest.get(role)
                if (frame is not None and (after is None or frame.number != after)
                        and (captured_after is None or frame.captured_at >= captured_after)
                        and time.monotonic()-frame.captured_at <= .25):
                    return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.stop_event.is_set():
                    raise TaskError("hardware", "camera_timeout", f"No current {role} frame")
                self.condition.wait(min(remaining, .05))

    def close(self):
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        errors = []
        # Stop both pipelines even if one SDK raises during cleanup. Stopping
        # first also wakes a capture blocked in wait_for_frames.
        for role, driver in self.drivers.items():
            try:
                driver.stop()
            except Exception as error:
                errors.append({"role":role, "error":str(error)})
        for thread in self.threads:
            thread.join(timeout=3)
            if thread.is_alive():
                errors.append({"thread":thread.name, "error":"capture thread did not stop"})
        self.drivers.clear()
        if errors:
            raise TaskError("hardware", "camera_cleanup_failed", "Camera cleanup did not finish normally", errors=errors)
