"""One background camera owner serves live preview and keyboard capture requests."""

import queue
import threading

import cv2

from .handeye_capture import (
    CaptureCancelled, acquire_pair, handeye_devices, read_feedback, write_sample,
)
from tube_sorting.common.calibration.camera.capture_session import CaptureSession
from tube_sorting.common.calibration.camera.targets import detect_target, draw_target_axes, sample_observation
from tube_sorting.common.vision.observation.capture import color_intrinsics


class LiveHandeyeCapture:
    """Keep hardware off the GUI thread; only this worker reads camera frames."""

    def __init__(self, config, directory, *, target_config=None, device_factory=None):
        self.config, self.directory, self.target_config = config, directory, target_config
        self.device_factory = device_factory or handeye_devices
        self.events = queue.Queue()
        self.requests = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.busy = False
        self.ready = False
        self.thread = None

    def start(self):
        if self.thread is not None:
            raise RuntimeError("Live hand-eye capture is already started")
        self.thread = threading.Thread(target=self._run, name="v4-handeye-capture")
        self.thread.start()

    def request(self, replace_name=None):
        with self.lock:
            if not self.ready or self.busy or self.stop_event.is_set():
                return False
            self.busy = True
            self.requests.put_nowait(replace_name)
            return True

    def preview(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.stop_event.set()

    def _preview_frame(self, robot, camera, target, frame):
        intrinsics = color_intrinsics(camera, frame, self.config["camera"])
        try:
            observation = detect_target(frame.color, intrinsics, target)
            target_message = ""
        except (ValueError, cv2.error) as error:
            observation, target_message = None, str(error)
        feedback_ok = False
        try:
            feedback = read_feedback(robot)
            if feedback is not None:
                ages = [feedback["host_unix_s"] - feedback[key] for key in (
                    "joint_source_timestamp_s", "flange_source_timestamp_s",
                )]
                skew = abs(feedback["joint_source_timestamp_s"] - feedback["flange_source_timestamp_s"])
                feedback_ok = all(-.02 <= age <= .25 for age in ages) and skew <= .05
            feedback_message = "" if feedback_ok else "Waiting for fresh robot feedback"
        except (ValueError, TypeError, RuntimeError) as error:
            feedback_message = str(error)
        preview = {"image": draw_target_axes(frame.color, intrinsics, observation),
                   "observation": observation, "target_message": target_message,
                   "feedback_ok": feedback_ok, "feedback_message": feedback_message,
                   "timestamp": frame.timestamp, "frame_number": frame.source_frame_number}
        with self.lock:
            self.latest = preview

    def _capture(self, session, robot, camera, target, replace_name):
        self.events.put(("capturing", replace_name))
        try:
            image, feedback, transform, quality = acquire_pair(
                robot, camera, cancel_event=self.stop_event,
                on_frame=lambda frame: self._preview_frame(robot, camera, target, frame),
            )
            intrinsics = color_intrinsics(camera, image, self.config["camera"])
            observation = detect_target(image.color, intrinsics, target)
            if self.stop_event.is_set():
                raise CaptureCancelled("Capture cancelled")
            result = session.save(
                lambda path: write_sample(self.config, path, image, feedback, transform,
                                          quality, intrinsics, observation),
                replace_name=replace_name,
            )
            self.events.put(("saved", result))
        except CaptureCancelled:
            self.events.put(("cancelled", None))
        except Exception as error:
            self.events.put(("rejected", f"{type(error).__name__}: {error}"))
        finally:
            with self.lock:
                self.busy = False

    def _run(self):
        try:
            with CaptureSession(self.directory) as session:
                if self.stop_event.is_set():
                    return
                with self.device_factory(self.config, target_config=self.target_config) as devices:
                    robot, camera, target = devices
                    if any(sample_observation(record)["target"] != target for record in session.records.values()):
                        raise ValueError("Target identity/size changed; start a new circle-board session")
                    with self.lock:
                        self.ready = True
                    self.events.put(("ready", session.summary()))
                    while not self.stop_event.is_set():
                        try:
                            replace_name = self.requests.get_nowait()
                        except queue.Empty:
                            frame = camera.capture()
                            self._preview_frame(robot, camera, target, frame)
                        else:
                            self._capture(session, robot, camera, target, replace_name)
        except Exception as error:
            self.events.put(("fatal", f"{type(error).__name__}: {error}"))
        finally:
            with self.lock:
                self.ready, self.busy = False, False
            self.events.put(("closed", None))
