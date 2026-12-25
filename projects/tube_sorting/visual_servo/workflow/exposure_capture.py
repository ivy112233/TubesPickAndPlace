"""One manual-exposure acquisition; only execute mode imports arm machinery."""

from copy import deepcopy
import logging
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from tube_sorting.common.recording.continuous_rgb import ContinuousRGBRecorder
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.errors import ExecutionCancelled, TaskError
from tube_sorting.common.workflow.types import slot_indices


def experiment_config(config: Config, exposure: float) -> Config:
    """Use an isolated in-memory profile; never rewrite operator configuration."""
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError("Exposure must be finite and positive in native RGB units")
    values = deepcopy(config.values)
    values["camera"].update(auto_exposure=False, exposure=float(exposure), gain=64)
    if (values["camera"]["width"], values["camera"]["height"], values["camera"]["fps"]) != (640, 480, 30):
        raise ValueError("Exposure experiment requires original 640x480@30 RGB")
    return Config(values, config.root, {**config.sources, "exposure_experiment": True})


class ExperimentPreview:
    """The capture callback only shares the latest image; UI stays on the main thread."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.lock = threading.Lock()
        self.latest = None

    def receive(self, sample):
        with self.lock:
            self.latest = sample.color

    def show(self, exposure):
        if not self.enabled:
            return False
        with self.lock:
            image = None if self.latest is None else self.latest.copy()
        if image is not None:
            cv2.putText(image, f"Exposure={exposure:g} native | gain=64 | Q/Esc: stop",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            cv2.imshow("V4 exposure capture (original RGB is saved without overlay)", image)
        return cv2.waitKey(1) & 0xff in (27, ord("q"))

    def close(self):
        if self.enabled:
            cv2.destroyAllWindows()


class JournalLogHandler(logging.Handler):
    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder

    def emit(self, record):
        self.recorder.event("log", level=record.levelname, message=record.getMessage(),
                            logger=record.name, source_wall_time_s=record.created)


def camera_factory(recorder):
    """Exactly one pipeline, sampled at the native driver exit, before GUI/inference."""
    def create(**kwargs):
        from tube_sorting.common.hardware.realsense_driver import WristCamera
        return WristCamera(**kwargs, sample_callback=recorder.submit,
                           settings_callback=recorder.camera_settings,
                           strict_manual_settings=True)
    return create


def recording_devices_factory(recorder, preview, cancel):
    from tube_sorting.common.hardware.grasp_only import GraspDevices, GraspFeedbackGuard

    class RecordingGuard(GraspFeedbackGuard):
        def poll(self):
            recorder.check()
            ready = super().poll()
            # SDK getters read their existing feedback cache. Do not call the
            # multi-sample FK/stationary snapshot routine inside this watchdog.
            robot = self.hardware.robot
            joint, tcp = robot.get_joint_angles(), robot.get_tcp_pose()
            grip = self.hardware.gripper.get_gripper_status()
            recorder.event(
                "feedback", feedback={
                    "host_monotonic_s": time.monotonic(), "host_unix_s": time.time(),
                    "joint_rad": joint.msg, "tcp_pose": tcp.msg,
                    "gripper_m": None if grip is None else float(grip.msg.value),
                    "source_stamps": {"joint": joint.timestamp, "tcp": tcp.timestamp,
                                      "gripper": None if grip is None else grip.timestamp}},
                feedback_clock="cached actual SDK feedback; source stamps use SDK wall clock")
            control = self.devices.jaw_switch
            if control is not None and control.lock.acquire(blocking=False):
                try:
                    new_events = deepcopy(control.events[self.devices.recorded_recovery_events:])
                    self.devices.recorded_recovery_events = len(control.events)
                finally:
                    control.lock.release()
                for event in new_events:
                    recorder.event("tracking_recovery", recovery=event)
            return ready

    class RecordingDevices(GraspDevices):
        def __init__(self, config, settings):
            self.recorded_recovery_events = 0
            super().__init__(config, settings, on_frame=preview.receive,
                             on_status=self.record_status, cancel_event=cancel,
                             camera_factory=camera_factory(recorder))

        def check(self):
            recorder.check()
            return super().check()

        def tracking_pair(self, frame):
            try:
                return super().tracking_pair(frame)
            except TaskError as error:
                # Diagnose the original rejection; never substitute a commanded
                # pose or relax the pairing wait/gap limits.
                history = self.tracking_feedback
                with history.condition:
                    recent = deepcopy(list(history.samples)[-8:])
                    count = len(history.samples)
                now = time.monotonic()
                diagnostics = {
                    "algorithm_frame_number": frame.number,
                    "image_host_monotonic_s": frame.captured_at,
                    "failure_host_monotonic_s": now,
                    "image_age_s": now-frame.captured_at,
                    "history_samples": count,
                    "recent_actual_feedback": recent,
                }
                error.details["feedback_pairing"] = diagnostics
                recorder.event("feedback_pairing_failure", **diagnostics)
                raise

        def record_status(self, **values):
            measured = values.get("measured_frame")
            if "phase" in values and measured is None:
                recorder.event("phase", phase=values["phase"])
                if values["phase"] == "tracking_seed_capture":
                    recorder.start_frames()
                elif values["phase"] == "coarse_only_no_servo":
                    recorder.stop_frames()
            if measured is not None:
                diagnostics = values.get("measured_diagnostics", {})
                tracking = diagnostics.get("tracking", {})
                recorder.event(
                    "tracking_result", algorithm_frame_number=measured.number,
                    tracking_status=values.get("phase"),
                    image_host_monotonic_s=measured.captured_at,
                    center_px=diagnostics.get("center_px"), hint_px=diagnostics.get("hint_px"),
                    pitch_px=diagnostics.get("pitch_px"),
                    visible_points=tracking.get("visible_points"),
                    inlier_points=tracking.get("inlier_points"))

        def monitor(self):
            self.guard = RecordingGuard(self)
            return self.guard

        def hold(self):
            result = super().hold()
            recorder.event("hold", result=result)
            return result

        def close(self):
            try:
                errors = super().close()
            finally:
                recorder.stop_frames()
            for error in errors:
                recorder._fail(f"Device cleanup failed: {error}")
            return errors

    return RecordingDevices


def preview_only(config: Config, recorder: ContinuousRGBRecorder, preview: ExperimentPreview,
                 cancel: threading.Event, duration_s: float) -> dict:
    """Camera lease and native recorder only; no arm driver import or connection."""
    from tube_sorting.common.hardware.ownership import DeviceLease
    from tube_sorting.common.hardware.live_camera import LiveCamera

    lease = DeviceLease(config)
    driver = live = None
    try:
        keys = ("serial", "width", "height", "fps", "warmup_frames", "start_attempts",
                "frame_timeout_ms", "start_retry_delay_s", "auto_exposure", "exposure", "gain")
        driver = camera_factory(recorder)(**{k: config["camera"][k] for k in keys if k in config["camera"]},
                                          expected_model="D435", role="wrist", with_depth=False)
        driver.start()
        recorder.event("phase", phase="stationary_exposure_preview")
        live = LiveCamera(driver, preview.receive)
        started = time.monotonic()
        while not cancel.is_set() and time.monotonic()-started < duration_s:
            recorder.check()
            if live.error is not None:
                raise live.error
            if preview.show(config["camera"]["exposure"]):
                cancel.set()
                break
            cancel.wait(.01)
        return {"status": "interrupted" if cancel.is_set() else "completed", "hardware_operated": False,
                "camera_operated": True, "grasp_executed": False, "placement_executed": False}
    finally:
        try:
            if live is not None:
                live.stop()
            elif driver is not None:
                driver.stop()
        except Exception as error:
            recorder._fail(f"Camera shutdown failed: {error}")
            raise
        finally:
            lease.close()


def execute_alignment(config: Config, settings: dict, slot: str, output: Path,
                      recorder: ContinuousRGBRecorder, preview: ExperimentPreview,
                      cancel: threading.Event) -> dict:
    """Run the ArUco-planned approach; the caller's thread owns preview UI."""
    from .observation2_cycle import run

    result = {}

    def operation():
        try:
            if cancel.is_set():
                raise ExecutionCancelled("Cancelled before opening devices")
            result["report"] = run(
                config, settings, slot, output, from_observation_2=True, align_only=True,
                approach_only=True, projected_capture_only=True,
                devices_factory=recording_devices_factory(recorder, preview, cancel))
        except BaseException as error:
            result["error"] = error

    worker = threading.Thread(target=operation, name="exposure-projected-approach")
    worker.start()
    try:
        while worker.is_alive():
            if preview.show(config["camera"]["exposure"]):
                cancel.set()
            worker.join(timeout=.02)
    finally:
        if worker.is_alive():
            cancel.set()
            # Keep recording and the lease until the original workflow has held/closed.
            while worker.is_alive():
                worker.join(timeout=.05)
    if "error" in result:
        raise result["error"]
    return result["report"]


def capture_experiment(config: Config, output: Path, *, exposure: float,
                       slot: str | None = None, execute: bool = False,
                       tracking_speed_percent: int = 20,
                       duration_s: float = 5., show_preview: bool = True,
                       cancel_event: threading.Event | None = None,
                       settings_path: Path | None = None) -> dict:
    """Collect one run; unsupported settings end before arm startup."""
    if execute and slot is None:
        raise ValueError("Execute mode requires an occupied source slot")
    if slot is not None:
        slot_indices(slot)
    if (type(tracking_speed_percent) is not int or not 1 <= tracking_speed_percent <= 100
            or not np.isfinite(duration_s) or duration_s <= 0):
        raise ValueError("Invalid tracking speed or preview duration")
    effective = experiment_config(config, exposure)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cancel = cancel_event or threading.Event()
    preview = ExperimentPreview(show_preview)
    report = {"kind": "short_exposure_tracking_experiment", "status": "running", "slot": slot,
              "execute": execute, "requested_exposure_native": exposure,
              "capture_scope": "projection_seed_to_coarse_hold" if execute else "stationary_preview",
              "tracking_backend": "none",
              "gain": 64, "lighting": "existing supplemental lighting, unchanged by software",
              "output": str(output), "grasp_executed": False, "placement_executed": False}
    atomic_json(output / "experiment.json", report)
    atomic_json(output / "config_snapshot.json", effective.values)
    recorder = ContinuousRGBRecorder(output / "capture", effective["camera"], cancel_event=cancel,
                                     record_frames=not execute)
    handler = JournalLogHandler(recorder)
    log = logging.getLogger("wrist_tube_sorter")
    log.addHandler(handler)
    try:
        if execute:
            from .observation2_cycle import load_settings
            settings = load_settings(effective, settings_path or effective.path("config/observation2_cycle.yaml"))
            settings["grasp"].update(high_speed_percent=tracking_speed_percent,
                                      approach_speed_percent=tracking_speed_percent)
            report["effective_speeds"] = {
                "tracking_high": settings["grasp"]["high_speed_percent"],
                "tracking_approach_and_resume": settings["grasp"]["approach_speed_percent"],
                "return": settings["tracking_jaw_switch"]["return_speed_percent"],
                "xy_servo": settings["grasp"]["speed_percent"],
                "observation": settings["speed_percent"]}
            atomic_json(output / "effective_settings.json", settings)
            recorder.event("experiment", slot=slot, speeds=report["effective_speeds"])
            result = execute_alignment(effective, settings, slot, output / "alignment",
                                       recorder, preview, cancel)
        else:
            result = preview_only(effective, recorder, preview, cancel, duration_s)
        report.update(status=result["status"], alignment_result=result if execute else None)
        if execute:
            failure = result.get("failure", {})
            if failure.get("code") == "camera_setting_unsupported":
                report["status"] = "skipped_unsupported"
    except (Exception, KeyboardInterrupt) as error:
        cancel.set()
        report.update(status="skipped_unsupported" if getattr(error, "code", None) == "camera_setting_unsupported"
                      else "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        recorder.event("exception", error=report["error"])
    finally:
        log.removeHandler(handler)
        handler.close()
        try:
            preview.close()
        except Exception as error:
            report["preview_cleanup_error"] = str(error)
        recorder.event("experiment_end", status=report["status"])
        capture = recorder.close(report["status"])
        report["capture"] = capture
        if recorder.error is not None:
            report["status"] = "failed"
            report["recording_error"] = str(recorder.error)
        elif report["status"] == "completed" and not capture["recording_complete"]:
            report["status"] = "incomplete_recording"
        atomic_json(output / "experiment.json", report)
    return report
