"""Fresh paired stationary mouth measurements for existing bounded grasp XY servo."""

import time
import numpy as np

from .grasp_servo import GraspServoMotion
from tube_sorting.common.workflow.errors import TaskError
from tube_sorting.common.workflow.types import Frame
from tube_sorting.common.vision.grasp.inner_rim import InnerRimCenter


class StationaryServoMotion(GraspServoMotion):
    """Reuse bounded EAIK/PD sends, but directly pair measured stationary RGB/feedback."""

    def __init__(self, config, settings, devices, transport, center, pitch, evidence, output):
        self.config, self.settings, self.devices, self.transport = config, settings, devices, transport
        self.anchor = devices.snapshot().tcp_pose.copy()
        self.xy_ik = None
        self.prior_feedback_enabled = devices.tracking_feedback_enabled
        self.detector = InnerRimCenter(settings["detector"])
        self.hint, self.pitch = np.asarray(center), float(pitch)
        self.evidence, self.output, self.count = evidence, output, 0

    def measure(self, *, after, captured_after, timeout_s):
        from scipy.spatial.transform import Rotation
        from tube_sorting.common.hardware.handeye_capture import acquire_settled_pair
        from tube_sorting.common.vision.observation.capture import color_intrinsics
        from tube_sorting.common.vision.observation.target_projection import save_current_pair

        started = time.monotonic()
        sample, feedback, transform, quality = acquire_settled_pair(
            self.devices.arm.driver.robot, self.devices.camera, timeout_s=timeout_s,
            check=self.devices.check, window_s=self.settings["grasp"]["capture_window_s"])
        frame = Frame("wrist", str(self.config["camera"]["serial"]), sample.source_frame_number,
                      sample.timestamp, sample.color, sample.source_timestamp_ms)
        if frame.captured_at <= captured_after or (after is not None and frame.number <= after):
            raise TaskError("servo", "stale_stationary_frame", "Servo requires a new actual-paired image")
        self.count += 1
        directory = self.output / "servo_pairs" / f"{self.count:04d}"
        camera = color_intrinsics(self.devices.camera, sample, self.config["camera"])
        save_current_pair(self.config, directory, sample, feedback, transform, quality, camera)
        measured = self.detector.estimate(frame, self.hint, self.pitch)
        previous_axes = getattr(self, "previous_axes", None)
        axes = np.asarray(measured.diagnostics["ellipse_axes_px"])
        if previous_axes is not None:
            self.pitch *= float(np.sqrt(np.prod(axes)/np.prod(previous_axes)))
        self.previous_axes = axes
        self.hint = measured.center_px.copy()
        self.devices.check()
        if time.monotonic()-started >= timeout_s:
            raise TaskError("servo", "grasp_capture_timeout", "Stationary capture/detection budget expired")
        pose = np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_euler("xyz")]
        measured.diagnostics["tracking"] = {"backend": "disabled_after_rim_handoff",
                                            "previous_backend": "periodic_lk"}
        self.evidence.record(frame, measured)
        return {"frame": frame, "center": measured, "pose": pose,
                "paired_feedback": {"method": "stationary_actual_window", "feedback": feedback, "quality": quality}}
