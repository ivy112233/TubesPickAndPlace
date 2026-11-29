"""Insertion teaching IO using the existing single D435 and CAN owners."""

import time

import numpy as np

from .grasp_only import GraspDevices
from ..recording.torque_experiment import gripper_state


class InsertionDevices(GraspDevices):
    """Keep fresh robot, gripper and RGB checks active during human waits."""

    def open(self, calibration):
        super().open(calibration)
        # Prime the shared stream before freshness checks can authorize motion.
        self.camera.capture()

    def monitor(self):
        self.vision_check = self.check
        guard = super().monitor()
        guard.stale_s = .25
        from .feedback_diagnostics import capture
        guard.on_failure = lambda error: dict(capture(self), error=f"{type(error).__name__}: {error}")
        return guard

    def check(self):
        super().check()
        if self.guard is not None:
            self.guard.raise_if_failed()
        if self.camera is not None and getattr(self.camera, "error", None) is not None:
            raise RuntimeError(f"Wrist camera failed: {self.camera.error}")
        if self.camera is not None:
            frame = getattr(self.camera, "latest", None)
            if frame is None or not -.02 <= time.monotonic()-float(frame.timestamp) <= .25:
                raise RuntimeError("Wrist camera has no fresh RGB frame")
        if self.arm is not None:
            gripper_state(self.arm.driver.gripper)

    def snapshot(self):
        self.check()
        actual = super().snapshot()
        now = time.time()
        if any(not np.isfinite(actual.source_stamps.get(key, np.nan))
               or not -.02 <= now-actual.source_stamps[key] <= .25
               for key in ("joint", "tcp", "gripper")):
            raise RuntimeError("Insertion teaching requires fresh joint/flange/gripper feedback")
        return actual

    def verify(self, goal, width):
        """Adapter for the shared vertical and XY correction executors."""
        return self.verify_pose(goal, width)
