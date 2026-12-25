"""Bounded actual feedback history for pairing tracking images to actual poses."""

from collections import deque
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..workflow.errors import TaskError
from ..workflow.types import finite_vector


class TrackingFeedback:
    """Read by vision; populated by the existing independent feedback watchdog."""

    def __init__(self):
        self.condition = threading.Condition()
        self.samples = deque(maxlen=1200)

    def record(self, driver):
        driver._check_cancelled()
        robot = driver.robot
        joint, tcp = robot.get_joint_angles(), robot.get_tcp_pose()
        grip = driver.gripper.get_gripper_status()
        mono, wall = time.monotonic(), time.time()
        values = [float(message.timestamp) for message in (joint, tcp, grip)]
        if any(not -.02 <= wall-stamp <= .25 for stamp in values):
            raise TaskError("hardware", "tracking_feedback_stale", "Stale tracking feedback")
        if abs(values[0]-values[1]) > .03:
            raise TaskError("hardware", "tracking_feedback_skew", "Joint/flange feedback are not paired")
        sample = {"host_monotonic_s": mono, "host_unix_s": wall,
                  "joint_at": mono+values[0]-wall, "tcp_at": mono+values[1]-wall,
                  "source_stamps": dict(zip(("joint", "tcp", "gripper"), values)),
                  "joint_rad": finite_vector(joint.msg, 6, "tracking joints"),
                  "tcp_pose": finite_vector(tcp.msg, 6, "tracking flange"),
                  "gripper_m": float(grip.msg.value)}
        if not np.isfinite(sample["gripper_m"]):
            raise ValueError("Invalid tracking gripper feedback")
        with self.condition:
            if self.samples:
                last = self.samples[-1]
                if sample["joint_at"] <= last["joint_at"] or sample["tcp_at"] <= last["tcp_at"]:
                    # The source guard rejects stopped/regressed SDK clocks.
                    return
            self.samples.append(sample)
            self.condition.notify_all()

    def pair(self, captured_at, *, timeout_s=.12):
        """Interpolate bracketing actual source feedback, never commanded poses."""
        deadline = time.monotonic()+timeout_s
        with self.condition:
            while (not self.samples or min(self.samples[-1]["joint_at"],
                                           self.samples[-1]["tcp_at"]) < captured_at):
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TaskError("recognition", "tracking_pose_unpaired",
                                    "No bracketing actual feedback for the tracking frame")
                self.condition.wait(min(.02, remaining))
            records = list(self.samples)
        result = {"image_captured_at": captured_at, "method": "bracketed_actual_source_feedback"}
        brackets = {}
        for field, clock in [("joint_rad", "joint_at"), ("tcp_pose", "tcp_at")]:
            before = [s for s in records if s[clock] <= captured_at]
            after = [s for s in records if s[clock] >= captured_at]
            if not before or not after:
                raise TaskError("recognition", "tracking_pose_unpaired", "Frame is outside feedback history")
            first, last = before[-1], after[0]
            span = last[clock]-first[clock]
            if span > .12:
                raise TaskError("recognition", "tracking_pose_unpaired", "Feedback pairing gap exceeds 120ms")
            alpha = 0. if span <= 1e-9 else (captured_at-first[clock])/span
            a, b = np.asarray(first[field]), np.asarray(last[field])
            value = a+(b-a)*alpha
            if field == "tcp_pose" and span > 1e-9:
                value[3:] = Slerp([0, 1], Rotation.from_euler("xyz", [a[3:], b[3:]]))([alpha]).as_euler("xyz")[0]
            result[field] = value
            brackets[field] = {"before": first, "after": last, "alpha": alpha}
        result.update(gripper_m=brackets["joint_rad"]["after"]["gripper_m"], brackets=brackets)
        return result
