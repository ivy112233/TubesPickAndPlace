"""Stationary rim measurements and bounded nonblocking grasp XY commands."""

import time

import numpy as np

from ..transport.kinematics import rotation_error_rad
from ..transport.eaik_servo import EaikServoIK
from .errors import TaskError
from .types import finite_vector

from wrist_tube_sorter.terminal_logging import get_logger

logger = get_logger(__name__)


class GraspServoMotion:
    """Keep the existing camera/TAPIR owner and pair fresh rims to actual feedback."""

    def __init__(self, config, settings, devices, stream, transport, anchor):
        self.config, self.settings, self.devices = config, settings, devices
        self.stream, self.transport = stream, transport
        self.anchor = np.array(anchor, copy=True)
        self.xy_ik = None
        self.prior_feedback_enabled = devices.tracking_feedback_enabled
        devices.tracking_feedback_enabled = True

    def measure(self, *, after, captured_after, timeout_s):
        deadline = time.monotonic() + timeout_s
        driver = self.devices.arm.driver
        # Do not wait for the commanded XY target: partial following is valid.
        driver.wait_for_tcp_still(
            timeout_s=timeout_s,
            stable_duration_s=self.settings["grasp"].get("capture_window_s", .8))
        frame, center = self.stream.get(
            after=after, captured_after=max(captured_after, time.monotonic()),
            wait_s=max(.001, deadline - time.monotonic()))
        paired = self.devices.tracking_pair(frame)
        pose = finite_vector(paired["tcp_pose"], 6, "paired grasp flange")
        # The completed stationary window gates acquisition. Pair the new
        # image to its actual pose without another cross-time pose comparison.
        if time.monotonic() > deadline:
            raise TaskError("servo", "grasp_capture_timeout", "Stationary rim capture budget expired")
        return {"frame": frame, "center": center, "pose": pose, "paired_feedback": paired}

    def send(self, goal, *, maximum_step_m, width):
        goal = finite_vector(goal, 6, "grasp XY target")
        g = self.settings["grasp"]
        before = self.devices.snapshot()
        if (not np.allclose(goal[2:], self.anchor[2:], atol=1e-9, rtol=0)
                or np.linalg.norm(goal[:2] - self.anchor[:2]) > g["maximum_travel_m"]
                or np.linalg.norm(goal[:2] - before.tcp_pose[:2]) > maximum_step_m + .00015):
            raise TaskError("servo", "grasp_command_bounds", "Grasp XY target violates the fixed pose/step envelope")
        expected = before.tcp_pose.copy()
        expected[2:] = self.anchor[2:]
        self.devices.verify_pose(expected, width)
        if self.xy_ik is None:
            self.xy_ik = EaikServoIK(self.config, self.devices.arm.fk)
        prepared = self.xy_ik.prepare(before, goal)
        self.devices.check()
        after = self.devices.verify_pose(expected, width)
        if (np.linalg.norm(after.tcp_pose[:3] - before.tcp_pose[:3]) > .00015
                or rotation_error_rad(after.tcp_pose[3:], before.tcp_pose[3:]) > .002):
            raise TaskError("servo", "grasp_moved_after_plan", "Arm moved during grasp XY path checking")
        self.devices.arm.driver.robot.set_speed_percent(g["speed_percent"])
        self.devices.arm.driver.command_joint_target_nowait(prepared["joint_target_rad"])
        logger.debug(f"[grasp-xy] EAIK+MoveJ; ik={prepared['ik_elapsed_s']*1000:.2f}ms")
        return prepared

    def close(self):
        self.devices.tracking_feedback_enabled = self.prior_feedback_enabled
