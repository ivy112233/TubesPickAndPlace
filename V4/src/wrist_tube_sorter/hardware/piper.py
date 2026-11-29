"""V4 hardware boundary using the retained V1.6 feedback implementation."""

from contextlib import contextmanager
import time
import threading

import numpy as np

from ..workflow.errors import TaskError, ExecutionCancelled
from ..workflow.types import RobotSnapshot, finite_vector
from .piper_driver import PiperHardware


class PiperAdapter:
    backend = "physical"

    def __init__(self, config, cancel=None):
        self.config = config
        cancel = cancel or threading.Event()
        self.driver = PiperHardware(config["arm"]["channel"], with_gripper=True, cancel_event=cancel)
        self.driver.motion_config = config
        self.cancel = cancel

    def connect(self):
        self.driver.connect()
        try:
            self.driver.prepare_gripper(
                speed_percent=self.config["arm"]["speed_percent"],
                payload_level=self.config["arm"]["payload"], reset_controller=False,
            )
        except Exception:
            self.driver.disconnect()
            raise

    def close(self):
        self.driver.disconnect()

    def fk(self, joints):
        return np.array(self.driver.robot.fk(finite_vector(joints, 6, "joints").tolist()))

    def snapshot(self):
        measured = self.driver.snapshot()
        grip = self.driver.gripper.get_gripper_status()
        if grip is None:
            raise TaskError("hardware", "gripper_feedback_missing", "Gripper feedback unavailable")
        return RobotSnapshot(
            measured.joint_rad, measured.tcp_pose, float(grip.msg.value), time.monotonic(),
            {"joint": measured.joint_source_timestamp, "tcp": measured.tcp_source_timestamp, "gripper": grip.timestamp},
            None if getattr(grip.msg, "force", None) is None else float(grip.msg.force),
        )

    def move_joint(self, joints, speed_percent, *, progress_callback=None, stop_requested=None):
        q = finite_vector(joints, 6, "joints")
        limits = np.array(self.config["arm"]["joint_limits_rad"])
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise TaskError("motion", "joint_limit", "Joint target outside configured limits")
        self.driver.robot.set_speed_percent(int(speed_percent))
        a = self.config["arm"]
        progress = {} if progress_callback is None else dict(progress_callback=progress_callback,
                                                            progress_interval_s=.03, abort_on_progress_error=True)
        if stop_requested is not None:
            progress["stop_requested"] = stop_requested
        self.driver.move_to_joint_target(q, a["joint_tolerance_rad"], a["joint_timeout_s"], **progress)
        return self.snapshot()

    def move_tcp(self, target, speed_percent, *, linear=False, tolerance_m=None, timeout_s=None,
                 progress_callback=None, keep_vertical=False):
        target = finite_vector(target, 6, "TCP")
        self.driver.robot.set_speed_percent(int(speed_percent))
        a = self.config["arm"]
        progress = {} if progress_callback is None else dict(progress_callback=progress_callback,
                                                            progress_interval_s=.03, abort_on_progress_error=True)
        if keep_vertical:
            progress["keep_vertical"] = True
        self.driver.move_to_tcp_target(
            target, a["motion_position_tolerance_m"] if tolerance_m is None else tolerance_m,
            a["motion_timeout_s"] if timeout_s is None else timeout_s, stable_delta_m=a["motion_stable_delta_m"],
            orientation_tolerance_rad=a["motion_orientation_tolerance_rad"],
            completion_fraction=a["motion_completion_fraction"], linear=linear, **progress,
        )
        return self.snapshot()

    def move_gripper(self, width_m, force_n, *, tolerance_m=.004, grasp=False, timeout_s=10.):
        if not np.isfinite(width_m) or not 0 <= width_m <= .07:
            raise ValueError("Gripper command outside [0, .07] m")
        if grasp:
            # Do not reintroduce the removed contact/holding classification.
            # Closing may terminate at the tube, above the commanded opening.
            self.driver._check_cancelled()
            self.driver.gripper.move_gripper_m(value=float(width_m), force=float(force_n))
            self.driver.wait_for_gripper_still(width_m, tolerance_m=.07, timeout_s=timeout_s)
        else:
            self.driver.move_gripper(width_m, force_n, tolerance_m, timeout_s=timeout_s)
        return self.snapshot()

    def hold(self):
        """Request current-joint hold only with available enabled feedback."""
        robot = self.driver.robot
        fault = getattr(self.driver, "_placement_fault", None)
        if fault is not None and not isinstance(fault, ExecutionCancelled):
            return
        status = robot.get_arm_status()
        if status is None or int(status.msg.arm_status) != 0 or int(status.msg.err_code) != 0:
            return
        enabled = robot.get_joints_enable_status_list()
        if not enabled or not all(enabled):
            return
        first = robot.get_joint_angles()
        if first is None or not hasattr(first, "timestamp"):
            return
        deadline = time.monotonic() + .1
        while time.monotonic() < deadline:
            joints = robot.get_joint_angles()
            if joints is not None and joints.timestamp > first.timestamp:
                robot.move_j(finite_vector(joints.msg, 6, "hold joints").tolist())
                return
            time.sleep(.01)
        # No advancing source timestamp: do not turn stale joints into a target.

    @contextmanager
    def monitor(self):
        """Retain existing hardware watchdog independently of vision checks."""
        with self.driver.placement_servo_guard():
            yield
