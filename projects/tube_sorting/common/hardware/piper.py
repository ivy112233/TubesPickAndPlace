"""V4 hardware boundary using the retained V1.6 feedback implementation."""

from contextlib import contextmanager
import time
import threading

import numpy as np

from ..workflow.errors import TaskError, ExecutionCancelled
from ..workflow.types import RobotSnapshot, finite_vector
from .piper_driver import PiperHardware


def check_gripper_status(msg) -> None:
    """Require healthy width-mode feedback for force regulation."""
    foc = msg.foc_status
    if (not foc.driver_enable_status or msg.mode != "width" or foc.voltage_too_low
            or foc.motor_overheating or foc.driver_overcurrent or foc.driver_overheating
            or foc.sensor_status or foc.driver_error_status):
        raise RuntimeError("夹爪未使能、非开度模式或驱动状态异常")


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

    def adjust_lift_grip(self, width_m, force_n, row, previous_m, floor_n, reference_n, nominal_m):
        """Send one bounded width update. Never wait for jaw settling inside MoveL."""
        self.driver._check_cancelled()
        # Reject commands crossing between the two distinct 0.14 mm trim windows.
        lower = {.0051: .00496, .0053: .00516}.get(nominal_m)
        if (lower is None or not lower <= previous_m <= nominal_m
                or not lower <= width_m <= nominal_m or force_n != 1.5 or not row["fresh"]
                or not abs(width_m - previous_m) <= .000071
                or not .100 <= floor_n < reference_n <= .210):
            raise ValueError("抬升补偿指令超限或反馈无效")
        msg = self._checked_grip(row, floor_n)
        if not msg.value > .0055 or (width_m < previous_m and -msg.force >= reference_n):
            raise RuntimeError("抬升补偿前夹爪状态异常或接触不足")
        self.driver._check_cancelled()
        self.driver.gripper.move_gripper_m(value=width_m, force=force_n)

    def _checked_grip(self, row, floor_n):
        from .piper_driver import _feedback_stamp

        status = self.driver.robot.get_arm_status()
        grip = self.driver.gripper.get_gripper_status()
        now = time.time()
        for stamp in (row["tcp_source_s"], row["gripper_source_s"],
                      _feedback_stamp(status), _feedback_stamp(grip)):
            if stamp is None or not -.02 <= now - stamp <= .05:
                raise RuntimeError("调宽前反馈过期")
        if status.msg.arm_status != 0 or status.msg.err_code != 0:
            raise RuntimeError("调宽前机械臂状态异常")
        msg = grip.msg
        check_gripper_status(msg)
        if (not np.isfinite([msg.force, msg.value]).all() or not msg.force < -floor_n
                or _feedback_stamp(grip) < row["gripper_source_s"]):
            raise RuntimeError("补偿前夹爪状态异常或接触不足")
        return msg

    def adjust_pick_grip(self, width_m, previous_m, row, floor_n, maximum_m, *,
                         v63=False, r3i_close=False):
        """Revalidate the live feedback immediately before a central pick update."""
        from ..recording.central_pick import CONTACT_MIN_N, WIDTH_BAND_M
        from ..workflow.central_grip import MAX_STEP_M, MIN_WIDTH_M, TARGET_N
        from ..workflow import v63_jaw

        minimum = v63_jaw.MIN_M if v63 else MIN_WIDTH_M
        if r3i_close:
            if not v63 or row["phase"] != "force_close":
                raise ValueError("仅允许 R3I 静止闭爪阶段调节")
            # Also allow backing off from below the nominal initial width.
            minimum = v63_jaw.R3I_TRIM_MIN_M
        allowed = (v63_jaw.MAX_M,) if v63 else (.0055, .0058, .006)
        open_m = v63_jaw.OPEN_M if v63 else .010

        self.driver._check_cancelled()
        if (not row["fresh"] or row["phase"] not in ("force_close", "lift", "force_lift")
                or maximum_m not in allowed
                or not minimum <= width_m <= maximum_m or not minimum <= previous_m <= maximum_m
                or not 0 < abs(width_m - previous_m) <= MAX_STEP_M + 1e-12
                or not CONTACT_MIN_N <= floor_n < TARGET_N):
            raise ValueError("抓管力控指令超限或反馈无效")
        r3i_tighten = r3i_close and width_m < previous_m
        # A positive closing signal permits a bounded trim, never a lift.
        force_floor = 0. if r3i_tighten else floor_n
        width_floor = minimum if r3i_tighten else max(previous_m, width_m) + WIDTH_BAND_M
        msg = self._checked_grip(row, force_floor)
        for effort, width in ((-row["force_n"], row["width_m"]), (-msg.force, msg.value)):
            if (not force_floor < effort <= 3. or not width_floor < width < open_m
                    or (previous_m - width_m) * (TARGET_N - effort) <= 0):
                raise RuntimeError("调宽前接触余量或夹持力方向变化，停止调节")
        self.driver._check_cancelled()
        self.driver.gripper.move_gripper_m(value=width_m, force=TARGET_N)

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
