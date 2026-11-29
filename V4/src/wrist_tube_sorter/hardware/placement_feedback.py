"""Independent fault watchdog while image-driven placement is running."""

from contextlib import nullcontext
from functools import wraps
import threading
import time

from .piper_driver import _feedback_stamp, _message_values
from ..workflow.errors import ExecutionCancelled


class PlacementBudgetExceeded(RuntimeError):
    """End the placement attempt without disabling a separate recovery path."""


def guard_placement_feedback(function):
    """Keep live hardware monitored during capture and final stationary wait."""
    @wraps(function)
    def guarded(hardware, *args, **kwargs):
        factory = getattr(hardware, "placement_servo_guard", None)
        context = factory() if callable(factory) else nullcontext()
        with context:
            return function(hardware, *args, **kwargs)
    return guarded


class PlacementFeedbackGuard:
    """Stop on faults, interrupted feedback or elapsed placement budget.

    Arrival precision, displacement ratios and Z/RPY following errors are
    deliberately absent. The watchdog stays active during blocking camera I/O.
    """

    def __init__(self, hardware, timeout_s=120.0, stale_s=.75):
        self.hardware = hardware
        self.timeout_s = float(timeout_s)
        self.stale_s = float(stale_s)
        self.started = time.monotonic()
        self.stamps = {}
        self.fresh_at = {}
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None

    def raise_if_failed(self):
        if self.error is not None:
            raise self.error

    def poll(self):
        """Check source timestamp advancement and current driver fault flags."""
        self.hardware._check_cancelled()
        now = time.monotonic()
        if now - self.started >= self.timeout_s:
            raise PlacementBudgetExceeded("placement servo time budget exceeded")
        robot = self.hardware.robot
        tcp = robot.get_tcp_pose()
        joints = robot.get_joint_angles()
        _message_values(tcp, "TCP")
        _message_values(joints, "joint")
        status = robot.get_arm_status()
        if status is None or not hasattr(status, "msg"):
            raise RuntimeError("placement arm status feedback is unavailable")
        if int(status.msg.arm_status) != 0 or int(status.msg.err_code) != 0:
            raise RuntimeError(f"placement arm fault/emergency stop: {status.msg}")
        messages = {"tcp": tcp, "joints": joints, "status": status}
        for index in range(1, 7):
            driver = robot.get_driver_states(index)
            if driver is None or not hasattr(driver, "msg"):
                raise RuntimeError(
                    f"placement joint {index} driver feedback unavailable"
                )
            flags = driver.msg.foc_status
            if flags.driver_error_status or not flags.driver_enable_status:
                raise RuntimeError(f"placement joint {index} driver fault/disabled")
            messages[f"driver-{index}"] = driver
        for name, message in messages.items():
            stamp = _feedback_stamp(message)
            if stamp is None:
                raise RuntimeError(f"placement {name} source timestamp unavailable")
            previous = self.stamps.get(name)
            if previous is None:
                self.stamps[name] = stamp
                self.fresh_at[name] = None
            elif stamp > previous:
                self.stamps[name] = stamp
                self.fresh_at[name] = now
            elif stamp < previous:
                raise RuntimeError(f"placement {name} source timestamp regressed")
            fresh = self.fresh_at[name]
            if now - (self.started if fresh is None else fresh) >= self.stale_s:
                raise RuntimeError(f"placement stopped on stale {name} feedback")
        return all(value is not None for value in self.fresh_at.values())

    def fail(self, error):
        if self.error is None and callable(getattr(self, "on_failure", None)):
            try:
                self.failure_diagnostics = self.on_failure(error)
            except Exception as diagnostic_error:
                self.failure_diagnostics = {"diagnostic_error": str(diagnostic_error)}
        self.error = error
        # Only hardware/cancellation failures prohibit further motion.
        # A placement budget ends this guard; recovery has its own fresh guard.
        if not isinstance(error, PlacementBudgetExceeded):
            self.hardware._placement_fault = error
        self.stop_event.set()

    def monitor(self):
        while not self.stop_event.wait(.05):
            with self.lock:
                if self.stop_event.is_set():
                    return
                try:
                    self.poll()
                except Exception as error:
                    self.fail(error)
                    return

    def __enter__(self):
        self.hardware._check_cancelled()
        self.hardware._placement_guard = self
        try:
            while not self.poll():
                time.sleep(.01)
            self.thread = threading.Thread(
                target=self.monitor, name="placement-feedback", daemon=True,
            )
            self.thread.start()
        except Exception as error:
            self.fail(error)
            self.hardware._placement_guard = None
            raise
        return self

    def __exit__(self, error_type, error, traceback):
        with self.lock:
            # A detector, settling or correction exception ends the workflow,
            # but is not evidence of a hardware fault. Recheck feedback before
            # handing the failure to recovery; never clear a watchdog fault.
            if self.error is None and isinstance(error, ExecutionCancelled):
                self.fail(error)
            if self.error is None:
                try:
                    self.poll()
                except Exception as feedback_error:
                    self.fail(feedback_error)
            self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
            if self.thread.is_alive():
                self.fail(RuntimeError("placement feedback monitor did not stop"))
        self.hardware._placement_guard = None
        self.raise_if_failed()
