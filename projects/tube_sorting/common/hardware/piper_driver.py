"""Small direct-pyAgxArm adapter used by the wrist-only pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time

import numpy as np

from tube_sorting.common.hardware.can_binding import connect_bound, tube_transport

from tube_sorting.common.kinematics.kinematics import rotation_error_rad

from tube_sorting.common.kinematics.kinematics import numerical_jacobian_condition
from ..workflow.errors import GripPause

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class PoseSnapshot:
    """One current six-joint and TCP pose snapshot."""

    joint_rad: np.ndarray
    tcp_pose: np.ndarray
    joint_source_timestamp: float | None = None
    tcp_source_timestamp: float | None = None


@dataclass(frozen=True)
class GripperContactFeedback:
    """Stable gripper contact feedback measured from the CAN status stream."""

    width_m: float
    force_n: float
    width_residual_m: float
    effort_delta_n: float


@dataclass(frozen=True)
class GripperEffortBaseline:
    """Robust no-contact effort measured before final descent.

    ``spread_n`` is the MAD-based noise estimate used by the adaptive contact
    gate; the raw sample range remains an internal stability check.
    """

    force_n: float
    spread_n: float
    width_m: float
    samples: int


def _robust_effort_spread(values) -> float:
    """Estimate effort noise without letting one telemetry spike dominate.

    The raw sample range is still used by the caller to reject an unstable
    baseline.  Once that gate passes, the adaptive contact threshold should
    be based on a robust scale estimate; the gripper effort stream can contain
    an isolated CAN/driver quantization spike while the jaws remain stable.
    ``1.4826 * MAD`` is the normal-distribution-consistent robust scale.
    """
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("effort samples must be a non-empty finite vector")
    median = float(np.median(samples))
    median_absolute_deviation = float(np.median(np.abs(samples - median)))
    return float(1.4826 * median_absolute_deviation)


class TCPArrivalTimeout(RuntimeError):
    """A TCP command reached its deadline without an arrival confirmation."""


class XYStoppedWithResidual(RuntimeError):
    """An executed XY step stopped near its goal and needs fresh vision."""

    def __init__(self, before, latest, target):
        self.before = np.asarray(before, dtype=np.float64).copy()
        self.latest = np.asarray(latest, dtype=np.float64).copy()
        self.target = np.asarray(target, dtype=np.float64).copy()
        self.residual_m = float(np.linalg.norm(self.latest[:3] - self.target[:3]))
        super().__init__(f"XY stopped with residual {self.residual_m * 1000:.3f} mm")


class XYMotionRejectedError(RuntimeError):
    """A Cartesian command was accepted by the API but produced no motion."""

    def __init__(self, message: str, before, latest, target) -> None:
        super().__init__(message)
        self.before = np.asarray(before, dtype=np.float64)
        self.latest = np.asarray(latest, dtype=np.float64)
        self.target = np.asarray(target, dtype=np.float64)


def _message_values(message, label: str) -> np.ndarray:
    if message is None or not hasattr(message, "msg"):
        raise RuntimeError(f"{label} feedback is unavailable")
    values = np.asarray(message.msg, dtype=np.float64)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise RuntimeError(f"{label} feedback is invalid: {values}")
    return values


def _arm_is_stopped(status) -> bool:
    if status is None or not hasattr(status, "msg"):
        return False
    return int(getattr(status.msg, "motion_status", -1)) == 0


def _feedback_stamp(message):
    """Read the driver's source timestamp, without substituting poll time."""
    value = getattr(message, "timestamp", None)
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise RuntimeError("TCP source timestamp is invalid")
    return value


def _arm_is_emergency_stopped(status) -> bool:
    """Return whether feedback reports a latched emergency-stop state."""
    if status is None or not hasattr(status, "msg"):
        return False
    value = getattr(status.msg, "arm_status", None)
    if value is None:
        return False
    try:
        if int(value) == 0x01:
            return True
    except (TypeError, ValueError):
        pass
    return "EMERGENCY_STOP" in str(value).upper()


class PiperHardware:
    """Connect to Piper V189 and expose focused wrist-only operations."""

    def __init__(
        self,
        channel: str = "can0",
        with_gripper: bool = False,
        cancel_event=None,
        status_callback=None,
    ) -> None:
        try:
            from pyAgxArm import (
                AgxArmFactory,
                ArmModel,
                PiperFW,
                create_agx_arm_config,
            )
        except ImportError as error:
            raise RuntimeError("Python cannot import pyAgxArm") from error
        self.recorded_channel = channel
        self.can_transport = tube_transport(channel)
        arm_config = create_agx_arm_config(
            robot=ArmModel.PIPER_X,
            firmeware_version=PiperFW.V189,
            interface="socketcan",
            channel=self.can_transport["channel"],
        )
        self.robot = AgxArmFactory.create_arm(arm_config)
        self.gripper = (
            self.robot.init_effector(self.robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
            if with_gripper
            else None
        )
        self.connected = False
        self.cancel_event = cancel_event
        self.status_callback = status_callback
        self.xy_trace_path = None

    def _record_xy_motion(
        self, outcome: str, before, target, latest, duration_s: float
    ) -> None:
        """Preserve XY response and the locked height for field diagnosis."""
        path = getattr(self, "xy_trace_path", None)
        if path is None:
            return
        before = np.asarray(before, np.float64)
        target = np.asarray(target, np.float64)
        observed = None if latest is None else np.asarray(latest, np.float64)
        record = {
            "monotonic_s": time.monotonic(),
            "outcome": outcome,
            "before_tcp": before.tolist(),
            "target_tcp": target.tolist(),
            "latest_tcp": None if observed is None else observed.tolist(),
            "command_xy_mm": (
                (target[:2] - before[:2]) * 1000.0
            ).tolist(),
            "actual_xy_mm": (
                None if observed is None else
                ((observed[:2] - before[:2]) * 1000.0).tolist()
            ),
            "xy_error_mm": None if observed is None else float(
                np.linalg.norm(observed[:2] - target[:2]) * 1000.0
            ),
            "z_error_mm": None if observed is None else float(
                abs(observed[2] - target[2]) * 1000.0
            ),
            "actual_z_change_mm": None if observed is None else float(
                (observed[2] - before[2]) * 1000.0
            ),
            "duration_s": float(duration_s),
        }
        try:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as error:
            logger.error(f"V1 XY trace write failed: {error}")

    def _check_cancelled(self) -> None:
        fault = getattr(self, "_placement_fault", None)
        if fault is not None:
            raise fault
        guard = getattr(self, "_placement_guard", None)
        if guard is not None:
            guard.raise_if_failed()
        event = getattr(self, "cancel_event", None)
        if event is not None and event.is_set():
            from ..workflow.errors import ExecutionCancelled

            raise ExecutionCancelled("操作员已停止当前任务")
        recording_check = getattr(self, "_recording_check", None)
        if recording_check is not None:
            try:
                recording_check()
            except Exception as error:
                # A blocked disk/camera sink must not leave a distant MoveL active.
                self._hold_after_callback_failure()
                raise RuntimeError(f"Placement recording stopped motion; current-joint hold commanded: {error}") from error

    def _emit_status(self, **values) -> None:
        callback = getattr(self, "status_callback", None)
        if callback is not None:
            callback(dict(values))

    def _record_target(self, kind, target) -> None:
        sink = getattr(self, "_recording_target", None)
        if sink is not None:
            try:
                sink(kind, target)
            except Exception as error:
                self._hold_after_callback_failure()
                raise RuntimeError(f"Placement command recording failed; current-joint hold commanded: {error}") from error

    def _hold_after_callback_failure(self):
        """Callbacks may have moved backwards; never hold their pre-call pose."""
        from .slot_approach import hold_current_joints
        result = hold_current_joints(self.robot)
        if not result.get("requested"):
            raise RuntimeError(f"No fresh healthy feedback for callback failure hold: {result}")

    def kinematic_condition(
        self,
        joint_rad,
        characteristic_length_m: float = 0.25,
    ) -> float:
        """Return the numerical Piper-X six-axis Jacobian condition number."""
        return numerical_jacobian_condition(
            joint_rad,
            self.robot.fk,
            characteristic_length_m=characteristic_length_m,
        )

    def connect(self) -> None:
        """Connect to the configured CAN interface."""
        self._tcp_still_proof = None
        self._check_cancelled()
        connect_bound(self.robot, self.recorded_channel, self.can_transport)
        self.connected = True
        self._emit_status(connected=True)

    def _enable_all_joints_stably(
        self,
        timeout_s: float,
        required_samples: int = 5,
    ) -> None:
        """Require repeated enabled feedback, not one possibly stale sample."""
        deadline = time.monotonic() + float(timeout_s)
        stable_count = 0
        while time.monotonic() < deadline:
            self._check_cancelled()
            enabled = bool(self.robot.enable())
            stable_count = stable_count + 1 if enabled else 0
            if stable_count >= int(required_samples):
                return
            time.sleep(0.08)
        statuses = None
        try:
            statuses = self.robot.get_joints_enable_status_list()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
        raise RuntimeError(
            "Piper joint enable did not remain stable; "
            f"joint_enabled={statuses}"
        )

    def _reject_latched_emergency_stop(self) -> None:
        """Fail before any motion when the previous stop is still latched."""
        try:
            status = self.robot.get_arm_status()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return
        if not _arm_is_emergency_stopped(status):
            return
        raise RuntimeError(
            "Piper controller remains in EMERGENCY_STOP after a software or "
            "physical stop; no motion command was sent. Support the arm, "
            "clear the workspace, release the physical emergency stop, then "
            "run from the V1 directory: ../.venv-tapir/bin/python -m "
            "wrist_tube_sorter.recover_arm --config config/wrist_only.yaml "
            "and type RECOVER."
        )

    def recover_controller_hold(
        self,
        timeout_s: float = 10.0,
        feedback_timeout_s: float = 5.0,
        stationary_duration_s: float = 0.6,
    ) -> None:
        """Explicitly reset a latched controller and restore joint holding.

        This operation intentionally does not command a joint target.  Because
        ``reset()`` can briefly remove holding torque, callers must obtain
        operator confirmation and physically support an arm that could fall.
        """
        self._check_cancelled()
        logger.debug("Piper recovery: confirming the supported arm is stationary...")
        try:
            self.wait_for_joints_still(
                stable_duration_s=float(stationary_duration_s),
                timeout_s=float(feedback_timeout_s),
            )
        except RuntimeError as error:
            message = str(error)
            if (
                "joint feedback is unavailable" in message
                and "motor feedback is unavailable" in message
            ):
                raise RuntimeError(
                    "No Piper joint or motor feedback was received before "
                    "reset; reset was NOT sent. Verify arm/controller power, "
                    "CAN wiring, physical emergency-stop state, and that can0 "
                    "is the correct 1 Mbps interface."
                ) from error
            raise
        self._check_cancelled()
        logger.debug("Piper recovery: resetting latched motion-controller state...")
        self.robot.reset()
        time.sleep(0.3)
        self._check_cancelled()
        logger.debug("Piper recovery: restoring joint hold...")
        self._enable_all_joints_stably(timeout_s=float(timeout_s))
        self.robot.set_motion_mode(self.robot.OPTIONS.MOTION_MODE.P)
        time.sleep(0.3)
        self._enable_all_joints_stably(timeout_s=float(timeout_s))
        self._emit_status(arm_enabled=True)
        logger.debug("Piper controller recovery/hold PASS")

    def snapshot(self, timeout_s: float = 5.0) -> PoseSnapshot:
        """Return fresh, FK-consistent joint and TCP feedback.

        pyAgxArm can briefly expose an initialized all-zero TCP immediately
        after reconnecting. Three newly timestamped pairs must agree with the
        Piper-X forward kinematics before a pose is accepted for teaching.
        """
        deadline = time.monotonic() + float(timeout_s)
        latest_error = None
        last_joint_timestamp = float("-inf")
        last_tcp_timestamp = float("-inf")
        consistent_count = 0
        while time.monotonic() < deadline:
            self._check_cancelled()
            try:
                joint_message = self.robot.get_joint_angles()
                tcp_message = self.robot.get_tcp_pose()
                joints = _message_values(joint_message, "joint")
                tcp = _message_values(tcp_message, "TCP")
                joint_timestamp = float(joint_message.timestamp)
                tcp_timestamp = float(tcp_message.timestamp)
                if (
                    joint_timestamp <= last_joint_timestamp
                    or tcp_timestamp <= last_tcp_timestamp
                ):
                    time.sleep(0.01)
                    continue
                last_joint_timestamp = joint_timestamp
                last_tcp_timestamp = tcp_timestamp
                predicted = np.asarray(
                    self.robot.fk(joints.tolist()), dtype=np.float64
                )
                position_error = float(np.linalg.norm(predicted[:3] - tcp[:3]))
                angle_delta = (predicted[3:] - tcp[3:] + np.pi) % (2.0 * np.pi)
                angle_delta -= np.pi
                orientation_error = float(np.linalg.norm(angle_delta))
                consistent = bool(
                    position_error <= 0.005 and orientation_error <= 0.03
                )
                consistent_count = consistent_count + 1 if consistent else 0
                if consistent_count >= 3:
                    return PoseSnapshot(joint_rad=joints, tcp_pose=tcp,
                                        joint_source_timestamp=joint_timestamp,
                                        tcp_source_timestamp=tcp_timestamp)
                if not consistent:
                    latest_error = RuntimeError(
                        "feedback is not FK-consistent: "
                        f"position_error={position_error:.6f} m, "
                        f"orientation_error={orientation_error:.6f} rad"
                    )
            except RuntimeError as error:
                latest_error = error
            time.sleep(0.01)
        raise RuntimeError(f"pose feedback timed out: {latest_error}")

    def wait_for_tcp_still(
        self,
        stable_duration_s: float = 0.6,
        translation_span_m: float = 0.00015,
        orientation_span_rad: float = 0.002,
        timeout_s: float = 5.0,
        minimum_wait_s: float = 0.0,
        rejection_before_tcp=None,
        rejection_target_tcp=None,
        reuse_recent_s: float = 0.0,
        unstable_duration_s: float | None = None,
        response_before_tcp=None,
        response_minimum_m: float = 0.0001,
        response_timeout_s: float = 1.5,
    ) -> np.ndarray:
        """Wait until fresh TCP feedback stays inside one small pose window.

        Piper firmware can leave ``motion_status`` busy after a completed
        command.  Treat that flag as diagnostic only: physical stationarity is
        established from a complete window of newly timestamped TCP samples.
        With optional rejection targets, a stopped driver and less than 2%
        XY progress after 1.5 seconds raise a recoverable no-motion exception.
        With a response start pose, stationarity can complete after measured
        XY movement, or after the response deadline if no movement is seen.
        Samples before the first response cannot prove post-motion stability.
        """
        limits = np.asarray(
            [
                stable_duration_s,
                translation_span_m,
                orientation_span_rad,
                timeout_s,
                minimum_wait_s,
            ],
            dtype=float,
        )
        if not np.isfinite(limits).all() or np.any(limits[:4] <= 0) or minimum_wait_s < 0:
            raise ValueError("TCP stationary wait limits are invalid")
        response_before = None
        if response_before_tcp is not None:
            response_before = np.asarray(response_before_tcp, dtype=float)
            if (response_before.shape != (6,) or not np.isfinite(response_before).all()
                    or not np.isfinite([response_minimum_m, response_timeout_s]).all()
                    or response_minimum_m <= 0 or response_timeout_s <= 0):
                raise ValueError("TCP response wait limits are invalid")
        response_seen = response_before is None
        check_rejection = (
            rejection_before_tcp is not None or rejection_target_tcp is not None
        )
        if check_rejection:
            before = np.asarray(rejection_before_tcp, dtype=float)
            target = np.asarray(rejection_target_tcp, dtype=float)
            if (
                before.shape != (6,)
                or target.shape != (6,)
                or not np.isfinite(before).all()
                or not np.isfinite(target).all()
                or np.linalg.norm(target[:2] - before[:2]) <= 0
            ):
                raise ValueError("placement rejection targets are invalid")
            commanded = float(np.linalg.norm(target[:2] - before[:2]))
        self._check_cancelled()
        proof = getattr(self, "_tcp_still_proof", None)
        if (
            proof is not None
            and 0 < reuse_recent_s <= 0.35
            and not check_rejection
            and response_before is None
            and minimum_wait_s == 0
        ):
            (
                completed,
                last_stamp,
                held_pose,
                duration,
                translation_limit,
                rotation_limit,
            ) = proof
            if (
                time.monotonic() - completed <= reuse_recent_s
                and duration >= stable_duration_s
                and translation_limit <= translation_span_m
                and rotation_limit <= orientation_span_rad
            ):
                message = self.robot.get_tcp_pose()
                current = _message_values(message, "TCP")
                if (
                    float(message.timestamp) > last_stamp
                    and np.linalg.norm(current[:3] - held_pose[:3]) <= translation_span_m
                    and rotation_error_rad(current[3:], held_pose[3:])
                    <= orientation_span_rad
                ):
                    # Do not refresh the proof clock: a fresh full window is
                    # required again once the original proof expires.
                    return current.copy()
        if unstable_duration_s is not None and (
            not np.isfinite(unstable_duration_s) or unstable_duration_s < stable_duration_s
        ):
            raise ValueError("unstable TCP window must be at least the normal window")
        self._tcp_still_proof = None
        started = time.monotonic()
        deadline = started + float(timeout_s)
        window_start = started + float(minimum_wait_s)
        samples: list[tuple[float, np.ndarray]] = []
        last_feedback_timestamp = float("-inf")
        latest_translation_span = float("inf")
        latest_orientation_span = float("inf")
        latest_error = None
        latest_motion_status = None
        while time.monotonic() < deadline:
            self._check_cancelled()
            now = time.monotonic()
            try:
                message = self.robot.get_tcp_pose()
                pose = _message_values(message, "TCP")
                feedback_timestamp = float(message.timestamp)
            except (AttributeError, RuntimeError, TypeError, ValueError) as error:
                latest_error = error
                samples.clear()
                time.sleep(0.03)
                continue
            try:
                status = self.robot.get_arm_status()
                latest_motion_status = int(
                    getattr(getattr(status, "msg", None), "motion_status", -1)
                )
            except (AttributeError, RuntimeError, TypeError, ValueError):
                latest_motion_status = None
            if feedback_timestamp <= last_feedback_timestamp:
                time.sleep(0.01)
                continue
            last_feedback_timestamp = feedback_timestamp
            if now < window_start:
                # Samples from the command's startup delay cannot establish
                # stationarity before the arm has had time to begin moving.
                samples.clear()
                time.sleep(0.03)
                continue
            if (not response_seen and
                    np.linalg.norm(pose[:2] - response_before[:2]) >= response_minimum_m):
                response_seen = True
                samples.clear()
            samples.append((now, pose))
            cutoff = now - float(stable_duration_s)
            # Keep one sample immediately before the cutoff. Without this
            # anchor, periodic sampling always leaves a window slightly
            # shorter than stable_duration_s and can never satisfy the time
            # coverage check below.
            older = [sample for sample in samples if sample[0] <= cutoff]
            recent = [sample for sample in samples if sample[0] > cutoff]
            samples = ([older[-1]] if older else []) + recent
            if len(samples) >= 3 and now - samples[0][0] >= float(stable_duration_s):
                poses = np.stack([sample[1] for sample in samples])
                reference_position = np.median(poses[:, :3], axis=0)
                latest_translation_span = float(
                    np.max(np.linalg.norm(poses[:, :3] - reference_position, axis=1))
                )
                latest_orientation_span = float(
                    max(rotation_error_rad(pose[3:], poses[0, 3:]) for pose in poses)
                )
                if latest_translation_span <= float(
                    translation_span_m
                ) and latest_orientation_span <= float(orientation_span_rad):
                    if not response_seen and now - started < response_timeout_s:
                        time.sleep(0.03)
                        continue
                    if check_rejection:
                        # Do not diagnose a delayed start as an ignored command.
                        if now - started < 1.5:
                            time.sleep(0.03)
                            continue
                        actual = float(np.linalg.norm(poses[-1, :2] - before[:2]))
                        if latest_motion_status == 0 and actual / commanded < 0.02:
                            raise XYMotionRejectedError(
                                "placement XY command produced no motion after stable feedback",
                                before,
                                poses[-1].copy(),
                                target,
                            )
                    self._tcp_still_proof = (
                        time.monotonic(),
                        feedback_timestamp,
                        poses[-1].copy(),
                        stable_duration_s,
                        translation_span_m,
                        orientation_span_rad,
                    )
                    return poses[-1].copy()
                if unstable_duration_s is not None:
                    stable_duration_s = float(unstable_duration_s)
            time.sleep(0.03)
        raise RuntimeError(
            "TCP did not remain stationary for the required interval: "
            f"translation_span={latest_translation_span:.6f} m, "
            f"orientation_span={latest_orientation_span:.6f} rad; "
            f"latest_feedback_error={latest_error}; "
            f"latest_motion_status={latest_motion_status}"
        )

    def wait_for_joints_still(
        self,
        stable_duration_s: float = 0.6,
        joint_span_rad: float = 0.001,
        motor_velocity_max_rad_s: float = 0.01,
        timeout_s: float = 5.0,
    ) -> np.ndarray:
        """Require fresh joint positions to remain stationary.

        Piper motor velocity feedback can be coarsely quantized or noisy even
        while the aggregate joint positions are exactly stationary (observed
        especially on J6 after zero calibration). Velocity is retained for
        diagnostics, but the safety gate uses a bounded span of fresh measured
        positions over the complete stability interval.
        """
        deadline = time.monotonic() + float(timeout_s)
        samples: list[tuple[float, np.ndarray]] = []
        last_feedback_timestamp = float("-inf")
        latest_span = float("inf")
        latest_maximum_velocity = float("inf")
        latest_error = None
        while time.monotonic() < deadline:
            self._check_cancelled()
            now = time.monotonic()
            motor_messages = None
            try:
                message = self.robot.get_joint_angles()
                joints = _message_values(message, "joint")
                feedback_timestamp = float(message.timestamp)
                try:
                    motor_messages = [
                        self.robot.get_motor_states(index)
                        for index in range(1, 7)
                    ]
                    if any(item is None for item in motor_messages):
                        motor_messages = None
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    motor_messages = None
                if motor_messages is None:
                    maximum_velocity = 0.0
                else:
                    velocities = np.asarray(
                        [item.msg.velocity for item in motor_messages],
                        dtype=np.float64,
                    )
                    if velocities.shape != (6,) or not np.isfinite(velocities).all():
                        raise RuntimeError("motor velocity feedback is invalid")
                    maximum_velocity = float(np.max(np.abs(velocities)))
            except (AttributeError, RuntimeError, TypeError, ValueError) as error:
                aggregate_error = error
                try:
                    motor_messages = [
                        self.robot.get_motor_states(index)
                        for index in range(1, 7)
                    ]
                    if any(message is None for message in motor_messages):
                        raise RuntimeError("motor feedback is unavailable")
                    joints = np.asarray(
                        [message.msg.position for message in motor_messages],
                        dtype=np.float64,
                    )
                    velocities = np.asarray(
                        [message.msg.velocity for message in motor_messages],
                        dtype=np.float64,
                    )
                    if (
                        joints.shape != (6,)
                        or velocities.shape != (6,)
                        or not np.isfinite(joints).all()
                        or not np.isfinite(velocities).all()
                    ):
                        raise RuntimeError("motor position/velocity feedback is invalid")
                    feedback_timestamp = min(
                        float(message.timestamp) for message in motor_messages
                    )
                    maximum_velocity = float(np.max(np.abs(velocities)))
                except (AttributeError, RuntimeError, TypeError, ValueError) as motor_error:
                    latest_error = RuntimeError(
                        f"aggregate={aggregate_error}; motor={motor_error}"
                    )
                    samples.clear()
                    time.sleep(0.03)
                    continue
            latest_maximum_velocity = maximum_velocity
            if feedback_timestamp <= last_feedback_timestamp:
                time.sleep(0.01)
                continue
            last_feedback_timestamp = feedback_timestamp
            # Before reset Piper may legitimately report TEACHING_MODE with
            # REACH_TARGET_POS_FAILED even while every motor is stationary.
            # Fresh measured position/velocity is the physical safety check;
            # motion_status describes the previous controller command here.
            # Do not gate on the motor velocity field. Some Piper firmware
            # reports large alternating J6 velocities while its fresh
            # aggregate position remains bit-for-bit stationary. A truly
            # moving arm is rejected by the position span below.
            samples.append((now, joints))
            cutoff = now - float(stable_duration_s)
            older = [sample for sample in samples if sample[0] <= cutoff]
            recent = [sample for sample in samples if sample[0] > cutoff]
            samples = ([older[-1]] if older else []) + recent
            if len(samples) >= 3 and now - samples[0][0] >= 0.95 * float(
                stable_duration_s
            ):
                joint_samples = np.stack([sample[1] for sample in samples])
                reference = np.median(joint_samples, axis=0)
                latest_span = float(
                    np.max(np.abs(joint_samples - reference))
                )
                if latest_span <= float(joint_span_rad):
                    return joint_samples[-1].copy()
            time.sleep(0.03)
        raise RuntimeError(
            "joint feedback did not remain stationary for the required "
            f"interval: joint_span={latest_span:.6f} rad; "
            f"maximum_motor_velocity={latest_maximum_velocity:.6f} rad/s; "
            f"latest_feedback_error={latest_error}"
        )

    def prepare_gripper(
        self,
        speed_percent: int = 10,
        timeout_s: float = 10.0,
        payload_level: str = "half",
        stationary_duration_s: float = 0.6,
        reset_controller: bool = True,
    ) -> None:
        """Configure Piper and enter position mode, optionally resetting first."""
        if self.gripper is None:
            raise RuntimeError("PiperHardware was created without a gripper")
        self._tcp_still_proof = None
        self._check_cancelled()
        payload_level = str(payload_level).strip().lower()
        valid_payloads = tuple(self.robot.OPTIONS.PAYLOAD.value_list())
        if payload_level not in valid_payloads:
            raise ValueError(
                f"Piper payload must be one of {valid_payloads}, got "
                f"{payload_level!r}"
            )

        if bool(reset_controller):
            logger.debug("Piper startup: confirming the arm is stationary...")
            self.wait_for_joints_still(
                stable_duration_s=float(stationary_duration_s),
                timeout_s=float(timeout_s),
            )

            # reset() clears the motion-controller state. It does not calibrate
            # a joint or write the current physical position as a new joint zero.
            logger.debug("Piper startup: resetting motion-controller state...")
            self.robot.reset()
            time.sleep(0.3)
        else:
            # Acquire holding torque before waiting or changing configuration.
            # This avoids the brief unsupported interval caused by reset().
            logger.debug("Piper startup: enabling joint hold without controller reset...")
            self._reject_latched_emergency_stop()
            try:
                self._enable_all_joints_stably(timeout_s=float(timeout_s))
            except RuntimeError as error:
                if "joint enable did not remain stable" not in str(error):
                    raise
                raise RuntimeError(
                    f"{error}. The controller may still be latched after a "
                    "software/physical emergency stop or power interruption. "
                    "Do not enable startup_reset on an unsupported arm. "
                    "Support the arm, release the physical emergency stop, "
                    "then run: python3 -m wrist_tube_sorter.recover_arm "
                    "--config config/wrist_only.yaml"
                ) from error
            self.robot.set_motion_mode(self.robot.OPTIONS.MOTION_MODE.P)
            logger.debug("Piper startup: confirming the held arm is stationary...")
            self.wait_for_joints_still(
                stable_duration_s=float(stationary_duration_s),
                timeout_s=float(timeout_s),
            )

        logger.debug("Piper startup: setting horizontal installation and "
            f"payload={payload_level}...")
        self.robot.set_installation_pos(
            self.robot.OPTIONS.INSTALLATION_POS.HORIZONTAL
        )
        if not self.robot.set_payload(payload_level, timeout=2.0):
            raise RuntimeError(
                f"Piper payload setting was not acknowledged: {payload_level}"
            )

        logger.debug("Piper startup: enabling/verifying all joints...")
        self._enable_all_joints_stably(timeout_s=float(timeout_s))
        self.robot.set_speed_percent(int(speed_percent))
        self.robot.set_tcp_offset([0.0] * 6)
        self.robot.set_motion_mode(self.robot.OPTIONS.MOTION_MODE.P)
        time.sleep(0.3)
        logger.debug("Piper startup: verifying joint enable remains stable...")
        self._enable_all_joints_stably(timeout_s=float(timeout_s))
        self._emit_status(arm_enabled=True)
        logger.debug("Piper startup preflight PASS")

    def prepare_gripper_without_reset(
        self,
        speed_percent: int = 10,
        timeout_s: float = 10.0,
        stationary_duration_s: float = 0.6,
    ) -> None:
        """Enter position control without resetting the taught arm position.

        This is intended for hand-positioned teaching.  It deliberately skips
        ``reset()``, installation and payload writes, but still sends an
        idempotent enable command because an arm that was moved by hand is
        commonly left released or in teaching mode.
        """
        self._tcp_still_proof = None
        self._check_cancelled()
        if self.gripper is None:
            raise RuntimeError("PiperHardware was created without a gripper")
        logger.debug("Piper teaching startup: confirming the arm is stationary...")
        self.wait_for_joints_still(
            stable_duration_s=float(stationary_duration_s),
            timeout_s=float(timeout_s),
        )
        logger.debug("Piper teaching startup: enabling position control without reset...")
        self._enable_all_joints_stably(timeout_s=float(timeout_s))
        self.robot.set_speed_percent(int(speed_percent))
        self.robot.set_tcp_offset([0.0] * 6)
        self.robot.set_motion_mode(self.robot.OPTIONS.MOTION_MODE.P)
        time.sleep(0.3)
        self._enable_all_joints_stably(timeout_s=float(timeout_s))
        self._emit_status(arm_enabled=True)
        logger.debug("Piper teaching startup PASS (controller reset skipped)")

    def move_to_joint_target(
        self,
        target_rad,
        tolerance_rad: float,
        timeout_s: float,
        label: str = "joint target",
        progress_callback=None,
        progress_interval_s: float = 0.10,
        abort_on_progress_error: bool = False,
        stop_requested=None,
    ) -> np.ndarray:
        """Move six joints to one saved survey seed and verify feedback."""
        self._tcp_still_proof = None
        self._check_cancelled()
        target = np.asarray(target_rad, dtype=np.float64)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("joint target must contain six finite values")
        if stop_requested is not None and stop_requested():
            self._hold_after_callback_failure()
            return self.wait_for_joints_still(timeout_s=5.)
        before = _message_values(self.robot.get_joint_angles(), "joint")
        self._record_target("joint_endpoint", target)
        self.robot.move_j(target.tolist())
        started_at = time.monotonic()
        deadline = time.monotonic() + float(timeout_s)
        stable_count = 0
        latest = None
        previous = None
        last_report = 0.0
        last_callback = float("-inf")
        callback_error = None
        while time.monotonic() < deadline:
            self._check_cancelled()
            if stop_requested is not None and stop_requested():
                self._hold_after_callback_failure()
                return self.wait_for_joints_still(timeout_s=5.)
            latest = _message_values(self.robot.get_joint_angles(), "joint")
            maximum_error = float(np.max(np.abs(latest - target)))
            if time.monotonic() - last_report >= 1.0:
                logger.debug(f"{label}: max_joint_error={maximum_error:.4f} rad")
                last_report = time.monotonic()
            status = self.robot.get_arm_status()
            stopped = _arm_is_stopped(status)
            feedback_stable = bool(
                previous is not None
                and float(np.max(np.abs(latest - previous)))
                <= min(0.001, 0.25 * float(tolerance_rad))
            )
            now = time.monotonic()
            moved = float(np.max(np.abs(latest - before)))
            if (
                now - started_at >= 2.0
                and moved < 0.002
                and maximum_error > max(0.05, 3.0 * float(tolerance_rad))
            ):
                enabled = None
                try:
                    enabled = self.robot.get_joints_enable_status_list()
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass
                status_message = getattr(status, "msg", None)
                raise RuntimeError(
                    f"{label} command produced no joint motion; "
                    f"max_error={maximum_error:.4f} rad, "
                    f"joint_enabled={enabled}, arm_status={status_message}"
                )
            if (
                progress_callback is not None
                and callback_error is None
                and now - last_callback >= float(progress_interval_s)
            ):
                try:
                    if progress_callback() is True:
                        # A jaw recovery physically returned and reissued the target.
                        # Restart progress/settling from CURRENT feedback, keeping
                        # the original overall timeout as an upper bound.
                        before = _message_values(self.robot.get_joint_angles(), "joint").copy()
                        started_at = time.monotonic()
                        stable_count, previous = 0, None
                        last_callback = started_at
                        continue
                except Exception as error:
                    callback_error = error
                    if abort_on_progress_error:
                        try:
                            self._hold_after_callback_failure()
                        except Exception as hold_error:
                            raise RuntimeError(
                                f"{label} live callback failed and current-"
                                "joint hold also failed: "
                                f"callback={error}; hold={hold_error}"
                            ) from hold_error
                        raise RuntimeError(
                            f"{label} aborted after live callback failed; "
                            f"current-joint hold commanded: {error}"
                        ) from error
                last_callback = now
            stable_count = (
                stable_count + 1
                if (stopped or feedback_stable)
                and maximum_error <= tolerance_rad
                else 0
            )
            if stable_count >= 5:
                self.robot.set_motion_mode(self.robot.OPTIONS.MOTION_MODE.P)
                time.sleep(0.2)
                if callback_error is not None:
                    raise RuntimeError(
                        f"{label} completed but live callback failed: "
                        f"{callback_error}"
                    )
                return latest
            previous = latest.copy()
            time.sleep(0.05)
        maximum_error = None
        if latest is not None:
            maximum_error = float(np.max(np.abs(latest - target)))
        raise RuntimeError(
            f"{label} verification timed out: max_error={maximum_error}; "
            f"live_callback_error={callback_error}"
        )

    def move_xy(
        self,
        delta_xy_m,
        position_tolerance_m: float,
        completion_fraction: float,
        timeout_s: float,
        stable_delta_m: float = 0.00015,
        orientation_tolerance_rad: float = 0.02,
        locked_tcp_pose=None,
        visual_residual_limit_m: float | None = None,
        z_tolerance_m: float | None = None,
        require_visual_confirmation: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Move TCP in XY, optionally finishing with a fresh visual check.

        Without ``z_tolerance_m``, keep the existing three-dimensional
        position gate. With it, position_tolerance_m bounds the XY norm
        and z_tolerance_m independently bounds absolute Z drift.
        Placement's visual mode returns a settled, bounded actual pose;
        reaching the commanded XY precision is not an alignment verdict.
        Its caller must reobserve the tube and slot before moving or releasing.
        """
        delta = np.asarray(delta_xy_m, dtype=np.float64)
        if delta.shape != (2,) or not np.isfinite(delta).all():
            raise ValueError("XY delta must contain two finite values")
        if float(np.linalg.norm(delta)) <= 0.0:
            raise ValueError("XY delta may not be zero")
        if z_tolerance_m is not None and not (
            np.isfinite(z_tolerance_m) and 0.0 < z_tolerance_m <= 0.0008
            and np.isfinite(position_tolerance_m)
            and 0.0 < position_tolerance_m <= 0.0006
        ):
            raise ValueError("separate XY/Z tolerances: XY in (0, 0.6] mm, Z in (0, 0.8] mm")
        z_hold_tolerance_m = (
            float(position_tolerance_m) if z_tolerance_m is None
            else float(z_tolerance_m)
        )
        if visual_residual_limit_m is not None and not (
            position_tolerance_m <= visual_residual_limit_m <= 0.00075
        ):
            raise ValueError("visual XY residual limit must be tolerance..0.75 mm")
        if require_visual_confirmation and (
            visual_residual_limit_m is None or z_tolerance_m is None
        ):
            raise ValueError("visual motion requires separate Z and XY residual limits")
        self._tcp_still_proof = None
        self._check_cancelled()
        before = self.snapshot().tcp_pose
        target = before.copy()
        target[:2] += delta
        if locked_tcp_pose is not None:
            locked = np.asarray(locked_tcp_pose, dtype=np.float64)
            if locked.shape != (6,) or not np.isfinite(locked).all():
                raise ValueError("locked TCP pose must contain six finite values")
            target[2:] = locked[2:]
        last_stamp = _feedback_stamp(self.robot.get_tcp_pose())
        if require_visual_confirmation and last_stamp is None:
            raise RuntimeError("visual XY motion requires timestamped TCP feedback")
        self.command_tcp_target_nowait(target, linear=False)
        started_at = time.monotonic()
        deadline = time.monotonic() + float(timeout_s)
        stable_count = 0
        latest = None
        previous = None
        stopped = False
        position_error = float("inf")
        xy_error = z_error = completion_error = float("inf")
        orientation_error = float("inf")
        progress_fraction = 0.0
        feedback_delta = float("inf")
        commanded = float(np.linalg.norm(target[:2] - before[:2]))
        residual_stable_count = 0
        last_fresh_at = started_at
        while time.monotonic() < deadline:
            self._check_cancelled()
            try:
                message = self.robot.get_tcp_pose()
                stamp = _feedback_stamp(message)
                if last_stamp is not None and stamp is None:
                    raise RuntimeError("TCP source timestamp disappeared")
                received = _message_values(message, "TCP")
            except (RuntimeError, TypeError, ValueError, OSError) as error:
                self._hold_after_callback_failure()
                self._record_xy_motion("invalid_feedback", before, target, latest,
                                       time.monotonic() - started_at)
                raise RuntimeError(f"XY motion held after invalid TCP feedback: {error}") from error
            if last_stamp is not None and stamp is not None and stamp <= last_stamp:
                stable_count = residual_stable_count = 0
                if time.monotonic() - last_fresh_at >= min(0.75, float(timeout_s)):
                    self._record_xy_motion("stale_feedback", before, target, latest,
                                           time.monotonic() - started_at)
                    # Hold fresh current joints; stale TCP cannot authorize
                    # completion or a recoverable visual residual.
                    self._hold_after_callback_failure()
                    raise RuntimeError("XY motion stopped on stale TCP feedback")
                time.sleep(0.05)
                continue
            last_stamp = stamp
            last_fresh_at = time.monotonic()
            latest = received
            position_error = float(np.linalg.norm(latest[:3] - target[:3]))
            xy_error = float(np.linalg.norm(latest[:2] - target[:2]))
            z_error = float(abs(latest[2] - target[2]))
            completion_error = position_error if z_tolerance_m is None else xy_error
            angle_delta = (latest[3:] - target[3:] + np.pi) % (2.0 * np.pi)
            angle_delta -= np.pi
            orientation_error = float(np.linalg.norm(angle_delta))
            actual = float(np.linalg.norm(latest[:2] - before[:2]))
            progress_fraction = actual / commanded
            status = self.robot.get_arm_status()
            stopped = _arm_is_stopped(status)
            feedback_delta = (
                float(np.linalg.norm(latest[:3] - previous[:3]))
                if previous is not None
                else float("inf")
            )
            feedback_stable = feedback_delta <= float(stable_delta_m)
            signed_progress = float(
                np.dot(latest[:2] - before[:2], delta) / np.dot(delta, delta)
            )
            rejected = bool(
                time.monotonic() - started_at >= 1.5
                and stopped
                and feedback_stable
                and progress_fraction < 0.02
                and (not require_visual_confirmation or (
                    z_error <= z_hold_tolerance_m
                    and orientation_error <= orientation_tolerance_rad
                ))
            )
            if rejected:
                self._record_xy_motion(
                    "rejected", before, target, latest,
                    time.monotonic() - started_at,
                )
                raise XYMotionRejectedError(
                    "XY command produced no motion; target=%s latest=%s"
                    % (target.tolist(), latest.tolist()),
                    before,
                    latest,
                    target,
                )
            if require_visual_confirmation:
                # Fresh feedback, a settled physical pose and a bounded
                # positive move authorize reobservation, not final alignment.
                # The driver's busy flag and a 65% completion fraction do not
                # add a second precision verdict to the visual control loop.
                stable_count = (
                    stable_count + 1
                    if feedback_stable
                    and xy_error <= visual_residual_limit_m
                    and z_error <= z_hold_tolerance_m
                    and orientation_error <= orientation_tolerance_rad
                    and 0.02 <= signed_progress <= 1.15
                    and actual >= min(commanded * 0.1, float(stable_delta_m))
                    else 0
                )
                if stable_count >= 3:
                    self._record_xy_motion(
                        "awaiting_visual_confirmation", before, target, latest,
                        time.monotonic() - started_at,
                    )
                    return before, latest
                previous = latest.copy()
                time.sleep(0.05)
                continue
            stable_count = (
                stable_count + 1
                if (stopped or feedback_stable)
                and completion_error <= position_tolerance_m
                and z_error <= z_hold_tolerance_m
                and orientation_error <= orientation_tolerance_rad
                and max(0.65, completion_fraction) <= signed_progress <= 1.15
                else 0
            )
            if stable_count >= 3:
                self._record_xy_motion(
                    "completed", before, target, latest,
                    time.monotonic() - started_at,
                )
                return before, latest
            residual_stable_count = (
                residual_stable_count + 1
                if visual_residual_limit_m is not None
                and stopped and feedback_stable
                and completion_error <= visual_residual_limit_m
                and z_error <= z_hold_tolerance_m
                and orientation_error <= orientation_tolerance_rad
                and 0.02 <= signed_progress <= 1.15
                and actual >= min(commanded * 0.1, float(stable_delta_m))
                else 0
            )
            if residual_stable_count >= 3:
                self._record_xy_motion(
                    "stopped_with_residual", before, target, latest,
                    time.monotonic() - started_at,
                )
                raise XYStoppedWithResidual(before, latest, target)
            previous = latest.copy()
            time.sleep(0.05)
        # Some Piper firmware stops reporting a fresh status transition just
        # after it has reached the controller's bounded residual band.  In
        # that case the old loop reaches its deadline even though the arm is
        # stationary, has made most of the commanded progress, and the
        # remaining error is small enough for visual re-observation.  Preserve
        # the safety gate, but expose the same recoverable state used by the
        # normal residual path instead of making the placement servo abort as
        # an opaque timeout.
        if (
            not require_visual_confirmation
            and visual_residual_limit_m is not None
            and latest is not None
            and stopped
            and time.monotonic() - last_fresh_at < 0.25
            and feedback_delta <= float(stable_delta_m)
            and position_tolerance_m < completion_error <= visual_residual_limit_m
            and z_error <= z_hold_tolerance_m
            and orientation_error <= orientation_tolerance_rad
            and max(0.65, completion_fraction) <= signed_progress <= 1.15
        ):
            self._record_xy_motion(
                "stopped_with_residual_timeout", before, target, latest,
                time.monotonic() - started_at,
            )
            raise XYStoppedWithResidual(before, latest, target)
        self._record_xy_motion(
            "timeout", before, target, latest,
            time.monotonic() - started_at,
        )
        raise RuntimeError(
            "XY motion timed out; target=%s latest=%s position_error_m=%.6f "
            "xy_error_m=%.6f z_error_m=%.6f "
            "orientation_error_rad=%.6f progress=%.3f stopped=%s "
            "feedback_delta_m=%.6f"
            % (
                target.tolist(),
                None if latest is None else latest.tolist(),
                position_error,
                xy_error,
                z_error,
                orientation_error,
                progress_fraction,
                stopped,
                feedback_delta,
            )
        )

    def move_to_tcp_target(
        self,
        target_tcp_pose,
        position_tolerance_m: float,
        timeout_s: float,
        stable_delta_m: float = 0.00015,
        orientation_tolerance_rad: float = 0.02,
        completion_fraction: float = 0.65,
        label: str = "TCP target",
        linear: bool = False,
        progress_callback=None,
        progress_interval_s: float = 0.10,
        abort_on_progress_error: bool = False,
        placement_approach: bool = False,
        keep_vertical: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Execute one TCP target, optionally sampling progress, and verify it.

        When ``abort_on_progress_error`` is enabled, a failing live-vision
        callback replaces the outstanding target with the latest measured TCP
        pose before the error is propagated.  This prevents a continuous
        descent from carrying on with a stale image-space target.

        ``placement_approach`` requires XY error <= 1 mm and signed Z error
        in [0, 2 mm], with the original orientation tolerance. Fresh, healthy
        feedback must remain inside those limits and stationary for 0.6 s.
        It changes only arrival acceptance, never the requested target pose.
        """
        self._tcp_still_proof = None
        self._check_cancelled()
        target = np.asarray(target_tcp_pose, dtype=np.float64)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("TCP target must contain six finite values")
        before = self.snapshot().tcp_pose
        if keep_vertical:
            from tube_sorting.common.kinematics.kinematics import vertical_tilt_rad
            if max(vertical_tilt_rad(before), vertical_tilt_rad(target)) > orientation_tolerance_rad:
                raise RuntimeError("Vertical descent requires upright start and target; no command sent")
        commanded = float(np.linalg.norm(target[:3] - before[:3]))
        if keep_vertical:
            self.command_tcp_target_nowait(target, linear=linear, keep_vertical=True)
        else:
            self.command_tcp_target_nowait(target, linear=linear)
        deadline = time.monotonic() + float(timeout_s)
        stable_count = 0
        latest = None
        previous = None
        last_report = 0.0
        position_error = float("inf")
        orientation_error = float("inf")
        progress_fraction = 0.0
        last_callback = float("-inf")
        callback_error = None
        approach_samples = []
        last_approach_stamps = None
        while time.monotonic() < deadline:
            self._check_cancelled()
            tcp_message = self.robot.get_tcp_pose()
            latest = _message_values(tcp_message, "TCP")
            if keep_vertical and vertical_tilt_rad(latest) > orientation_tolerance_rad:
                actual_tilt = vertical_tilt_rad(latest)
                self._hold_after_callback_failure()
                raise RuntimeError(
                    "Vertical motion stopped: actual tool tilt exceeds orientation tolerance; "
                    f"actual={np.degrees(actual_tilt):.3f}deg; "
                    f"limit={np.degrees(orientation_tolerance_rad):.3f}deg; "
                    f"motion={'MoveL' if linear else 'MoveJ'}; actual_pose={latest.tolist()}")
            position_error = float(np.linalg.norm(latest[:3] - target[:3]))
            angle_delta = (latest[3:] - target[3:] + np.pi) % (2.0 * np.pi)
            angle_delta -= np.pi
            orientation_error = float(np.linalg.norm(angle_delta))
            actual = float(np.linalg.norm(latest[:3] - before[:3]))
            progress_fraction = 1.0 if commanded < 1e-6 else actual / commanded
            status = self.robot.get_arm_status()
            stopped = _arm_is_stopped(status)
            now = time.monotonic()
            if (
                progress_callback is not None
                and callback_error is None
                and now - last_callback >= float(progress_interval_s)
            ):
                try:
                    if progress_callback() is True:
                        before = _message_values(self.robot.get_tcp_pose(), "TCP").copy()
                        commanded = float(np.linalg.norm(target[:3]-before[:3]))
                        stable_count, previous = 0, None
                        last_callback = time.monotonic()
                        approach_samples = []
                        last_approach_stamps = None
                        continue
                except Exception as error:
                    callback_error = error
                    if abort_on_progress_error:
                        try:
                            self._hold_after_callback_failure()
                        except Exception as hold_error:
                            raise RuntimeError(
                                f"{label} live callback failed and the "
                                "current-position hold command also failed: "
                                f"callback={error}; hold={hold_error}"
                            ) from hold_error
                        if isinstance(error, GripPause):
                            raise
                        raise RuntimeError(
                            f"{label} aborted after live callback failed; "
                            "current-position hold commanded: "
                            f"{error}"
                        ) from error
                last_callback = now
            feedback_delta = (
                float(np.linalg.norm(latest[:3] - previous[:3]))
                if previous is not None
                else float("inf")
            )
            stable = feedback_delta <= float(stable_delta_m)
            reached = bool(
                position_error <= float(position_tolerance_m)
                and orientation_error <= float(orientation_tolerance_rad)
            )
            stable_count = stable_count + 1 if reached and (stopped or stable) else 0
            if placement_approach:
                status_values = getattr(status, "msg", None)
                if status_values is None or (
                    getattr(status_values, "arm_status", None) is None
                    or getattr(status_values, "err_code", None) is None
                ):
                    raise RuntimeError(f"{label}: arm status feedback is unavailable")
                if (
                    int(status_values.arm_status) != 0
                    or int(status_values.err_code) != 0
                ):
                    raise RuntimeError(
                        f"{label}: arm fault/emergency stop: {status_values}"
                    )
                stamps = (_feedback_stamp(tcp_message), _feedback_stamp(status))
                if any(stamp is None for stamp in stamps):
                    raise RuntimeError(
                        f"{label}: source feedback timestamp is unavailable"
                    )
                if last_approach_stamps is not None and any(
                    stamp < previous_stamp
                    for stamp, previous_stamp in zip(stamps, last_approach_stamps)
                ):
                    raise RuntimeError(f"{label}: source feedback timestamp regressed")
                fresh = last_approach_stamps is None or all(
                    stamp > previous_stamp
                    for stamp, previous_stamp in zip(stamps, last_approach_stamps)
                )
                last_approach_stamps = stamps
                xy_error = float(np.linalg.norm(latest[:2] - target[:2]))
                z_above = float(latest[2] - target[2])
                reached = bool(
                    xy_error <= 0.001 + 1e-12
                    and -1e-12 <= z_above <= 0.002 + 1e-12
                    and orientation_error <= float(orientation_tolerance_rad)
                )
                stable_count = 0
                if not fresh or not reached:
                    approach_samples.clear()
                else:
                    approach_samples.append((now, latest.copy()))
                    cutoff = now - 0.6
                    older = [
                        sample for sample in approach_samples if sample[0] <= cutoff
                    ]
                    recent = [
                        sample for sample in approach_samples if sample[0] > cutoff
                    ]
                    approach_samples = ([older[-1]] if older else []) + recent
                    if (
                        len(approach_samples) >= 3
                        and now - approach_samples[0][0] >= 0.6
                    ):
                        poses = np.stack([sample[1] for sample in approach_samples])
                        position_span = float(np.max(np.linalg.norm(
                            poses[:, :3] - np.median(poses[:, :3], axis=0), axis=1,
                        )))
                        rotation_span = max(
                            rotation_error_rad(pose[3:], poses[0, 3:]) for pose in poses
                        )
                        if (
                            position_span <= float(stable_delta_m)
                            and rotation_span <= 0.002
                        ):
                            stable_count = 3
            if now - last_report >= 1.0:
                logger.debug(f"{label}: position_error={position_error:.4f} m")
                last_report = time.monotonic()
            if stable_count >= 3:
                if callback_error is not None:
                    raise RuntimeError(
                        f"{label} completed but live callback failed: "
                        f"{callback_error}"
                    )
                if placement_approach:
                    logger.debug(f"{label}: approach accepted after stationary feedback; "
                        f"XY={xy_error * 1000:.3f} mm "
                        f"Z_above={z_above * 1000:.3f} mm")
                return before, latest
            previous = latest.copy()
            # Keep the arm arrival cadence. Only sample the guarded lift faster
            # in the first 20 mm, on the same thread as the MoveL owner.
            if (abort_on_progress_error and callback_error is None
                    and getattr(progress_callback, "sample_between_polls", False) is True):
                periods = 5 if getattr(progress_callback, "fast_lift_sampling", False) is True else 3
                for i in range(periods):
                    time.sleep(0.05 / periods)
                    if i < periods - 1:
                        self._check_cancelled()
                        try:
                            progress_callback()
                        except Exception:
                            self._hold_after_callback_failure()
                            raise
            else:
                time.sleep(0.05)
        error_type = TCPArrivalTimeout if callback_error is None and latest is not None else RuntimeError
        raise error_type(
            f"{label} timed out: target={target.tolist()} "
            f"latest={None if latest is None else latest.tolist()} "
            f"position_error_m={position_error:.6f} "
            f"orientation_error_rad={orientation_error:.6f} "
            f"progress={progress_fraction:.3f}; "
            f"live_callback_error={callback_error}"
        )

    def command_tcp_target_nowait(
        self,
        target_tcp_pose,
        linear: bool = False,
        keep_vertical: bool = False,
    ) -> None:
        """Send one absolute base-frame TCP target without waiting for arrival."""
        self._check_cancelled()
        self._record_target("tcp_endpoint", target_tcp_pose)
        guard = getattr(self, "_placement_guard", None)
        if guard is not None:
            with guard.lock:
                guard.raise_if_failed()
                guard.poll()
                self._command_tcp_target_nowait(target_tcp_pose, linear, keep_vertical=keep_vertical)
            return
        self._command_tcp_target_nowait(target_tcp_pose, linear, keep_vertical=keep_vertical)

    def placement_servo_guard(self):
        """Monitor faults and fresh feedback throughout continuous placement."""
        from contextlib import nullcontext
        from .placement_feedback import PlacementFeedbackGuard

        if getattr(self, "_placement_guard", None) is not None:
            return nullcontext()
        return PlacementFeedbackGuard(self)

    def _command_tcp_target_nowait(self, target_tcp_pose, linear=False, *, keep_vertical=False):
        """Use EAIK+MoveJ, with an explicit MoveL exception for vertical descents."""
        self._check_cancelled()
        target = np.asarray(target_tcp_pose, dtype=np.float64)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("TCP target must contain six finite values")
        flange = self.robot.get_tcp2flange_pose(target.tolist())
        from tube_sorting.common.kinematics.eaik_servo import EaikIK
        if getattr(self, "_cartesian_ik", None) is None:
            from ..workflow.config import Config
            config = getattr(self, "motion_config", None) or Config.load()
            self._cartesian_ik = EaikIK(config, self.robot.fk)
        seed = _message_values(self.robot.get_joint_angles(), "joint")
        joints = self._cartesian_ik.solve(flange, [seed])
        if keep_vertical and not linear:
            inspection = self._cartesian_ik.check_vertical_movej(seed, joints)
            self._cartesian_ik.last_diagnostics["vertical_motion"] = inspection
        if linear:
            self._check_cancelled()
            self._tcp_still_proof = None
            self._record_target("resolved_joint_endpoint", joints)
            self.robot.move_l(flange)
            return
        self.command_joint_target_nowait(joints)

    def command_joint_target_nowait(self, target_joint_rad) -> None:
        """Send one checked servo MoveJ under the existing watchdog lock."""
        target = np.asarray(target_joint_rad, dtype=np.float64)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("Joint target must contain six finite angles")

        def send():
            self._check_cancelled()
            self._tcp_still_proof = None
            self._record_target("joint_endpoint", target)
            self.robot.move_j(target.tolist())

        guard = getattr(self, "_placement_guard", None)
        if guard is not None:
            with guard.lock:
                guard.raise_if_failed()
                guard.poll()
                send()
        else:
            send()

    def move_gripper(
        self,
        target_m: float,
        force_n: float,
        tolerance_m: float,
        timeout_s: float = 10.0,
        progress_callback=None,
        progress_interval_s: float = 0.10,
    ) -> float:
        """Command one gripper width and wait for matching enabled feedback."""
        self._tcp_still_proof = None
        self._check_cancelled()
        if self.gripper is None:
            raise RuntimeError("PiperHardware was created without a gripper")
        deadline = time.monotonic() + float(timeout_s)
        latest_width = None
        latest_enabled = False
        last_command = float("-inf")
        first_command = None
        previous_width = None
        stalled_count = 0
        last_callback = float("-inf")
        while time.monotonic() < deadline:
            self._check_cancelled()
            now = time.monotonic()
            if (
                progress_callback is not None
                and now - last_callback >= float(progress_interval_s)
            ):
                progress_callback()
                last_callback = now
            # Immediately after an arm-controller reset, the first gripper
            # command can only restore its enabled state. Repeat the same
            # idempotent target until fresh feedback confirms actual motion.
            if now - last_command >= 0.2:
                self.gripper.move_gripper_m(
                    value=float(target_m), force=float(force_n)
                )
                last_command = now
                if first_command is None:
                    first_command = now
            status = self.gripper.get_gripper_status()
            if status is not None:
                latest_width = float(status.msg.value)
                latest_enabled = bool(
                    status.msg.foc_status.driver_enable_status
                )
                if latest_enabled and abs(latest_width - target_m) <= tolerance_m:
                    self._emit_status(gripper_enabled=True)
                    return latest_width
                stable = bool(
                    previous_width is not None
                    and abs(latest_width - previous_width) <= 0.0001
                )
                stalled_count = stalled_count + 1 if latest_enabled and stable else 0
                if (
                    target_m >= 0.05
                    and latest_width < target_m - tolerance_m
                    and first_command is not None
                    and now - first_command >= 1.0
                    and stalled_count >= 5
                ):
                    raise RuntimeError(
                        "gripper opening stalled below the requested width; "
                        f"target={target_m:.3f} m latest={latest_width:.6f} m, "
                        "refusing repeated commands against the mechanical stop"
                    )
                previous_width = latest_width
            time.sleep(0.05)
        raise RuntimeError(
            f"gripper did not reach {target_m:.3f} m; latest={latest_width}, "
            f"driver_enabled={latest_enabled}"
        )

    def wait_for_gripper_still(
        self,
        target_width_m: float,
        tolerance_m: float,
        stable_duration_s: float = 0.15,
        timeout_s: float = 2.0,
    ) -> float:
        """Observe stable jaw feedback without resending the jaw command."""
        if self.gripper is None:
            raise RuntimeError("PiperHardware was created without a gripper")
        deadline = time.monotonic() + timeout_s
        samples = []
        last_source = None
        while time.monotonic() < deadline:
            self._check_cancelled()
            status = self.gripper.get_gripper_status()
            now = time.monotonic()
            source = getattr(status, "timestamp", None)
            if source is not None:
                if not np.isfinite(float(source)) or (
                    last_source is not None and float(source) <= last_source
                ):
                    time.sleep(0.05)
                    continue
                last_source = float(source)
            if status is not None:
                width = float(status.msg.value)
                enabled = bool(status.msg.foc_status.driver_enable_status)
                if (
                    enabled
                    and np.isfinite(width)
                    and abs(width - target_width_m) <= tolerance_m
                ):
                    samples.append((now, width))
                    while len(samples) > 3 and samples[1][0] <= now - stable_duration_s:
                        samples.pop(0)
                    if (
                        len(samples) >= 3
                        and now - samples[0][0] >= stable_duration_s
                        and np.ptp([sample[1] for sample in samples]) <= 0.0002
                    ):
                        return float(np.median([sample[1] for sample in samples]))
                else:
                    samples.clear()
            else:
                samples.clear()
            time.sleep(0.05)
        raise RuntimeError("gripper width was not stable after narrowing")

    def measure_gripper_effort_baseline(
        self,
        target_width_m: float,
        effort_limit_n: float,
        timeout_s: float = 2.0,
        required_samples: int = 7,
        width_tolerance_m: float = 0.004,
        width_stability_m: float = 0.0002,
        effort_stability_n: float = 0.05,
    ) -> GripperEffortBaseline:
        """Measure stable no-contact effort before descending around a tube."""
        self._tcp_still_proof = None
        self._check_cancelled()
        if self.gripper is None:
            raise RuntimeError("PiperHardware was created without a gripper")
        if required_samples < 3:
            raise ValueError("at least three baseline samples are required")
        if width_tolerance_m <= 0.0 or width_stability_m <= 0.0:
            raise ValueError("baseline width tolerances must be positive")
        if effort_stability_n <= 0.0:
            raise ValueError("baseline effort stability must be positive")
        deadline = time.monotonic() + float(timeout_s)
        widths: list[float] = []
        efforts: list[float] = []
        latest_width = None
        latest_effort = None
        latest_enabled = False
        last_command = float("-inf")
        while time.monotonic() < deadline:
            self._check_cancelled()
            now = time.monotonic()
            if now - last_command >= 0.2:
                self.gripper.move_gripper_m(
                    value=float(target_width_m), force=float(effort_limit_n)
                )
                last_command = now
            status = self.gripper.get_gripper_status()
            if status is None:
                widths.clear()
                efforts.clear()
                time.sleep(0.05)
                continue
            latest_width = float(status.msg.value)
            measured_effort = getattr(status.msg, "force", None)
            latest_effort = (
                None
                if measured_effort is None
                else abs(float(measured_effort))
            )
            latest_enabled = bool(status.msg.foc_status.driver_enable_status)
            valid = bool(
                latest_enabled
                and latest_effort is not None
                and np.isfinite(latest_effort)
                and abs(latest_width - float(target_width_m))
                <= float(width_tolerance_m)
            )
            if valid:
                widths.append(latest_width)
                efforts.append(float(latest_effort))
                widths = widths[-int(required_samples) :]
                efforts = efforts[-int(required_samples) :]
            else:
                widths.clear()
                efforts.clear()
            if len(widths) >= int(required_samples):
                width_spread = max(widths) - min(widths)
                effort_spread = max(efforts) - min(efforts)
                if (
                    width_spread <= float(width_stability_m)
                    and effort_spread <= float(effort_stability_n)
                ):
                    # Keep the raw range as the stability gate above, but use
                    # a robust spread for the adaptive contact threshold.  A
                    # single effort spike must not turn a valid ~0.05 N
                    # contact rise into an unnecessarily large rejection
                    # threshold.
                    return GripperEffortBaseline(
                        force_n=float(np.median(efforts)),
                        spread_n=_robust_effort_spread(efforts),
                        width_m=float(np.median(widths)),
                        samples=int(required_samples),
                    )
            time.sleep(0.05)
        raise RuntimeError(
            "gripper no-contact effort baseline was not stable; "
            f"latest_width={latest_width} m latest_effort={latest_effort} "
            f"enabled={latest_enabled}"
        )

    def close_gripper_for_grasp(
        self,
        target_m: float,
        force_n: float,
        maximum_contact_width_m: float,
        minimum_contact_width_m: float | None = None,
        timeout_s: float = 10.0,
        stable_delta_m: float = 0.0002,
        effort_baseline_n: float = 0.0,
        effort_delta_min_n: float = 0.05,
        effort_stability_n: float = 0.05,
        effort_over_limit_tolerance_n: float = 0.2,
        required_samples: int = 5,
        progress_callback=None,
        progress_interval_s: float = 0.10,
    ) -> GripperContactFeedback:
        """Close until width residual and effort rise stably indicate contact."""
        self._tcp_still_proof = None
        self._check_cancelled()
        if self.gripper is None:
            raise RuntimeError("PiperHardware was created without a gripper")
        minimum_contact_width = (
            float(target_m)
            if minimum_contact_width_m is None
            else float(minimum_contact_width_m)
        )
        if maximum_contact_width_m < minimum_contact_width:
            raise ValueError("maximum contact width may not be below minimum")
        if minimum_contact_width < target_m:
            raise ValueError("minimum contact width may not be below target")
        if effort_baseline_n < 0.0 or effort_delta_min_n <= 0.0:
            raise ValueError("effort baseline/delta must be non-negative/positive")
        if effort_stability_n <= 0.0:
            raise ValueError("effort stability must be positive")
        if effort_over_limit_tolerance_n < 0.0:
            raise ValueError("effort over-limit tolerance may not be negative")
        if required_samples < 2:
            raise ValueError("at least two stable contact samples are required")
        deadline = time.monotonic() + float(timeout_s)
        latest_width = None
        latest_force = None
        contact_widths: list[float] = []
        contact_forces: list[float] = []
        no_contact_widths: list[float] = []
        last_command = float("-inf")
        last_callback = float("-inf")
        while time.monotonic() < deadline:
            self._check_cancelled()
            now = time.monotonic()
            if (
                progress_callback is not None
                and now - last_callback >= float(progress_interval_s)
            ):
                progress_callback()
                last_callback = now
            if now - last_command >= 0.2:
                self.gripper.move_gripper_m(
                    value=float(target_m), force=float(force_n)
                )
                last_command = now
            status = self.gripper.get_gripper_status()
            if status is not None:
                latest_width = float(status.msg.value)
                measured_force = getattr(status.msg, "force", None)
                latest_force = (
                    None
                    if measured_force is None
                    else abs(float(measured_force))
                )
                enabled = bool(status.msg.foc_status.driver_enable_status)
                width_in_contact_range = bool(
                    minimum_contact_width
                    <= latest_width
                    <= float(maximum_contact_width_m)
                )
                effort_delta = (
                    None
                    if latest_force is None
                    else latest_force - float(effort_baseline_n)
                )
                effort_indicates_contact = bool(
                    latest_force is not None
                    and np.isfinite(latest_force)
                    and effort_delta is not None
                    and effort_delta >= float(effort_delta_min_n)
                    and latest_force
                    <= float(force_n) + float(effort_over_limit_tolerance_n)
                )
                if enabled and width_in_contact_range and effort_indicates_contact:
                    contact_widths.append(latest_width)
                    contact_forces.append(float(latest_force))
                    contact_widths = contact_widths[-int(required_samples) :]
                    contact_forces = contact_forces[-int(required_samples) :]
                else:
                    contact_widths.clear()
                    contact_forces.clear()
                if enabled and latest_width < minimum_contact_width:
                    no_contact_widths.append(latest_width)
                    no_contact_widths = no_contact_widths[-int(required_samples) :]
                else:
                    no_contact_widths.clear()
                if len(contact_widths) >= int(required_samples):
                    width_spread = max(contact_widths) - min(contact_widths)
                    effort_spread = max(contact_forces) - min(contact_forces)
                    if (
                        width_spread <= float(stable_delta_m)
                        and effort_spread <= float(effort_stability_n)
                    ):
                        width = float(np.median(contact_widths))
                        measured = float(np.median(contact_forces))
                        self._emit_status(
                            gripper_enabled=True,
                            gripper_width_m=width,
                            gripper_force_n=measured,
                        )
                        return GripperContactFeedback(
                            width_m=width,
                            force_n=measured,
                            width_residual_m=width - float(target_m),
                            effort_delta_n=(
                                measured - float(effort_baseline_n)
                            ),
                        )
                if len(no_contact_widths) >= int(required_samples):
                    width_spread = max(no_contact_widths) - min(no_contact_widths)
                    if width_spread <= float(stable_delta_m):
                        raise RuntimeError(
                            "gripper closed too far to confirm tube contact; "
                            f"latest={latest_width:.6f} m residual="
                            f"{latest_width - float(target_m):.6f} m minimum="
                            f"{minimum_contact_width - float(target_m):.6f} m; "
                            f"reported_effort={latest_force} baseline="
                            f"{float(effort_baseline_n):.3f} limit="
                            f"{float(force_n):.3f}"
                        )
            time.sleep(0.05)
        raise RuntimeError(
            "gripper did not establish stable width-and-effort contact; "
            f"latest_width={latest_width} m reported_effort={latest_force} "
            f"baseline={float(effort_baseline_n):.3f} "
            f"expected_width={minimum_contact_width:.6f}.."
            f"{float(maximum_contact_width_m):.6f} m required_effort_rise="
            f">={float(effort_delta_min_n):.3f} effort_limit="
            f"{float(force_n):.3f}"
        )

    def verify_gripper_holding(
        self,
        target_width_m: float,
        target_force_n: float,
        maximum_width_m: float,
        minimum_width_m: float | None = None,
        timeout_s: float = 2.0,
        required_samples: int = 5,
        stable_delta_m: float = 0.0002,
        effort_baseline_n: float = 0.0,
        effort_delta_min_n: float = 0.05,
        effort_stability_n: float = 0.05,
        effort_over_limit_tolerance_n: float = 0.2,
        regrip_width_delta_m: float = 0.0,
        regrip_delay_s: float = 0.4,
        contact_width_m: float | None = None,
        contact_force_n: float | None = None,
        hold_width_tolerance_m: float = 0.0,
        hold_effort_delta_min_n: float | None = None,
        hold_force_ratio_min: float | None = None,
    ) -> GripperContactFeedback:
        """Maintain the hold command and verify stable contact force after lift.

        A single small, bounded regrip pulse can recover a tube whose force
        feedback drops during the lift.  The normal target width is restored
        on the next command and the same width/force gates still have to pass;
        a failed recovery remains a hard stop.

        When the contact measurement from the preceding close is supplied,
        the post-lift check uses that measurement as a bounded reference.  A
        tube normally unloads some gripper force when it is lifted, so using
        the noisy no-contact threshold again can reject a tube that is still
        held.  The relaxed hold gate remains tied to the confirmed contact
        width and a fraction of the confirmed contact force; it cannot accept
        a fully open gripper or a disabled gripper.
        """
        if self.gripper is None:
            raise RuntimeError("PiperHardware was created without a gripper")
        minimum_width = (
            float(target_width_m)
            if minimum_width_m is None
            else float(minimum_width_m)
        )
        if maximum_width_m < minimum_width:
            raise ValueError("maximum hold width may not be below minimum")
        if minimum_width < target_width_m:
            raise ValueError("minimum hold width may not be below target")
        if effort_baseline_n < 0.0 or effort_delta_min_n <= 0.0:
            raise ValueError("effort baseline/delta must be non-negative/positive")
        if effort_stability_n <= 0.0:
            raise ValueError("effort stability must be positive")
        if effort_over_limit_tolerance_n < 0.0:
            raise ValueError("effort over-limit tolerance may not be negative")
        if contact_width_m is not None:
            contact_width_m = float(contact_width_m)
            if not np.isfinite(contact_width_m) or contact_width_m < minimum_width:
                raise ValueError("contact width must be finite and in hold range")
            if contact_width_m > float(maximum_width_m):
                raise ValueError("contact width may not exceed maximum hold width")
            if float(hold_width_tolerance_m) < 0.0:
                raise ValueError("hold width tolerance may not be negative")
        if contact_force_n is not None:
            contact_force_n = float(contact_force_n)
            if not np.isfinite(contact_force_n) or contact_force_n < 0.0:
                raise ValueError("contact force must be finite and non-negative")
        if hold_effort_delta_min_n is None:
            hold_effort_delta_min_n = float(effort_delta_min_n)
        else:
            hold_effort_delta_min_n = float(hold_effort_delta_min_n)
        if hold_effort_delta_min_n <= 0.0:
            raise ValueError("hold effort delta must be positive")
        if hold_force_ratio_min is not None:
            hold_force_ratio_min = float(hold_force_ratio_min)
            if not 0.0 <= hold_force_ratio_min <= 1.0:
                raise ValueError("hold force ratio must be between 0 and 1")
        hold_maximum_width = float(maximum_width_m)
        if contact_width_m is not None:
            hold_maximum_width = min(
                hold_maximum_width,
                contact_width_m + float(hold_width_tolerance_m),
            )
            hold_maximum_width = max(minimum_width, hold_maximum_width)
        hold_force_floor = float(effort_baseline_n) + float(
            hold_effort_delta_min_n
        )
        if contact_force_n is not None and hold_force_ratio_min is not None:
            hold_force_floor = max(
                hold_force_floor,
                contact_force_n * float(hold_force_ratio_min),
            )
        if not 0.0 <= float(regrip_width_delta_m) <= 0.001:
            raise ValueError("hold regrip width delta must be between 0 and 1 mm")
        if float(regrip_width_delta_m) > 0.0 and not (
            0.0 <= float(regrip_delay_s) <= float(timeout_s)
        ):
            raise ValueError("hold regrip delay must be within the hold timeout")
        if required_samples < 2:
            raise ValueError("at least two stable hold samples are required")
        deadline = time.monotonic() + float(timeout_s)
        widths: list[float] = []
        forces: list[float] = []
        latest_width = None
        latest_force = None
        latest_enabled = False
        last_command = float("-inf")
        hold_started = time.monotonic()
        regrip_sent = False
        while time.monotonic() < deadline:
            self._check_cancelled()
            now = time.monotonic()
            if now - last_command >= 0.2:
                self.gripper.move_gripper_m(
                    value=float(target_width_m), force=float(target_force_n)
                )
                last_command = now
            status = self.gripper.get_gripper_status()
            if status is None:
                widths.clear()
                forces.clear()
                time.sleep(0.05)
                continue
            latest_width = float(status.msg.value)
            measured_force = getattr(status.msg, "force", None)
            latest_force = (
                None
                if measured_force is None
                else abs(float(measured_force))
            )
            latest_enabled = bool(status.msg.foc_status.driver_enable_status)
            width_in_contact_range = bool(
                minimum_width
                <= latest_width
                <= hold_maximum_width
            )
            effort_indicates_contact = bool(
                latest_force is not None
                and np.isfinite(latest_force)
                and latest_force >= hold_force_floor
                and latest_force
                <= float(target_force_n) + float(effort_over_limit_tolerance_n)
            )
            if (
                not regrip_sent
                and float(regrip_width_delta_m) > 0.0
                and now - hold_started >= float(regrip_delay_s)
                and latest_enabled
                and width_in_contact_range
                and not effort_indicates_contact
            ):
                regrip_width = max(
                    0.0, float(target_width_m) - float(regrip_width_delta_m)
                )
                logger.debug("gripper hold force dropped; issuing one bounded regrip "
                    "pulse at %.3f mm" % (regrip_width * 1000.0))
                self.gripper.move_gripper_m(
                    value=regrip_width, force=float(target_force_n)
                )
                regrip_sent = True
                last_command = now
            if (
                latest_enabled
                and width_in_contact_range
                and effort_indicates_contact
            ):
                widths.append(latest_width)
                forces.append(float(latest_force))
                widths = widths[-int(required_samples) :]
                forces = forces[-int(required_samples) :]
            else:
                widths.clear()
                forces.clear()
            if len(widths) >= int(required_samples):
                width_spread = max(widths) - min(widths)
                effort_spread = max(forces) - min(forces)
                if (
                    width_spread <= float(stable_delta_m)
                    and effort_spread <= float(effort_stability_n)
                ):
                    width = float(np.median(widths))
                    measured = float(np.median(forces))
                    self._emit_status(
                        gripper_enabled=True,
                        gripper_width_m=width,
                        gripper_force_n=measured,
                    )
                    return GripperContactFeedback(
                        width_m=width,
                        force_n=measured,
                        width_residual_m=width - float(target_width_m),
                        effort_delta_n=(
                            measured - float(effort_baseline_n)
                        ),
                    )
            time.sleep(0.05)
        raise RuntimeError(
            "gripper feedback no longer confirms stable tube contact after "
            f"lift; latest_width={latest_width} m reported_effort="
            f"{latest_force} baseline={float(effort_baseline_n):.3f} "
            f"enabled={latest_enabled} expected_width={minimum_width:.6f}.."
            f"{hold_maximum_width:.6f} m required_effort_rise="
            f">={hold_force_floor - float(effort_baseline_n):.3f} effort_limit="
            f"{float(target_force_n):.3f}"
        )

    def disconnect(self) -> None:
        """Disconnect CAN feedback and command workers."""
        if self.connected:
            self.robot.disconnect()
            self.connected = False
        self._emit_status(
            connected=False, arm_enabled=False, gripper_enabled=False
        )

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        self.disconnect()
