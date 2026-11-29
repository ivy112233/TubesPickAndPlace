"""Single-image placement control with command-space response and budgets."""

from dataclasses import dataclass, field
import time

import numpy as np

from .piper_hardware import XYMotionRejectedError


ROW_TOLERANCE_PX = 1.5
COLUMN_TOLERANCE_PX = 3.0


@dataclass
class PixelStagnation:
    """Track weak image response without comparing commanded/actual motion."""

    direction: float = 0.0
    weak_steps: int = 0
    next_step_m: float = 0.0
    capped_weak_steps: int = 0

    def clear(self):
        """Forget the step boost after response, reversal or alignment."""
        self.direction = 0.0
        self.weak_steps = 0
        self.next_step_m = 0.0
        self.capped_weak_steps = 0


@dataclass
class AxisSession:
    """Keep response and consumed budgets through final-check corrections."""

    response: float | None = None
    probe_sent: bool = False
    steps: int = 0
    travel_m: float = 0.0
    started_at: float | None = None
    origin_xy: np.ndarray | None = None
    history: list[dict] = field(default_factory=list)
    stagnation: PixelStagnation = field(default_factory=PixelStagnation)


def align_pixel_axis(
    hardware, capture, error_of, locked_tcp, base_axis, settings, *,
    tolerance_px, name, session=None, after_command=None, direction_of=None,
    stationary_acceptance=None,
):
    """Capture, command from actual XY, and repeat until pixel error passes.

    TCP feedback supplies target origins and the workspace envelope. An
    optional axis callback waits for stationarity before the next capture.
    Small-step policy holds near tolerance and permits one feedback-rejected
    command to retry in its original direction. Legacy pixel compensation
    is disabled when this policy is enabled. An optional stationary acceptance
    callback records slot clearance and resumes small corrections after
    a stable near measurement, without relaxing the pixel threshold.
    It consumes the same budgets and never commands a return or extra probe.
    When direction_of is supplied, the camera/base-frame contract fixes the
    command sign; measured responses determine only its magnitude.
    """
    session = AxisSession() if session is None else session
    maximum_step = float(settings["maximum_step_m"])
    maximum_travel = float(settings["maximum_total_correction_m"])
    maximum_steps = int(settings["maximum_steps"])
    timeout = float(settings.get("time_budget_s", 60.0))
    probe = float(settings["probe_m"])
    nominal = float(settings.get("nominal_response_px_per_m", -2500.0))
    damping = float(settings.get("response_damping", 1.0))
    if (not np.isfinite([maximum_step, maximum_travel, timeout, probe,
                         nominal, damping]).all()
            or not 0 < abs(probe) <= maximum_step <= maximum_travel
            or maximum_steps < 1 or timeout <= 0
            or abs(nominal) < 100 or not .35 <= damping <= 1):
        raise ValueError(f"{name} continuous servo limits are invalid")
    compensation = settings.get("pixel_stagnation_compensation") or {}
    small_steps = settings.get("small_step_policy") or {}
    use_small_steps = bool(small_steps.get("enabled", False))
    minimum_step = float(small_steps.get("minimum_step_m", .0012))
    retry_step = float(small_steps.get("retry_step_m", .0015))
    near_tolerance = float(small_steps.get("near_tolerance_px", tolerance_px + 1.))
    maximum_rechecks = int(small_steps.get("maximum_stationary_rechecks", 3))
    if use_small_steps and (
        not np.isfinite([minimum_step, retry_step, near_tolerance]).all()
        or not 0 < minimum_step < retry_step <= maximum_step
        or near_tolerance < tolerance_px or maximum_rechecks < 1
        or after_command is None
    ):
        raise ValueError(f"{name} small-step limits/wait callback are invalid")
    if stationary_acceptance is not None and not use_small_steps:
        raise ValueError(f"{name} stationary acceptance requires the small-step wait policy")
    compensate = bool(compensation.get("enabled", False)) and not use_small_steps
    weak_threshold = float(compensation.get("weak_change_px", .4))
    response_threshold = float(compensation.get("effective_change_px", .5))
    increment = float(compensation.get("step_increment_m", .0002))
    required_weak = int(compensation.get("consecutive_steps", 2))
    required_capped = int(compensation.get("maximum_step_no_response_steps", 2))
    if compensate and (
        not np.isfinite([weak_threshold, response_threshold, increment]).all()
        or not 0 < weak_threshold < response_threshold
        or not 0 < increment <= maximum_step
        or required_weak < 2 or required_capped < 2
    ):
        raise ValueError(f"{name} pixel-stagnation limits are invalid")
    stagnation = session.stagnation
    axis = np.asarray(base_axis, dtype=float).copy()
    locked = np.asarray(locked_tcp, dtype=float)
    if (axis.shape != (2,) or not np.isfinite(axis).all()
            or np.linalg.norm(axis) < 1e-6
            or locked.shape != (6,) or not np.isfinite(locked).all()):
        raise ValueError(f"{name} axis/locked TCP is invalid")
    axis /= np.linalg.norm(axis)
    if session.started_at is None:
        session.started_at = time.monotonic()
        session.origin_xy = locked[:2].copy()
    if session.response is None:
        supplied = settings.get("_precomputed_derivative")
        if supplied is not None and np.isfinite(float(supplied)):
            if 100 <= abs(float(supplied)) <= 20000:
                session.response = float(supplied)

    def check_budget():
        if time.monotonic() - session.started_at >= timeout:
            raise RuntimeError(f"{name} placement servo time budget exceeded")

    check_budget()
    image, observation = capture("INITIAL")
    stationary_rechecks = 0
    stationary_observations = []
    stationary_rejection = False
    retry_direction = None
    while True:
        check_budget()
        error = float(error_of(observation))
        if not np.isfinite(error):
            raise RuntimeError(f"{name} pixel error is invalid")
        current = hardware.snapshot().tcp_pose.copy()
        check_budget()
        if current.shape != (6,) or not np.isfinite(current).all():
            raise RuntimeError(f"{name} TCP feedback is invalid")
        if np.linalg.norm(current[:2] - session.origin_xy) > maximum_travel:
            raise RuntimeError(f"{name} correction exceeded its local safety limit")
        if abs(error) <= tolerance_px and stationary_acceptance is None:
            stagnation.clear()
            return current, image, observation, session
        near_correction = False
        if use_small_steps and abs(error) <= near_tolerance:
            stationary_rejection |= retry_direction is not None
            retry_direction = None
            decision = None
            if stationary_acceptance is not None:
                stationary_observations.append(observation)
                decision = stationary_acceptance(stationary_observations)
                session.history.append(dict(
                    phase="stationary_clearance", error_px=error,
                    actual_tcp=current.tolist(), command_m=0.0,
                    acceptance=decision,
                ))
                action = decision["action"]
                if action == "accept":
                    if abs(error) > tolerance_px:
                        raise RuntimeError(f"{name} clearance cannot bypass pixel tolerance")
                    stagnation.clear()
                    return current, image, observation, session
                if action == "stop":
                    raise RuntimeError(f"{name} {decision['reason']}; last error={error:.2f}px")
                if action == "correct":
                    if stationary_rejection:
                        raise RuntimeError(f"{name} near-tolerance correction was not executed; "
                                           "enlarged retry is unsafe near tolerance")
                    # The stable near error now has a decision, rather than
                    # consuming all remaining attempts as stationary holds.
                    near_correction = True
                    stationary_observations.clear()
            if not near_correction:
                if stationary_rechecks >= maximum_rechecks:
                    reason = (decision["reason"] if decision is not None else
                              f"remains near tolerance after {maximum_rechecks} stationary rechecks")
                    raise RuntimeError(f"{name} {reason}; last error={error:.2f}px")
                stationary_rechecks += 1
                print(f"{name} near tolerance ({error:.2f}px): holding for "
                      f"stationary recheck {stationary_rechecks}/{maximum_rechecks}", flush=True)
                record = dict(phase="stationary_recheck", error_px=error,
                              actual_tcp=current.tolist(), command_m=0.0)
                session.history.append(record)
                remaining_s = timeout - (time.monotonic() - session.started_at)
                record["settled_at_monotonic_s"] = float(after_command(remaining_s))
                check_budget()
                image, observation = capture(f"VERIFY {stationary_rechecks}")
                record["next_error_px"] = float(error_of(observation))
                continue
        stationary_rechecks = 0
        stationary_observations.clear()
        stationary_rejection = False
        if session.steps >= maximum_steps:
            raise RuntimeError(
                f"{name} placement servo exceeded {maximum_steps} motion steps; "
                f"last error={error:.2f}px"
            )
        probing = session.response is None and not session.probe_sent and not near_correction
        response = nominal if session.response is None else session.response
        command = (
            np.copysign(abs(probe), -error / response) if probing
            else np.clip(-error / response * damping, -maximum_step, maximum_step)
        )
        if direction_of is not None:
            camera_direction = float(direction_of(observation))
            if camera_direction not in (-1., 1.):
                raise RuntimeError(f"{name} image correction direction is invalid")
            command = np.copysign(abs(command), camera_direction)
        direction = float(np.sign(command))
        calculated_command = float(command)
        retrying = retry_direction is not None
        if retrying:
            if direction != retry_direction:
                raise RuntimeError(f"{name} rejected command changed visual direction; retry stopped")
            command = retry_direction * retry_step
            probing = False
        elif near_correction:
            command = direction * minimum_step
        elif use_small_steps and abs(command) < minimum_step:
            command = direction * minimum_step
        if compensate and stagnation.direction not in (0., direction):
            stagnation.clear()
        compensation_used = compensate and stagnation.next_step_m > 0 and not probing
        if compensation_used:
            command = direction * min(
                maximum_step, max(abs(command), stagnation.next_step_m)
            )
        if (session.travel_m + abs(command) > maximum_travel
                or np.linalg.norm(current[:2] - session.origin_xy)
                + abs(command) > maximum_travel):
            raise RuntimeError(f"{name} correction exceeded its local safety limit")
        target = current.copy()
        target[:2] += axis * command
        target[2:] = locked[2:]
        check_budget()
        hardware.command_tcp_target_nowait(target)
        record = {
            "phase": "probe" if probing else "correction",
            "error_px": error,
            "actual_tcp": current.tolist(),
            "next_target_tcp": target.tolist(),
            "command_m": float(command),
            "pixel_compensation_used": bool(compensation_used),
            "calculated_command_m": calculated_command,
            "minimum_step_used": bool(use_small_steps and not retrying
                                      and abs(calculated_command) < minimum_step),
            "rejection_retry_used": retrying,
            "near_tolerance_correction": near_correction,
        }
        session.history.append(record)
        session.steps += 1
        session.travel_m += abs(float(command))
        session.probe_sent |= probing
        if after_command is not None:
            waiting_started = time.monotonic()
            remaining_s = timeout - (waiting_started - session.started_at)
            check_budget()
            try:
                settled_at = (
                    after_command(remaining_s, current, target)
                    if use_small_steps else after_command(remaining_s)
                )
            except XYMotionRejectedError as rejected:
                if not use_small_steps:
                    raise
                record.update(motion_rejected=True, actual_tcp_after=rejected.latest.tolist(),
                              step_wait_duration_s=time.monotonic() - waiting_started)
                check_budget()
                if retrying or abs(command) >= retry_step - 1e-12:
                    raise RuntimeError(
                        f"{name} command produced no motion; single enlarged retry exhausted "
                        f"or unavailable at {abs(command) * 1000:.3f}mm"
                    ) from rejected
                retry_direction = direction
                print(f"{name} command not executed: reobserve before one "
                      f"{retry_step * 1000:.3f}mm retry", flush=True)
                # Reobserve before authorizing a retry; near-tolerance images
                # hold instead. Rejected steps cannot calibrate image response.
                image, observation = capture(f"REJECTED {session.steps}")
                record["next_error_px"] = float(error_of(observation))
                continue
            record["settled_at_monotonic_s"] = float(settled_at)
            record["step_wait_duration_s"] = time.monotonic() - waiting_started
            print(
                f"{name} settled after {record['step_wait_duration_s']:.2f}s",
                flush=True,
            )
            check_budget()
        retry_direction = None
        record["actual_tcp_after"] = hardware.snapshot().tcp_pose.tolist()
        image, observation = capture(
            f"PROBE {session.steps}" if probing else f"ALIGN {session.steps}"
        )
        check_budget()
        next_error = float(error_of(observation))
        if not np.isfinite(next_error):
            raise RuntimeError(f"{name} pixel error is invalid")
        change = next_error - error
        measured = change / command
        # Only command step and fresh image change update the response.
        if (abs(change) >= .5 and np.isfinite(measured)
                and 100 <= abs(measured) <= 20000):
            session.response = float(measured)
        elif session.response is None:
            session.response = nominal
        capped_failure = False
        if compensate:
            if (abs(next_error) <= tolerance_px
                    or np.sign(next_error) != np.sign(error)
                    or abs(change) >= response_threshold):
                stagnation.clear()
            else:
                at_cap = compensation_used and abs(command) >= maximum_step - 1e-12
                stagnation.capped_weak_steps = (
                    stagnation.capped_weak_steps + 1 if at_cap else 0
                )
                if abs(change) < weak_threshold:
                    stagnation.weak_steps = (
                        stagnation.weak_steps + 1
                        if stagnation.direction == direction else 1
                    )
                    if stagnation.weak_steps >= required_weak:
                        stagnation.next_step_m = min(
                            maximum_step, abs(command) + increment
                        )
                else:
                    # An intermediate change cannot extend the weak streak
                    # or grow the step, but it is still ineffective at cap.
                    stagnation.weak_steps = 0
                stagnation.direction = direction
                capped_failure = stagnation.capped_weak_steps >= required_capped
            record.update(
                pixel_change_px=change,
                pixel_stagnation_steps=stagnation.weak_steps,
                next_compensation_step_m=stagnation.next_step_m,
                capped_no_response_steps=stagnation.capped_weak_steps,
            )
        record["next_error_px"] = next_error
        record["response_px_per_command_m"] = session.response
        print(
            f"{name} step={session.steps} error={error_of(observation):.2f}px "
            f"command={command * 1000:.3f}mm response={session.response:.1f}px/m",
            flush=True,
        )
        if capped_failure:
            raise RuntimeError(
                f"{name} bounded pixel compensation has no effective response "
                f"at {maximum_step * 1000:.3f}mm for {required_capped} steps; "
                f"last error={next_error:.2f}px"
            )
        if compensate and stagnation.next_step_m > 0:
            print(
                f"{name} pixel stagnation: next bounded step "
                f"{stagnation.next_step_m * 1000:.3f}mm",
                flush=True,
            )
