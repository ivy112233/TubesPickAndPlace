"""Motor telemetry contract for the installed Piper/AGX feedback protocol."""

import math
import time


MOTOR_FIELDS = [f"joint{i}_{key}" for i in range(1, 7) for key in (
    "source_unix_s", "new_feedback", "motor_position_rad", "current_a",
    "torque_nm", "velocity_rad_s")]
GRIPPER_MOTOR_FIELDS = [f"gripper_motor_{key}" for key in (
    "position_rad", "velocity_rad_s", "current_a", "torque_nm")]
GRIPPER_MOTOR_FIELDS += ["gripper_motor_feedback_available"]

MOTOR_TELEMETRY_CONTRACT = {
    "version": 1,
    "motor_order": [f"joint{i}" for i in range(1, 7)] + ["gripper"],
    "joint_motor_feedback": "SDK get_motor_states(1..6); rad, rad/s, A, Nm",
    "joint_position_distinction": "motor_position_rad is high-speed motor feedback; "
        "joint_position_rad is separate joint-angle feedback",
    "torque_meaning": "SDK current-based estimate, not an external force sensor",
    "gripper_motor_feedback_available": False,
    "gripper_motor_unavailable_reason": "Installed AGX gripper feedback (CAN 0x2A8) "
        "exposes width/angle, force and status only; no raw motor position, "
        "velocity, current or torque. Requires manufacturer firmware/protocol support.",
    "missing_values": "JSON null / CSV empty; never zero-filled or inferred from gripping force",
    "gripper_available_feedback": {"gripper_width_m": "m", "gripper_force_n": "N"},
}


def unavailable_gripper_motor() -> dict:
    """Keep unsupported motor quantities explicit rather than fabricating values."""
    return {**dict.fromkeys(GRIPPER_MOTOR_FIELDS, None),
            "gripper_motor_feedback_available": False}


GRIPPER_STATUS_FLAGS = {
    "gripper_enabled": "driver_enable_status",
    "gripper_homed": "homing_status",
    "gripper_voltage_too_low": "voltage_too_low",
    "gripper_motor_overheating": "motor_overheating",
    "gripper_driver_overcurrent": "driver_overcurrent",
    "gripper_driver_overheating": "driver_overheating",
    "gripper_sensor_status": "sensor_status",
    "gripper_driver_error_status": "driver_error_status",
}
GRIPPER_STATUS_FIELDS = ["gripper_status_code", *GRIPPER_STATUS_FLAGS]


def gripper_status_fields(value: dict | None) -> dict:
    """Flatten measured status; missing feedback stays unknown, not healthy."""
    value = value or {}
    flags = value.get("foc_status") or {}
    result = {"gripper_status_code": value.get("status_code", value.get("_status_code"))}
    result.update({column: None if flags.get(name) is None else int(flags[name])
                   for column, name in GRIPPER_STATUS_FLAGS.items()})
    return result


class InsertionTelemetry:
    """Read the existing SDK cache once per insertion sample, without waits or commands."""

    def __init__(self, robot):
        self.robot = robot
        self.previous = {}
        self.summary = dict(path="pick_evidence/feedback.jsonl", field="motion",
                            axis_order=MOTOR_TELEMETRY_CONTRACT["motor_order"][:6],
                            torque_meaning=MOTOR_TELEMETRY_CONTRACT["torque_meaning"],
                            samples=0, incomplete_samples=0)

    @staticmethod
    def _value(msg, name, convert=float):
        try:
            value = convert(getattr(msg, name))
            return value if math.isfinite(value) else None
        except (AttributeError, TypeError, ValueError, OverflowError):
            return None

    def _read(self, index, now, errors):
        key = f"joint{index}" if index else "status"
        try:
            packet = self.robot.get_motor_states(index) if index else self.robot.get_arm_status()
            msg = packet.msg
        except Exception as exc:
            # Diagnostic reads are independent of the existing driver and feedback guards.
            errors[key] = type(exc).__name__
            return None, None, False, False
        stamp = self._value(packet, "timestamp")
        last = self.previous.get(key)
        fresh = stamp is not None and -.02 <= now - stamp <= .25 and (last is None or stamp >= last)
        advanced = fresh and (last is None or stamp > last)
        if advanced:
            self.previous[key] = stamp
        return msg, stamp, fresh, advanced

    def sample(self) -> dict:
        """Preserve raw status codes and the individual clocks of all six motors."""
        now = time.time()
        errors = {}
        status, stamp, fresh, advanced = self._read(0, now, errors)
        row = dict(host_unix_s=now, status_source_s=stamp, status_fresh=fresh, status_advanced=advanced)
        for name in ("motion_status", "arm_status", "err_code"):
            row[name] = self._value(status, name, int)
        motors = [self._read(i, now, errors) for i in range(1, 7)]
        row["motor_source_s"] = [m[1] for m in motors]
        row["motor_fresh"] = [m[2] for m in motors]
        row["motor_advanced"] = [m[3] for m in motors]
        for field, name in (("current_a", "current"), ("estimated_torque_nm", "torque"),
                            ("motor_velocity_rad_s", "velocity"), ("motor_position_rad", "position")):
            row[field] = [self._value(m[0], name) for m in motors]
        if errors:
            row["read_errors"] = errors
        row["complete"] = (fresh and all(row["motor_fresh"])
                           and all(row[k] is not None for k in ("motion_status", "arm_status", "err_code"))
                           and all(None not in row[k] for k in ("current_a", "estimated_torque_nm",
                                                                 "motor_velocity_rad_s")))
        self.summary["samples"] += 1
        self.summary["incomplete_samples"] += int(not row["complete"])
        return row
