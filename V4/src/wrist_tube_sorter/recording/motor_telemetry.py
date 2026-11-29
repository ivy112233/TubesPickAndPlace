"""Motor telemetry contract for the installed Piper/AGX feedback protocol."""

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
