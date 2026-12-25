"""Read-only evidence for insertion feedback interruptions; never reconnect CAN."""

import math
from pathlib import Path
import threading
import time


def capture(devices):
    """Capture source ages, SDK errors and Linux CAN counters before disconnect."""
    now, monotonic = time.time(), time.monotonic()
    result = {"host_unix_s": now, "host_monotonic_s": monotonic, "sources": {}}
    arm = getattr(devices, "arm", None)
    if arm is None:
        return dict(result, unavailable="arm not opened")
    driver, guard = arm.driver, getattr(devices, "guard", None)
    robot = driver.robot
    result["watchdog_timeout_s"] = getattr(guard, "stale_s", None)
    getters = {"tcp": robot.get_tcp_pose, "joints": robot.get_joint_angles,
               "status": robot.get_arm_status,
               "gripper": driver.gripper.get_gripper_status}
    for index in range(1, 7):
        getters[f"driver-{index}"] = lambda i=index: robot.get_driver_states(i)
        getters[f"motor-{index}"] = lambda i=index: robot.get_motor_states(i)
    for name, getter in getters.items():
        try:
            message = getter()
            stamp = float(message.timestamp)
            age = now-stamp
            if not math.isfinite(age):
                raise ValueError("non-finite source timestamp")
            previous = getattr(guard, "fresh_at", {}).get(name)
            hz = getattr(message, "hz", None)
            result["sources"][name] = {
                "source_unix_s": stamp, "age_s": age,
                "received_hz": float(hz) if hz is not None and math.isfinite(float(hz)) else None,
                "watchdog_last_advance_age_s": None if previous is None else monotonic-previous,
                "stale": age >= (getattr(guard, "stale_s", None) or .25)}
        except Exception as error:
            result["sources"][name] = {"error": f"{type(error).__name__}: {error}"}
    for name in ("has_comm_error", "get_comm_error"):
        try:
            function = getattr(robot, name, None)
            value = function() if callable(function) else "unavailable"
            result[name] = value if isinstance(value, (bool, type(None))) else str(value)
        except Exception as error:
            result[name] = str(error)
    result["stale_sources"] = [k for k, v in result["sources"].items() if v.get("stale")]
    result["threads"] = [{"name": t.name, "alive": t.is_alive()} for t in threading.enumerate()]
    transport = getattr(driver, "can_transport", {})
    channel = transport.get("channel", devices.config["arm"]["channel"])
    result["can_channel"] = channel
    base = Path("/sys/class/net") / channel
    try:
        result["can_operstate"] = (base / "operstate").read_text().strip()
    except OSError:
        result["can_operstate"] = None
    result["can_counters"] = {}
    for name in ("rx_packets", "tx_packets", "rx_errors", "tx_errors", "rx_dropped", "tx_dropped"):
        try:
            result["can_counters"][name] = int((base / "statistics" / name).read_text())
        except (OSError, ValueError):
            result["can_counters"][name] = None
    return result
