#!/usr/bin/env python3
"""Recover and verify a physically closed Piper X AGX gripper with pyAgxArm."""

from __future__ import annotations

import argparse
import math
import sys
import time

from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config


FAULT_FIELDS = (
    "voltage_too_low",
    "motor_overheating",
    "driver_overcurrent",
    "driver_overheating",
    "sensor_status",
    "driver_error_status",
)


def status_line(status) -> str:
    """Format the safety-relevant gripper feedback fields."""
    foc = status.msg.foc_status
    faults = [name for name in FAULT_FIELDS if bool(getattr(foc, name))]
    return (
        f"width={float(status.msg.value):.6f} m, "
        f"enabled={bool(foc.driver_enable_status)}, "
        f"homing={bool(foc.homing_status)}, "
        f"faults={faults or 'none'}"
    )


def wait_gripper_status(gripper, timeout: float):
    """Wait for fresh gripper feedback from the official SDK."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = gripper.get_gripper_status()
        if status is not None:
            return status
        time.sleep(0.05)
    return None


def joint_positions(robot):
    """Return the latest six joint positions, if complete and finite."""
    joints = robot.get_joint_angles()
    positions = None if joints is None else list(joints.msg)
    if (
        positions is None
        or len(positions) != 6
        or not all(math.isfinite(float(value)) for value in positions)
    ):
        return None
    return [float(value) for value in positions]


def move_arm_home(robot, tolerance: float, timeout: float = 60.0) -> bool:
    """Move all joints to zero at five-percent speed and verify stability."""
    enable_deadline = time.monotonic() + 5.0
    while time.monotonic() < enable_deadline:
        if robot.enable():
            break
        time.sleep(0.1)
    else:
        print("FAIL: Piper X arm enable timed out", file=sys.stderr)
        return False

    robot.set_speed_percent(5)
    stable_since = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        robot.move_j([0.0] * 6)
        time.sleep(0.1)
        positions = joint_positions(robot)
        if positions is None:
            stable_since = None
            continue
        maximum = max(abs(value) for value in positions)
        print(f"Homing arm: max_abs_position={maximum:.6f} rad")
        if maximum <= tolerance:
            now = time.monotonic()
            stable_since = now if stable_since is None else stable_since
            if now - stable_since >= 0.5:
                robot.set_speed_percent(50)
                return True
        else:
            stable_since = None
    robot.set_speed_percent(50)
    print("FAIL: arm did not reach stable zero home", file=sys.stderr)
    return False


def failure(status, closed_tolerance: float) -> str | None:
    """Return a pre-calibration feedback failure, if present."""
    if status is None:
        return "gripper feedback is unavailable"
    foc = status.msg.foc_status
    faults = [name for name in FAULT_FIELDS if bool(getattr(foc, name))]
    if faults:
        return "gripper reports faults: " + ", ".join(faults)
    width = float(status.msg.value)
    if not math.isfinite(width) or abs(width) > closed_tolerance:
        return f"gripper feedback is not near closed: width={width:.6f} m"
    return None


def main() -> int:
    """Run the official disable, calibrate, enable, and width-test sequence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-physically-closed", action="store_true")
    parser.add_argument(
        "--home-first",
        action="store_true",
        help="command the six arm joints to zero at five-percent speed",
    )
    parser.add_argument("--target", type=float, default=0.03)
    parser.add_argument("--home-tolerance", type=float, default=0.03)
    parser.add_argument("--closed-tolerance", type=float, default=0.01)
    parser.add_argument("--target-tolerance", type=float, default=0.004)
    arguments = parser.parse_args()

    if not arguments.confirm_physically_closed:
        print(
            "REFUSED: physically closed confirmation is required",
            file=sys.stderr,
        )
        return 2
    if not 0.0 < arguments.target <= 0.07:
        print("REFUSED: target must be in (0.0, 0.07] m", file=sys.stderr)
        return 2

    config = create_agx_arm_config(
        robot=ArmModel.PIPER_X,
        firmeware_version=PiperFW.V189,
        interface="socketcan",
        channel="can0",
    )
    robot = AgxArmFactory.create_arm(config)
    robot.connect()
    try:
        gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        status = wait_gripper_status(gripper, 3.0)
        reason = failure(status, arguments.closed_tolerance)
        if reason is not None:
            print(f"REFUSED: {reason}", file=sys.stderr)
            return 2

        positions = joint_positions(robot)
        at_home = (
            positions is not None
            and max(abs(value) for value in positions)
            <= arguments.home_tolerance
        )
        if not at_home and arguments.home_first:
            print("Six-axis home motion explicitly requested")
            if not move_arm_home(robot, arguments.home_tolerance):
                return 1
            positions = joint_positions(robot)
            at_home = (
                positions is not None
                and max(abs(value) for value in positions)
                <= arguments.home_tolerance
            )
        if not at_home:
            detail = "unavailable" if positions is None else repr(positions)
            print(
                "REFUSED: six arm joints are not verified at zero home: "
                f"positions={detail}; rerun with --home-first only after "
                "clearing the full workspace and confirming emergency-stop "
                "access",
                file=sys.stderr,
            )
            return 2

        print("Initial:", status_line(status))
        print("Disabling gripper and settling for 1.5 seconds")
        gripper.disable_gripper()
        time.sleep(1.5)
        status = wait_gripper_status(gripper, 1.0)
        reason = failure(status, arguments.closed_tolerance)
        if reason is not None:
            print(f"FAIL: {reason}", file=sys.stderr)
            return 1
        if status.msg.foc_status.driver_enable_status:
            print("FAIL: gripper did not become disabled", file=sys.stderr)
            return 1

        print("Setting the physically closed position as zero")
        if not gripper.calibrate_gripper(timeout=3.0):
            print(
                "FAIL: zero-calibration ACK was not received",
                file=sys.stderr,
            )
            return 1

        enable_deadline = time.monotonic() + 5.0
        while time.monotonic() < enable_deadline and not robot.enable():
            time.sleep(0.1)

        stable_since = None
        latest = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            gripper.move_gripper_m(value=0.0, force=1.0)
            time.sleep(0.1)
            latest = gripper.get_gripper_status()
            if latest is None:
                stable_since = None
                continue
            foc = latest.msg.foc_status
            valid = (
                bool(foc.driver_enable_status)
                and bool(foc.homing_status)
                and failure(latest, arguments.closed_tolerance) is None
            )
            if valid:
                now = time.monotonic()
                stable_since = now if stable_since is None else stable_since
                if now - stable_since >= 0.5:
                    break
            else:
                stable_since = None
        else:
            detail = "no feedback" if latest is None else status_line(latest)
            print(
                f"FAIL: calibrated zero was not verified: {detail}",
                file=sys.stderr,
            )
            return 1

        print("Calibrated zero verified:", status_line(latest))
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            gripper.move_gripper_m(value=arguments.target, force=1.0)
            time.sleep(0.1)
            latest = gripper.get_gripper_status()
            if latest is None:
                continue
            foc = latest.msg.foc_status
            if (
                bool(foc.driver_enable_status)
                and bool(foc.homing_status)
                and not any(bool(getattr(foc, name)) for name in FAULT_FIELDS)
                and abs(float(latest.msg.value) - arguments.target)
                <= arguments.target_tolerance
            ):
                print("PASS:", status_line(latest))
                return 0

        detail = "no feedback" if latest is None else status_line(latest)
        print(f"FAIL: target was not reached: {detail}", file=sys.stderr)
        return 1
    finally:
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
