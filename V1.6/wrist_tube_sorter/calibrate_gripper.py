"""Interactively calibrate the AGX gripper closed-position zero."""

from __future__ import annotations

import argparse
import time


def build_parser() -> argparse.ArgumentParser:
    """Build the one-time gripper calibration command-line interface."""
    parser = argparse.ArgumentParser(
        description=(
            "Set the AGX gripper maximum range, then record the manually "
            "closed position as zero. This does not calibrate arm joints."
        )
    )
    parser.add_argument("--can-port", default="can0")
    parser.add_argument(
        "--max-range-m",
        type=float,
        choices=(0.07, 0.1),
        default=0.07,
    )
    parser.add_argument("--force-n", type=float, default=1.0)
    parser.add_argument(
        "--verify-open-only",
        action="store_true",
        help="skip zero calibration and only enable/open the gripper",
    )
    return parser


def _enable_arm_for_gripper(robot, timeout_s: float = 5.0) -> None:
    """Enable Piper so the controller accepts gripper motion commands."""
    print("Enabling Piper for gripper motion...", flush=True)
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if robot.enable():
            robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.P)
            return
        time.sleep(0.1)
    raise RuntimeError("Piper enable timed out before gripper verification")


def _open_and_verify(gripper, target_m: float, force_n: float) -> float:
    """Repeatedly command open and verify fresh enabled feedback."""
    deadline = time.monotonic() + 8.0
    latest_width = None
    latest_enabled = False
    while time.monotonic() < deadline:
        gripper.move_gripper_m(value=float(target_m), force=float(force_n))
        time.sleep(0.2)
        status = gripper.get_gripper_status()
        if status is None:
            continue
        latest_width = float(status.msg.value)
        latest_enabled = bool(status.msg.foc_status.driver_enable_status)
        if latest_enabled and latest_width >= 0.85 * float(target_m):
            return latest_width
    raise RuntimeError(
        "gripper did not open after controller enable; "
        f"latest_width={latest_width}, driver_enabled={latest_enabled}"
    )


def main() -> int:
    """Run an explicitly confirmed gripper-only zero calibration."""
    arguments = build_parser().parse_args()
    try:
        from pyAgxArm import (
            AgxArmFactory,
            ArmModel,
            PiperFW,
            create_agx_arm_config,
        )
    except ImportError as error:
        raise RuntimeError("Python cannot import pyAgxArm") from error

    config = create_agx_arm_config(
        robot=ArmModel.PIPER_X,
        firmeware_version=PiperFW.V189,
        interface="socketcan",
        channel=str(arguments.can_port),
    )
    robot = AgxArmFactory.create_arm(config)
    robot.connect()
    gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    try:
        time.sleep(1.0)
        if not arguments.verify_open_only:
            print("Disabling gripper...", flush=True)
            for _ in range(20):
                if gripper.disable_gripper():
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("failed to disable gripper")

            print(
                "Setting gripper maximum range to "
                f"{arguments.max_range_m:.3f} m...",
                flush=True,
            )
            configured = gripper.set_gripper_teaching_pendant_param(
                teaching_range_per=100,
                max_range_config=float(arguments.max_range_m),
                teaching_friction=1,
                timeout=2.0,
            )
            if not configured:
                raise RuntimeError("failed to set gripper maximum range")

            try:
                response = input(
                    "Remove any tube, manually squeeze the gripper COMPLETELY "
                    "CLOSED, then type CALIBRATE and press Enter: "
                )
            except EOFError as error:
                raise RuntimeError(
                    "interactive terminal input is unavailable; run this module "
                    "directly instead of through a shell heredoc"
                ) from error
            if response.strip() != "CALIBRATE":
                print(
                    "Calibration cancelled; gripper zero was not changed.",
                    flush=True,
                )
                return 1

            if not gripper.calibrate_gripper(timeout=2.0):
                raise RuntimeError("gripper zero calibration failed")
            time.sleep(0.5)
            print("Calibration ACK received.", flush=True)
        else:
            print("Skipping zero calibration; verifying open motion only.", flush=True)

        _enable_arm_for_gripper(robot)
        print("Opening gripper for verification...", flush=True)
        width = _open_and_verify(
            gripper,
            float(arguments.max_range_m),
            float(arguments.force_n),
        )
        print(f"Final gripper feedback: {width:.6f} m", flush=True)
        print("Gripper open verification PASS", flush=True)
        return 0
    finally:
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
