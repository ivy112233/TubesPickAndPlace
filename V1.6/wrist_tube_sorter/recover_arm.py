"""Explicitly recover a latched Piper controller and restore joint hold."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from .configuration import DEFAULT_CONFIG, load_config
from .piper_hardware import PiperHardware


CONFIRMATION = "RECOVER"


def build_parser() -> argparse.ArgumentParser:
    """Build the controller-recovery command-line interface."""
    parser = argparse.ArgumentParser(
        description=(
            "Explicitly reset a latched Piper motion controller and restore "
            "joint holding torque without commanding a target pose."
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--feedback-timeout",
        type=float,
        default=5.0,
        help="seconds to wait for fresh joint/motor feedback before aborting",
    )
    return parser


def run_recovery(
    config_path: str,
    *,
    feedback_timeout_s: float = 5.0,
    input_fn: Callable[[str], str] = input,
    hardware_factory: Callable[..., PiperHardware] = PiperHardware,
) -> int:
    """Run recovery only after an exact, interactive operator confirmation."""
    config = load_config(config_path)
    arm = config["arm"]
    prompt = (
        "WARNING: reset may briefly remove holding torque. Physically support "
        "the arm, clear the workspace, release the physical emergency stop, "
        f"then type {CONFIRMATION}: "
    )
    try:
        response = input_fn(prompt)
    except EOFError as error:
        raise RuntimeError(
            "interactive confirmation is unavailable; run this command in a "
            "terminal"
        ) from error
    if response.strip() != CONFIRMATION:
        print("Recovery cancelled; controller reset was not sent.", flush=True)
        return 1

    hardware = hardware_factory(
        channel=str(arm["channel"]),
        with_gripper=False,
    )
    try:
        hardware.connect()
        hardware.recover_controller_hold(
            timeout_s=float(arm.get("joint_timeout_s", 10.0)),
            feedback_timeout_s=float(feedback_timeout_s),
        )
    finally:
        hardware.disconnect()
    return 0


def main() -> int:
    """CLI entry point for explicitly confirmed controller recovery."""
    arguments = build_parser().parse_args()
    return run_recovery(
        arguments.config,
        feedback_timeout_s=arguments.feedback_timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
