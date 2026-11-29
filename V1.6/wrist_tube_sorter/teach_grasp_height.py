"""Measure one rack's fixed vertical pregrasp-to-grasp distance."""

from __future__ import annotations

import argparse

from .cli_arguments import slot_name
from .configuration import DEFAULT_CONFIG, load_config, save_fixed_descent
from .piper_hardware import PiperHardware
from .rack_teaching import interpolate_pregrasp_pose


def build_parser() -> argparse.ArgumentParser:
    """Build the fixed-height teaching CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Save the current TCP Z as the physical grasp height. Manually "
            "place the diagonal open gripper at the desired height first."
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), required=True)
    parser.add_argument("--slot", type=slot_name, required=True)
    return parser


def run(arguments: argparse.Namespace) -> int:
    """Compute descent from the interpolated high pose to current TCP Z."""
    config = load_config(arguments.config)
    arm_config = config["arm"]
    teaching_config = config["rack_teaching"]
    boxes = teaching_config.get("boxes") or {}
    box = boxes.get(str(arguments.box))
    if not isinstance(box, dict):
        raise RuntimeError(f"box {arguments.box} has no four-corner teaching")
    pregrasp = interpolate_pregrasp_pose(
        box,
        arguments.slot,
        float(teaching_config["orientation_tolerance_rad"]),
    )
    with PiperHardware(
        channel=str(arm_config["channel"]), with_gripper=False
    ) as hardware:
        current = hardware.snapshot()
    descent = float(pregrasp[2] - current.tcp_pose[2])
    save_fixed_descent(
        arguments.config,
        config,
        arguments.box,
        descent,
    )
    print(
        f"Fixed grasp height saved: box={arguments.box} "
        f"reference_slot={arguments.slot} descent={descent:.6f} m",
        flush=True,
    )
    print(f"pregrasp_z={pregrasp[2]:.6f} m", flush=True)
    print(f"grasp_z={current.tcp_pose[2]:.6f} m", flush=True)
    return 0


def main() -> int:
    """CLI entry point."""
    try:
        return run(build_parser().parse_args())
    except Exception as error:
        print(f"Fixed grasp height teaching FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
