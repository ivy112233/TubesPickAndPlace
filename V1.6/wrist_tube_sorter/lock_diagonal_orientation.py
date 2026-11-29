"""Restore one taught rack's high Z and diagonal RPY while keeping XY."""

from __future__ import annotations

import argparse

import numpy as np

from .configuration import DEFAULT_CONFIG, load_config
from .piper_hardware import PiperHardware


def build_parser() -> argparse.ArgumentParser:
    """Build the diagonal-orientation locking CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Keep current TCP XY and restore one rack's taught high Z and "
            "diagonal RPY"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), required=True)
    parser.add_argument(
        "--lock-z",
        action="store_true",
        help="also restore the high Z recorded at corner A1",
    )
    return parser


def run(arguments: argparse.Namespace) -> int:
    """Command only the orientation portion of the current TCP pose."""
    config = load_config(arguments.config)
    arm_config = config["arm"]
    boxes = config["rack_teaching"].get("boxes") or {}
    box = boxes.get(str(arguments.box))
    if not isinstance(box, dict):
        raise RuntimeError(f"box {arguments.box} has no rack teaching")
    reference = np.asarray(box.get("diagonal_rpy"), dtype=np.float64)
    if reference.shape != (3,) or not np.isfinite(reference).all():
        raise RuntimeError(f"box {arguments.box} has no diagonal RPY")
    corners = box.get("corners") or {}
    a1 = corners.get("A1") or {}
    a1_pose = np.asarray(a1.get("tcp_pose"), dtype=np.float64)
    if arguments.lock_z and (
        a1_pose.shape != (6,) or not np.isfinite(a1_pose).all()
    ):
        raise RuntimeError(f"box {arguments.box} has no valid A1 high pose")
    hardware = PiperHardware(str(arm_config["channel"]), with_gripper=True)
    try:
        hardware.connect()
        hardware.prepare_gripper(
            speed_percent=5,
            payload_level=str(arm_config.get("payload", "half")),
            reset_controller=bool(arm_config.get("startup_reset", False)),
        )
        target = hardware.snapshot().tcp_pose.copy()
        if arguments.lock_z:
            target[2] = a1_pose[2]
        target[3:] = reference
        hardware.move_to_tcp_target(
            target,
            float(arm_config["motion_position_tolerance_m"]),
            30.0,
            stable_delta_m=float(arm_config["motion_stable_delta_m"]),
            orientation_tolerance_rad=float(
                arm_config["motion_orientation_tolerance_rad"]
            ),
            completion_fraction=float(arm_config["motion_completion_fraction"]),
            label=f"lock box {arguments.box} diagonal orientation",
        )
        final = hardware.snapshot().tcp_pose
        if arguments.lock_z:
            print(
                f"Box {arguments.box} high Z and diagonal orientation locked",
                flush=True,
            )
        else:
            print(f"Box {arguments.box} diagonal orientation locked", flush=True)
        print(f"tcp_pose={final.tolist()}", flush=True)
        return 0
    finally:
        hardware.disconnect()


def main() -> int:
    """CLI entry point."""
    try:
        return run(build_parser().parse_args())
    except Exception as error:
        print(f"Diagonal orientation lock FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
