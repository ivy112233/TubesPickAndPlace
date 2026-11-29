"""Interactively jog only base-frame Z and save one fixed grasp height."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from .cli_arguments import slot_name
from .configuration import DEFAULT_CONFIG, load_config, save_fixed_descent
from .piper_hardware import PiperHardware
from .rack_teaching import angular_distance, interpolate_pregrasp_pose


MINIMUM_STEP_M = 0.00025
MAXIMUM_STEP_M = 0.005
MINIMUM_GRIPPER_STEP_M = 0.0005
MAXIMUM_GRIPPER_STEP_M = 0.01


def fixed_grasp_rpy(config, box_id: int, box: dict) -> np.ndarray:
    """Return the runtime grasp RPY, including teach-by-showing override."""
    taught_boxes = (
        (config.get("grasp") or {}).get("teach_by_showing") or {}
    ).get("boxes") or {}
    taught_box = taught_boxes.get(str(box_id))
    value = (
        taught_box.get("servo_rpy")
        if isinstance(taught_box, dict) and taught_box.get("servo_rpy") is not None
        else box.get("diagonal_rpy")
    )
    rpy = np.asarray(value, dtype=np.float64)
    if rpy.shape != (3,) or not np.isfinite(rpy).all():
        raise RuntimeError(f"box {box_id} has no valid fixed grasp RPY")
    return rpy


def step_from_mm(value: str) -> float:
    """Parse a 0.25--5.0 mm positive jog step."""
    try:
        step_m = float(value) / 1000.0
    except ValueError as error:
        raise argparse.ArgumentTypeError("step must be a number in mm") from error
    if not MINIMUM_STEP_M <= step_m <= MAXIMUM_STEP_M:
        raise argparse.ArgumentTypeError("step must be between 0.25 and 5.0 mm")
    return step_m


def adjusted_step(step_m: float, finer: bool) -> float:
    """Halve or double a jog step inside the supported interval."""
    factor = 0.5 if finer else 2.0
    return float(np.clip(step_m * factor, MINIMUM_STEP_M, MAXIMUM_STEP_M))


def gripper_step_from_mm(value: str) -> float:
    """Parse a 0.5--10 mm positive gripper jog step."""
    try:
        step_m = float(value) / 1000.0
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "gripper step must be a number in mm"
        ) from error
    if not MINIMUM_GRIPPER_STEP_M <= step_m <= MAXIMUM_GRIPPER_STEP_M:
        raise argparse.ArgumentTypeError(
            "gripper step must be between 0.5 and 10.0 mm"
        )
    return step_m


def _read_gripper_width_m(hardware: PiperHardware, timeout_s: float = 3.0) -> float:
    """Read one enabled, finite AGX gripper-width feedback value."""
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        status = hardware.gripper.get_gripper_status()
        if status is not None:
            width = float(status.msg.value)
            enabled = bool(status.msg.foc_status.driver_enable_status)
            if enabled and np.isfinite(width):
                return width
        time.sleep(0.05)
    raise RuntimeError("fresh enabled gripper feedback is unavailable")


def parse_gripper_width(value: str) -> float:
    """Parse an explicit or implicit millimetre gripper-width value."""
    text = value.strip().lower().replace(" ", "")
    multiplier = 0.001
    if text.endswith("mm"):
        text = text[:-2]
    elif text.endswith("cm"):
        text = text[:-2]
        multiplier = 0.01
    elif text.endswith("m"):
        text = text[:-1]
        multiplier = 1.0
    try:
        return float(text) * multiplier
    except ValueError as error:
        raise ValueError("use 30, 30mm, 3cm, or 0.03m") from error


def _discard_buffered_terminal_input() -> None:
    """Discard keys entered while one blocking hardware move was running."""
    if not sys.stdin.isatty():
        return
    try:
        import termios
    except ImportError:
        return
    try:
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except OSError:
        return


def build_parser() -> argparse.ArgumentParser:
    """Build the Z-only grasp-height jog CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Lock current XY and taught diagonal RPY, jog only base-frame Z, "
            "then save the resulting fixed descent"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), required=True)
    parser.add_argument("--slot", type=slot_name, required=True)
    parser.add_argument(
        "--step-mm",
        type=step_from_mm,
        default=0.001,
        metavar="MM",
        help="initial Z jog step in millimetres (default: 1.0)",
    )
    parser.add_argument(
        "--gripper-step-mm",
        type=gripper_step_from_mm,
        default=0.002,
        metavar="MM",
        help="gripper open/close jog step in millimetres (default: 2.0)",
    )
    return parser


def run(arguments: argparse.Namespace) -> int:
    """Run an interactive Z-only jog session and optionally save its height."""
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
    locked_rpy = fixed_grasp_rpy(config, arguments.box, box)

    hardware = PiperHardware(str(arm_config["channel"]), with_gripper=True)
    try:
        hardware.connect()
        hardware.prepare_gripper(
            int(arm_config["speed_percent"]),
            payload_level=str(arm_config.get("payload", "half")),
            reset_controller=bool(arm_config.get("startup_reset", False)),
        )
        initial = hardware.snapshot().tcp_pose
        orientation_error = angular_distance(initial[3:], locked_rpy)
        maximum_orientation_error = float(
            teaching_config["orientation_tolerance_rad"]
        )
        if orientation_error > maximum_orientation_error:
            raise RuntimeError(
                "current pose does not have the taught diagonal orientation; "
                "run lock_diagonal_orientation --lock-z first: "
                f"difference={orientation_error:.4f} rad"
            )

        locked_xy = initial[:2].copy()
        target_z = float(initial[2])
        step_m = float(arguments.step_mm)
        gripper_step_m = float(arguments.gripper_step_mm)
        gripper_width_m = _read_gripper_width_m(hardware)
        print(
            "Z jog ready: XY=[%.6f, %.6f] m, start_z=%.6f m, "
            "pregrasp_z=%.6f m"
            % (locked_xy[0], locked_xy[1], target_z, pregrasp[2]),
            flush=True,
        )
        print(
            "Commands: Enter/d=Z down, u=Z up, f=finer, c=coarser, "
            "o=gripper open, g=gripper close, w 30/w 3cm=set width, "
            "p=print, s=save, q=quit",
            flush=True,
        )
        print(
            "gripper_width=%.2f mm gripper_step=%.2f mm"
            % (gripper_width_m * 1000.0, gripper_step_m * 1000.0),
            flush=True,
        )

        while True:
            try:
                command = input(f"Z step {step_m * 1000.0:.2f} mm > ").strip().lower()
            except EOFError:
                command = "q"
            if command in ("", "d", "down"):
                target_z -= step_m
            elif command in ("u", "up"):
                target_z += step_m
            elif command in ("f", "fine", "finer"):
                step_m = adjusted_step(step_m, finer=True)
                print(f"step={step_m * 1000.0:.2f} mm", flush=True)
                continue
            elif command in ("c", "coarse", "coarser"):
                step_m = adjusted_step(step_m, finer=False)
                print(f"step={step_m * 1000.0:.2f} mm", flush=True)
                continue
            elif command in ("o", "open"):
                gripper_width_m = min(
                    float(config["gripper"]["open_m"]),
                    gripper_width_m + gripper_step_m,
                )
                gripper_width_m = hardware.move_gripper(
                    gripper_width_m,
                    float(config["gripper"]["force_n"]),
                    min(0.0015, 0.60 * gripper_step_m),
                )
                print(
                    f"gripper_width={gripper_width_m * 1000.0:.2f} mm",
                    flush=True,
                )
                continue
            elif command in ("g", "close"):
                gripper_width_m = max(
                    0.0,
                    gripper_width_m - gripper_step_m,
                )
                gripper_width_m = hardware.move_gripper(
                    gripper_width_m,
                    float(config["gripper"]["force_n"]),
                    min(0.0015, 0.60 * gripper_step_m),
                )
                print(
                    f"gripper_width={gripper_width_m * 1000.0:.2f} mm",
                    flush=True,
                )
                continue
            elif command.startswith("w ") or command.startswith("width "):
                try:
                    requested_m = parse_gripper_width(
                        command.split(maxsplit=1)[1]
                    )
                except (ValueError, IndexError) as error:
                    print(f"Invalid gripper width: {error}", flush=True)
                    continue
                maximum_width_m = float(config["gripper"]["open_m"])
                if not 0.0 <= requested_m <= maximum_width_m:
                    print(
                        "gripper width must be between 0 and %.1f mm"
                        % (maximum_width_m * 1000.0),
                        flush=True,
                    )
                    continue
                gripper_width_m = hardware.move_gripper(
                    requested_m,
                    float(config["gripper"]["force_n"]),
                    0.0015,
                )
                print(
                    f"gripper_width={gripper_width_m * 1000.0:.2f} mm",
                    flush=True,
                )
                continue
            elif command in ("p", "print"):
                current = hardware.snapshot().tcp_pose
                gripper_width_m = _read_gripper_width_m(hardware)
                print(
                    "current_z=%.6f m descent=%.3f mm XY=[%.6f, %.6f] m "
                    "gripper=%.2f mm"
                    % (
                        current[2],
                        (pregrasp[2] - current[2]) * 1000.0,
                        current[0],
                        current[1],
                        gripper_width_m * 1000.0,
                    ),
                    flush=True,
                )
                continue
            elif command in ("s", "save"):
                current = hardware.snapshot().tcp_pose
                gripper_width_m = _read_gripper_width_m(hardware)
                descent = float(pregrasp[2] - current[2])
                save_fixed_descent(
                    arguments.config,
                    config,
                    arguments.box,
                    descent,
                )
                print(
                    "Fixed grasp height saved: box=%d slot=%s "
                    "grasp_z=%.6f m descent=%.6f m gripper=%.4f m"
                    % (
                        arguments.box,
                        arguments.slot,
                        current[2],
                        descent,
                        gripper_width_m,
                    ),
                    flush=True,
                )
                return 0
            elif command in ("q", "quit", "exit"):
                print("Z jog stopped without saving", flush=True)
                return 0
            else:
                print("Unknown command", flush=True)
                continue

            target = np.concatenate(
                [locked_xy, np.asarray([target_z]), locked_rpy]
            )
            tolerance_m = min(
                float(arm_config["motion_position_tolerance_m"]),
                max(0.00035, 0.60 * step_m),
            )
            try:
                _, latest = hardware.move_to_tcp_target(
                    target,
                    tolerance_m,
                    min(2.5, float(arm_config["motion_timeout_s"])),
                    stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                    orientation_tolerance_rad=float(
                        arm_config["motion_orientation_tolerance_rad"]
                    ),
                    completion_fraction=float(
                        arm_config["motion_completion_fraction"]
                    ),
                    label="Z-only jog",
                    # Piper-X commonly rejects 1 mm move_l commands. Point
                    # motion is used only for interactive height teaching;
                    # the actual grasp descent remains a straight move_l.
                    linear=False,
                )
            except RuntimeError as error:
                latest = hardware.snapshot().tcp_pose
                pending_mm = (target_z - latest[2]) * 1000.0
                _discard_buffered_terminal_input()
                print(
                    "Z jog partially moved or was rejected: actual_z=%.6f m, "
                    "pending_target=%.3f mm. Press d again to accumulate another "
                    "step across the controller deadband, or c for a larger step."
                    % (latest[2], pending_mm),
                    flush=True,
                )
                print(f"motion detail: {error}", flush=True)
                continue
            _discard_buffered_terminal_input()
            print(
                "actual_z=%.6f m descent=%.3f mm"
                % (latest[2], (pregrasp[2] - latest[2]) * 1000.0),
                flush=True,
            )
    finally:
        hardware.disconnect()


def main() -> int:
    """CLI entry point."""
    try:
        return run(build_parser().parse_args())
    except KeyboardInterrupt:
        print("\nZ jog interrupted without saving", flush=True)
        return 130
    except Exception as error:
        print(f"Z-only grasp height jog FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
