"""Capture three rack corners and derive K10 from their geometry."""

from __future__ import annotations

import argparse

import numpy as np

from .configuration import (
    DEFAULT_CONFIG,
    load_config,
    reset_rack_box,
    save_derived_rack_corner,
    save_rack_corner,
)
from .piper_hardware import PiperHardware
from .rack_teaching import (
    CORNER_SLOTS,
    angular_distance,
    corner_closure_error,
    derive_missing_corner_pose,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the four-corner teaching CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Teach A1/A10/K1 at a fixed orientation; K10 is derived from "
            "the other three corners without moving the arm"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), required=True)
    parser.add_argument("--corner", choices=CORNER_SLOTS, required=True)
    parser.add_argument(
        "--grasp-orientation",
        "--diagonal",
        dest="diagonal",
        choices=("row-0deg", "column-0deg", "A1-K10", "A10-K1"),
        default="row-0deg",
        help=(
            "fixed grasp orientation; row-0deg automatically commands "
            "vertical-down roll=180, pitch=0, yaw=-90 unless "
            "--no-auto-posture is used (default: row-0deg)"
        ),
    )
    parser.add_argument(
        "--reset-box",
        action="store_true",
        help=(
            "discard old corners and absolute teach poses before saving a "
            "new A1; retain the shared image alignment point"
        ),
    )
    parser.add_argument(
        "--no-auto-posture",
        action="store_true",
        help=(
            "do not command an automatic posture; record the operator's "
            "current XY, and keep A1's Z/RPY fixed for later corners"
        ),
    )
    return parser


def automatic_teaching_rpy(orientation: str) -> np.ndarray | None:
    """Return the canonical vertical-down RPY for an automatic zero mode."""
    if str(orientation) == "row-0deg":
        # Piper's TCP X axis is offset 90 degrees from the physical finger
        # zero used by this rack.  The established zero-degree placement pose
        # uses the same -90 degree yaw convention.
        return np.asarray([np.pi, 0.0, -0.5 * np.pi], dtype=np.float64)
    if str(orientation) == "column-0deg":
        return np.asarray([np.pi, 0.0, 0.0], dtype=np.float64)
    return None


def run(arguments: argparse.Namespace) -> int:
    """Save one measured corner, or derive K10 from A1/A10/K1."""
    config = load_config(arguments.config)
    if arguments.reset_box:
        if arguments.corner != "A1":
            raise RuntimeError("--reset-box may only be used while teaching A1")
    arm_config = config["arm"]
    teaching_config = config["rack_teaching"]
    boxes = teaching_config.get("boxes") or {}
    box = boxes.get(str(arguments.box)) or {}
    if arguments.reset_box:
        # Ignore every old pose while forming the new A1 command. The actual
        # reset remains after successful motion/condition validation so a
        # failed orientation move cannot destroy the previous calibration.
        box = {}
    reference = box.get("diagonal_rpy")
    automatic_rpy = (
        None
        if arguments.no_auto_posture
        else automatic_teaching_rpy(arguments.diagonal)
    )
    if reference and str(box.get("diagonal")) != str(arguments.diagonal):
        raise RuntimeError(
            f"box {arguments.box} was started with grasp orientation "
            f"{box.get('diagonal')}; use the same mode or restart A1 with "
            "--reset-box"
        )
    if arguments.corner == "K10":
        if not reference:
            raise RuntimeError(
                f"box {arguments.box} has no A1 orientation; teach "
                "A1, A10, and K1 before deriving K10"
            )
        if automatic_rpy is not None:
            difference = angular_distance(reference, automatic_rpy)
            tolerance = float(arm_config["motion_orientation_tolerance_rad"])
            if difference > tolerance:
                raise RuntimeError(
                    f"box {arguments.box} stored RPY does not match "
                    f"{arguments.diagonal}; restart A1 with --reset-box"
                )
        pose = derive_missing_corner_pose(
            box.get("corners") or {},
            "K10",
            reference,
        )
        save_derived_rack_corner(
            arguments.config,
            config,
            arguments.box,
            "K10",
            pose.tolist(),
        )
        print(
            "Rack corner K10 derived from A1/A10/K1; no arm motion was "
            "commanded",
            flush=True,
        )
        print(f"tcp_pose={pose.tolist()}", flush=True)
        print("joint branch seed=nearest measured corner", flush=True)
        return 0
    with PiperHardware(
        channel=str(arm_config["channel"]), with_gripper=True
    ) as hardware:
        if arguments.no_auto_posture:
            hardware.prepare_gripper_without_reset(
                speed_percent=5,
            )
        else:
            hardware.prepare_gripper(
                speed_percent=5,
                payload_level=str(arm_config.get("payload", "half")),
                reset_controller=bool(arm_config.get("startup_reset", False)),
            )
        before = hardware.snapshot()
        target = before.tcp_pose.copy()
        if not arguments.no_auto_posture and automatic_rpy is not None:
            target[3:] = automatic_rpy
        elif not arguments.no_auto_posture and reference:
            target[3:] = np.asarray(reference, dtype=np.float64)
        if not arguments.no_auto_posture and reference:
            a1 = (box.get("corners") or {}).get("A1") or {}
            a1_tcp_pose = np.asarray(a1.get("tcp_pose"), dtype=np.float64)
            if a1_tcp_pose.shape != (6,) or not np.isfinite(a1_tcp_pose).all():
                raise RuntimeError(
                    f"box {arguments.box} has an orientation but no valid A1 pose"
                )
            target[2] = float(a1_tcp_pose[2])
        if not arguments.no_auto_posture and (automatic_rpy is not None or reference):
            print(
                "Rack corner automatic posture: keeping XY=[%.6f, %.6f] m, "
                "commanding Z=%.6f m RPY=%s at 5%% speed"
                % (
                    target[0],
                    target[1],
                    target[2],
                    np.round(target[3:], 6).tolist(),
                ),
                flush=True,
            )
            hardware.move_to_tcp_target(
                target,
                float(arm_config["motion_position_tolerance_m"]),
                30.0,
                stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                orientation_tolerance_rad=float(
                    arm_config["motion_orientation_tolerance_rad"]
                ),
                completion_fraction=float(
                    arm_config["motion_completion_fraction"]
                ),
                label=(
                    f"box {arguments.box} corner {arguments.corner} "
                    f"{arguments.diagonal} posture"
                ),
            )
        elif arguments.no_auto_posture:
            print(
                "Rack corner manual posture: no arm motion; recording current "
                "XY and keeping the fixed A1 Z/RPY",
                flush=True,
            )
        snapshot = hardware.snapshot()
        condition = hardware.kinematic_condition(
            snapshot.joint_rad,
            float(teaching_config["jacobian_characteristic_length_m"]),
        )
    maximum = float(teaching_config["jacobian_condition_max"])
    if condition > maximum:
        print(
            "Rack corner teaching REFUSED: current Piper-X pose is singular "
            f"or nearly singular; condition={condition:.3f}, max={maximum:.3f}",
            flush=True,
        )
        return 1
    if arguments.reset_box:
        config = reset_rack_box(arguments.config, config, arguments.box)
        teaching_config = config["rack_teaching"]
        print(
            f"Old box {arguments.box} corners and absolute teaching cleared; "
            "shared image alignment point retained when present",
            flush=True,
        )
    saved_tcp_pose = snapshot.tcp_pose.copy()
    if reference:
        a1 = (box.get("corners") or {}).get("A1") or {}
        a1_tcp_pose = a1.get("tcp_pose") or []
        if len(a1_tcp_pose) != 6:
            raise RuntimeError(
                f"box {arguments.box} has a diagonal orientation but no "
                "valid A1 TCP pose"
            )
        expected_rpy = np.asarray(reference, dtype=np.float64)
        if arguments.no_auto_posture:
            difference = angular_distance(snapshot.tcp_pose[3:], expected_rpy)
            z_difference = abs(float(snapshot.tcp_pose[2]) - float(a1_tcp_pose[2]))
            saved_tcp_pose[2] = float(a1_tcp_pose[2])
            saved_tcp_pose[3:] = expected_rpy
            print(
                "Rack corner teaching: saving current XY; retaining fixed A1 "
                f"Z/RPY; z_error={z_difference:.6f} m, "
                f"measured_rpy_difference={difference:.4f} rad "
                "(diagnostic only)",
                flush=True,
            )
        else:
            expected_rpy = (
                automatic_rpy
                if automatic_rpy is not None
                else expected_rpy
            )
            difference = angular_distance(snapshot.tcp_pose[3:], expected_rpy)
            saved_tcp_pose[2] = float(a1_tcp_pose[2])
            saved_tcp_pose[3:] = expected_rpy
            print(
                "Rack corner teaching: automatic A1 Z/RPY reached; "
                f"measured_rpy_difference={difference:.4f} rad",
                flush=True,
            )
    elif automatic_rpy is not None:
        saved_tcp_pose[3:] = automatic_rpy
    closure = corner_closure_error(
        box.get("corners") or {}, arguments.corner, snapshot.tcp_pose
    )
    if closure is not None:
        error_m, expected_xy = closure
        tolerance_m = float(teaching_config["corner_closure_tolerance_m"])
        if error_m > tolerance_m:
            current_xy = np.asarray(snapshot.tcp_pose[:2], dtype=np.float64)
            correction_xy = np.asarray(expected_xy, dtype=np.float64) - current_xy
            print(
                "Rack corner teaching REFUSED: four-corner XY closure error "
                f"is {error_m:.6f} m, max={tolerance_m:.6f} m; "
                f"current_xy=[{current_xy[0]:.6f}, "
                f"{current_xy[1]:.6f}] m; "
                f"expected_xy=[{expected_xy[0]:.6f}, "
                f"{expected_xy[1]:.6f}] m; "
                f"move_xy=[{correction_xy[0] * 1000.0:+.2f}, "
                f"{correction_xy[1] * 1000.0:+.2f}] mm",
                flush=True,
            )
            return 1
    save_rack_corner(
        arguments.config,
        config,
        arguments.box,
        arguments.corner,
        snapshot.joint_rad.tolist(),
        saved_tcp_pose.tolist(),
        condition,
        arguments.diagonal,
    )
    print(
        f"Rack corner saved: box={arguments.box} corner={arguments.corner} "
        f"diagonal={arguments.diagonal} condition={condition:.3f}",
        flush=True,
    )
    print(f"joint_rad={snapshot.joint_rad.tolist()}", flush=True)
    print(f"tcp_pose={saved_tcp_pose.tolist()}", flush=True)
    return 0


def main() -> int:
    """CLI entry point."""
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
