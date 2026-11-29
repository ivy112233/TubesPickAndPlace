"""Interactively adjust and save the box-2 placement visual-servo height."""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from .cli_arguments import slot_name
from .configuration import DEFAULT_CONFIG, load_config, save_place_servo_z
from .kinematics import solve_inverse_kinematics
from .perception import (
    detect_partial_destination_slot_multiframe,
    median_observation,
)
from .piper_hardware import PiperHardware
from .rack_teaching import (
    interpolate_pregrasp_pose,
    nearest_corner_joint_target,
)
from .wrist_camera import WristCamera


WINDOW_NAME = "Box-2 placement servo Z"
MINIMUM_STEP_M = 0.00025
MAXIMUM_STEP_M = 0.01


def _step_mm(value: str) -> float:
    try:
        result = float(value) / 1000.0
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "step must be a number in mm"
        ) from error
    if not MINIMUM_STEP_M <= result <= MAXIMUM_STEP_M:
        raise argparse.ArgumentTypeError("step must be between 0.25 and 10 mm")
    return result


def build_parser() -> argparse.ArgumentParser:
    """Build the placement-servo height adjustment CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Move to a box-2 four-corner-interpolated slot at a safe visual "
            "height, jog only base-frame Z while showing D435, and save it"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--slot", type=slot_name, default="E2")
    parser.add_argument(
        "--start-z",
        type=float,
        default=None,
        metavar="M",
        help="initial TCP Z; default is grasp.place_servo_z_box_2_m",
    )
    parser.add_argument(
        "--step-mm",
        type=_step_mm,
        default=0.001,
        metavar="MM",
        help="initial Z adjustment step (default: 1 mm)",
    )
    parser.add_argument(
        "--keep-enabled",
        action="store_true",
        help=(
            "skip controller reset while ensuring position control is "
            "enabled"
        ),
    )
    return parser


def run(arguments: argparse.Namespace) -> int:
    """Move to the coarse destination, interactively jog Z, and save it."""
    config = load_config(arguments.config)
    arm = config["arm"]
    grasp = config["grasp"]
    camera_config = config["camera"]
    teaching = config["rack_teaching"]
    box = (teaching.get("boxes") or {}).get("2")
    if not isinstance(box, dict):
        raise RuntimeError("box 2 has no four-corner teaching")

    target = interpolate_pregrasp_pose(
        box,
        arguments.slot,
        float(teaching["orientation_tolerance_rad"]),
    )
    target_z = float(
        grasp["place_servo_z_box_2_m"]
        if arguments.start_z is None
        else arguments.start_z
    )
    release_z = float(target[2]) - float(box["fixed_descent_m"])
    if not release_z < target_z < 0.6:
        raise RuntimeError(
            "start Z must be above the final release height and below 0.6 m: "
            f"release={release_z:.6f} m start={target_z:.6f} m"
        )
    target[2] = target_z

    hardware = PiperHardware(str(arm["channel"]), with_gripper=True)
    camera = WristCamera(
        serial=str(camera_config["serial"]),
        width=int(camera_config["width"]),
        height=int(camera_config["height"]),
        fps=int(camera_config["fps"]),
        warmup_frames=int(camera_config["warmup_frames"]),
        auto_exposure=camera_config.get("auto_exposure"),
        exposure=camera_config.get("exposure"),
        gain=camera_config.get("gain"),
    )
    try:
        hardware.connect()
        if arguments.keep_enabled:
            hardware.prepare_gripper_without_reset(int(arm["speed_percent"]))
        else:
            hardware.prepare_gripper(
                int(arm["speed_percent"]),
                payload_level=str(arm.get("payload", "half")),
                reset_controller=bool(arm.get("startup_reset", False)),
            )

        seed_name, seed = nearest_corner_joint_target(box, arguments.slot)
        joint_target = solve_inverse_kinematics(
            target,
            seed,
            hardware.robot.fk,
            arm["joint_limits_rad"],
            characteristic_length_m=float(
                teaching["jacobian_characteristic_length_m"]
            ),
            position_tolerance_m=float(grasp["ik_position_tolerance_m"]),
            orientation_tolerance_rad=float(
                grasp["ik_orientation_tolerance_rad"]
            ),
        )
        print(
            f"Moving to box 2 {arguments.slot} coarse visual pose via "
            f"{seed_name}; "
            f"Z={target_z:.6f} m",
            flush=True,
        )
        hardware.move_to_joint_target(
            joint_target,
            float(arm["joint_tolerance_rad"]),
            float(grasp["direct_high_timeout_s"]),
            label=f"box-2 {arguments.slot} servo-height adjustment",
        )

        # Lock the pose that the arm actually reached. The IK/joint gate may
        # legitimately leave a sub-millimetre Cartesian residual; retaining
        # the theoretical XY would make every later Z-only jog try to correct
        # that residual as well and a 1 mm Z command could never settle.
        target = hardware.snapshot().tcp_pose.copy()
        target_z = float(target[2])
        print(
            "Z-only adjustment locked to reached pose: "
            "XY=[%.6f, %.6f] m Z=%.6f m"
            % (target[0], target[1], target_z),
            flush=True,
        )

        camera.start()
        step_m = float(arguments.step_mm)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        print(
            "D435 controls: d=Z down, u=Z up, f=finer, c=coarser, "
            "s=save, q/Esc=quit without saving",
            flush=True,
        )
        while True:
            frame = camera.capture()
            canvas = frame.color.copy()
            actual = hardware.snapshot().tcp_pose
            cv2.putText(
                canvas,
                "BOX 2 %s  Z=%.3f m  step=%.2f mm"
                % (arguments.slot, actual[2], step_m * 1000.0),
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "d=down u=up f=finer c=coarser s=save q=quit",
                (12, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                print(
                    "Placement servo Z adjustment stopped without saving",
                    flush=True,
                )
                return 0
            if key == ord("s"):
                actual = hardware.snapshot().tcp_pose
                pitch = None
                try:
                    frames = [
                        median_observation(camera.capture_sequence(3)).color
                        for _ in range(5)
                    ]
                    placement_config = dict(config["perception"])
                    placement_config.update(
                        {
                            name: value
                            for name, value in config.get("servo", {}).items()
                            if name.startswith("placement_")
                        }
                    )
                    observation = detect_partial_destination_slot_multiframe(
                        frames,
                        placement_config,
                        minimum_valid_frames=3,
                    )
                    pitch = (
                        observation.horizontal_pitch_px,
                        observation.vertical_pitch_px,
                    )
                except Exception as error:
                    print(
                        "Placement grid pitch was not updated because the "
                        f"held-tube grid fit failed: {error}",
                        flush=True,
                    )
                save_place_servo_z(
                    arguments.config,
                    config,
                    float(actual[2]),
                    None if pitch is None else pitch[0],
                    None if pitch is None else pitch[1],
                )
                print(
                    "Box-2 placement visual-servo height saved: "
                    f"Z={actual[2]:.6f} m"
                    + (
                        ""
                        if pitch is None
                        else " pitch=[%.2f, %.2f] px" % pitch
                    ),
                    flush=True,
                )
                return 0
            if key == ord("f"):
                step_m = max(MINIMUM_STEP_M, 0.5 * step_m)
                continue
            if key == ord("c"):
                step_m = min(MAXIMUM_STEP_M, 2.0 * step_m)
                continue
            if key not in (ord("d"), ord("u")):
                continue

            target_z += -step_m if key == ord("d") else step_m
            target_z = float(np.clip(target_z, release_z + 0.001, 0.599))
            target[2] = target_z
            try:
                hardware.move_to_tcp_target(
                    target,
                    min(
                        float(arm["motion_position_tolerance_m"]),
                        max(0.00035, 0.60 * step_m),
                    ),
                    min(2.5, float(arm["motion_timeout_s"])),
                    stable_delta_m=float(arm["motion_stable_delta_m"]),
                    orientation_tolerance_rad=float(
                        arm["motion_orientation_tolerance_rad"]
                    ),
                    completion_fraction=float(
                        arm["motion_completion_fraction"]
                    ),
                    label="box-2 placement servo Z jog",
                    # Piper commonly rejects 1 mm move_l commands. Point
                    # motion is used only by this interactive height tool;
                    # the actual placement descent remains linear.
                    linear=False,
                )
            except RuntimeError as error:
                actual = hardware.snapshot().tcp_pose
                print(
                    "Z jog partially moved or was rejected: "
                    f"actual={actual[2]:.6f} m, "
                    f"pending={(target_z - actual[2]) * 1000.0:.2f} mm. "
                    "Press the same direction again to accumulate beyond the "
                    f"controller deadband; {error}",
                    flush=True,
                )
    finally:
        cv2.destroyAllWindows()
        camera.stop()
        if hardware.connected:
            hardware.disconnect()


def main() -> int:
    """CLI entry point."""
    try:
        return run(build_parser().parse_args())
    except KeyboardInterrupt:
        print("\nPlacement servo Z adjustment interrupted", flush=True)
        return 130
    except Exception as error:
        print(f"Placement servo Z adjustment FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
