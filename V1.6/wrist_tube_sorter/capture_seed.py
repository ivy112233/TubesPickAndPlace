"""Capture or interactively re-teach the full-rack D435 observation pose."""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from .configuration import DEFAULT_CONFIG, load_config, save_survey_seed
from .piper_hardware import PiperHardware
from .wrist_camera import WristCamera


WINDOW_NAME = "D435 full-rack observation teaching"


def build_parser() -> argparse.ArgumentParser:
    """Build the survey-seed capture and interactive teaching CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Save the current observation pose, or return to the saved pose "
            "and interactively adjust XYZ and gripper width with live D435 video"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="move to the saved survey seed and open the live teaching window",
    )
    parser.add_argument(
        "--xy-step-mm",
        type=float,
        default=2.0,
        metavar="MM",
        help="interactive X/Y step in millimetres (default: 2.0)",
    )
    parser.add_argument(
        "--z-step-mm",
        type=float,
        default=2.0,
        metavar="MM",
        help="interactive Z step in millimetres (default: 2.0)",
    )
    parser.add_argument(
        "--gripper-width-mm",
        type=float,
        default=None,
        metavar="MM",
        help=(
            "initial observation gripper width; default is the previously "
            "saved width, then grasp.approach_gripper_width_m"
        ),
    )
    parser.add_argument(
        "--gripper-step-mm",
        type=float,
        default=1.0,
        metavar="MM",
        help="interactive [ and ] gripper step in millimetres (default: 1.0)",
    )
    return parser


def _initial_gripper_width_m(config, override_mm: float | None) -> float:
    """Resolve the observation width with an explicit override first."""
    if override_mm is not None:
        value = float(override_mm) / 1000.0
    else:
        value = float(
            config["survey_seed"].get(
                "gripper_width_m",
                config["grasp"]["approach_gripper_width_m"],
            )
        )
    maximum = float(config["gripper"]["open_m"])
    if not 0.0 <= value <= maximum:
        raise RuntimeError(
            "observation gripper width must be between 0 and "
            f"{maximum * 1000.0:.1f} mm"
        )
    return value


def _save_snapshot(config_path: str, config, hardware, width_m=None) -> int:
    """Read feedback and persist one complete observation seed."""
    snapshot = hardware.snapshot()
    save_survey_seed(
        config_path,
        config,
        snapshot.joint_rad.tolist(),
        snapshot.tcp_pose.tolist(),
        gripper_width_m=width_m,
    )
    print("Survey seed saved", flush=True)
    print(f"joint_rad={snapshot.joint_rad.tolist()}", flush=True)
    print(f"tcp_pose={snapshot.tcp_pose.tolist()}", flush=True)
    if width_m is not None:
        print(f"observation_gripper_width_m={float(width_m):.6f}", flush=True)
    print(f"config={config_path}", flush=True)
    return 0


def _interactive_teaching(arguments, config) -> int:
    """Return to the old seed, show live RGB, and teach a replacement seed."""
    arm = config["arm"]
    camera_config = config["camera"]
    gripper = config["gripper"]
    grasp = config["grasp"]
    for value, label in (
        (arguments.xy_step_mm, "--xy-step-mm"),
        (arguments.z_step_mm, "--z-step-mm"),
        (arguments.gripper_step_mm, "--gripper-step-mm"),
    ):
        if not 0.0 < float(value) <= 20.0:
            raise RuntimeError(f"{label} must be between 0 and 20 mm")
    seed = np.asarray(config["survey_seed"].get("joint_rad"), dtype=np.float64)
    if seed.shape != (6,) or not np.isfinite(seed).all():
        raise RuntimeError(
            "saved survey joint seed is missing; manually position the arm "
            "and run capture_seed once without --interactive"
        )
    width_m = _initial_gripper_width_m(config, arguments.gripper_width_mm)
    xy_step_m = float(arguments.xy_step_mm) / 1000.0
    z_step_m = float(arguments.z_step_mm) / 1000.0
    gripper_step_m = float(arguments.gripper_step_mm) / 1000.0
    maximum_width_m = float(gripper["open_m"])
    hardware = PiperHardware(str(arm["channel"]), with_gripper=True)
    camera = WristCamera(
        serial=str(camera_config["serial"]),
        width=int(camera_config["width"]),
        height=int(camera_config["height"]),
        fps=int(camera_config["fps"]),
        warmup_frames=int(camera_config["warmup_frames"]),
        with_depth=False,
        auto_exposure=camera_config.get("auto_exposure"),
        exposure=camera_config.get("exposure"),
        gain=camera_config.get("gain"),
    )
    try:
        hardware.connect()
        hardware.prepare_gripper(
            int(arm["speed_percent"]),
            payload_level=str(arm.get("payload", "half")),
            reset_controller=bool(arm.get("startup_reset", False)),
        )
        print("Verifying fully-open gripper before teaching motion...", flush=True)
        hardware.move_gripper(
            float(gripper["open_m"]),
            float(gripper["force_n"]),
            float(gripper["open_tolerance_m"]),
        )
        print(
            "Setting observation gripper width before arm motion: %.1f mm"
            % (width_m * 1000.0),
            flush=True,
        )
        hardware.move_gripper(
            width_m,
            float(gripper["force_n"]),
            float(grasp["approach_gripper_tolerance_m"]),
        )
        print(
            "Moving to the previously saved full-rack observation pose...",
            flush=True,
        )
        hardware.move_to_joint_target(
            seed,
            float(arm["joint_tolerance_rad"]),
            float(arm["joint_timeout_s"]),
            label="saved observation pose for re-teaching",
        )
        target = hardware.snapshot().tcp_pose.copy()
        camera.start()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        print(
            "Observation teaching keys: A/D=X-/X+, W/S=Y+/Y-, "
            "R/V=Z+/Z-, [=close, ]=open, F/C=finer/coarser, "
            "Enter=save, Esc=cancel. Click the D435 window first.",
            flush=True,
        )
        while True:
            frame = camera.capture()
            canvas = frame.color.copy()
            cv2.putText(
                canvas,
                "A/D X  W/S Y  R/V Z  [/] GRIP  ENTER SAVE  ESC CANCEL",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "XYZ=[%.1f, %.1f, %.1f]mm grip=%.1fmm stepXY/Z=%.1f/%.1fmm"
                % (
                    target[0] * 1000.0,
                    target[1] * 1000.0,
                    target[2] * 1000.0,
                    width_m * 1000.0,
                    xy_step_m * 1000.0,
                    z_step_m * 1000.0,
                ),
                (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(10) & 0xFF
            if key in (13, 10, 32):
                cv2.destroyWindow(WINDOW_NAME)
                return _save_snapshot(
                    arguments.config, config, hardware, width_m=width_m
                )
            if key == 27:
                cv2.destroyWindow(WINDOW_NAME)
                print("Survey-seed teaching cancelled; old values kept", flush=True)
                return 1
            if key in (ord("f"), ord("c")):
                factor = 0.5 if key == ord("f") else 2.0
                xy_step_m = float(np.clip(xy_step_m * factor, 0.00025, 0.02))
                z_step_m = float(np.clip(z_step_m * factor, 0.00025, 0.02))
                continue
            if key in (ord("["), ord("]")):
                direction = -1.0 if key == ord("[") else 1.0
                requested = float(
                    np.clip(
                        width_m + direction * gripper_step_m,
                        0.0,
                        maximum_width_m,
                    )
                )
                if abs(requested - width_m) > 1e-9:
                    width_m = hardware.move_gripper(
                        requested,
                        float(gripper["force_n"]),
                        float(grasp["approach_gripper_tolerance_m"]),
                    )
                continue
            delta = np.zeros(3, dtype=np.float64)
            if key == ord("a"):
                delta[0] = -xy_step_m
            elif key == ord("d"):
                delta[0] = xy_step_m
            elif key == ord("w"):
                delta[1] = xy_step_m
            elif key == ord("s"):
                delta[1] = -xy_step_m
            elif key == ord("r"):
                delta[2] = z_step_m
            elif key == ord("v"):
                delta[2] = -z_step_m
            else:
                continue
            target[:3] += delta
            hardware.move_to_tcp_target(
                target,
                float(arm["motion_position_tolerance_m"]),
                float(arm["motion_timeout_s"]),
                stable_delta_m=float(arm["motion_stable_delta_m"]),
                orientation_tolerance_rad=float(
                    arm["motion_orientation_tolerance_rad"]
                ),
                completion_fraction=float(arm["motion_completion_fraction"]),
                label="interactive full-rack observation adjustment",
                linear=False,
            )
            target = hardware.snapshot().tcp_pose.copy()
    finally:
        camera.stop()
        cv2.destroyAllWindows()
        if hardware.connected:
            hardware.disconnect()


def run(arguments: argparse.Namespace) -> int:
    """Save the current pose directly or run interactive observation teaching."""
    config = load_config(arguments.config)
    if arguments.interactive:
        return _interactive_teaching(arguments, config)
    channel = str(config["arm"]["channel"])
    with PiperHardware(channel=channel, with_gripper=False) as hardware:
        return _save_snapshot(arguments.config, config, hardware)


def main() -> int:
    """CLI entry point."""
    try:
        return run(build_parser().parse_args())
    except Exception as error:
        print(f"Survey-seed teaching FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
