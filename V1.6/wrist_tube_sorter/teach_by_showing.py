"""Teach one low-servo tube image point at a corrected wrist posture."""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from .cli_arguments import slot_name
from .configuration import (
    DEFAULT_CONFIG,
    load_config,
    save_teach_by_showing,
)
from .grasp_interpolated import _configured_fixed_gripper_center
from .result_directories import new_run_directory
from .perception import (
    detect_dark_gripper_center,
    detect_local_tube_center,
    median_observation,
)
from .piper_hardware import PiperHardware
from .kinematics import rotation_error_rad
from .rack_teaching import interpolate_pregrasp_pose
from .wrist_camera import WristCamera


WINDOW_NAME = "D435 teach-by-showing"


def _teaching_gripper_center(image: np.ndarray, grasp_config) -> np.ndarray:
    """Use the low-servo grasp axis in the teaching preview."""
    fixed = _configured_fixed_gripper_center(
        grasp_config.get("approach_servo") or {}, image
    )
    if fixed is not None:
        return fixed
    tool = detect_dark_gripper_center(
        image,
        minimum_area=int(grasp_config["dark_gripper_minimum_area"]),
        maximum_value=int(grasp_config["dark_gripper_maximum_value"]),
        maximum_saturation=int(grasp_config["dark_gripper_maximum_saturation"]),
        reject_red_min_saturation=int(
            grasp_config.get("dark_gripper_reject_red_min_saturation", 80)
        ),
        minimum_tip_y_fraction=float(
            grasp_config.get("dark_gripper_min_tip_y_fraction", 0.52)
        ),
    )
    return np.asarray(tool.center, dtype=np.float64)


def build_parser() -> argparse.ArgumentParser:
    """Build the teach-by-showing CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Keep the current TCP X/Y, command the configured fixed wrist "
            "orientation at an initial servo Z, interactively adjust XYZ "
            "and gripper width, then click the true tube axis in the D435 image"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), required=True)
    parser.add_argument("--slot", type=slot_name, required=True)
    parser.add_argument(
        "--servo-z",
        type=float,
        required=True,
        metavar="M",
        help=(
            "initial TCP Z in metres; the window can adjust it with R/V "
            "before saving the final visual-servo height"
        ),
    )
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument(
        "--vertical-down",
        action="store_true",
        help="use roll=180 deg, pitch=0 deg so TCP Z points vertically down",
    )
    orientation.add_argument(
        "--keep-current-rpy",
        action="store_true",
        help=(
            "save and reuse the operator-positioned current wrist RPY instead "
            "of the rack or vertical-down preset; requires --keep-enabled"
        ),
    )
    parser.add_argument(
        "--yaw-deg",
        type=float,
        default=-90.0,
        help=(
            "TCP yaw for vertical-down mode; physical finger zero is "
            "-90 deg because of the tool-axis offset (default: -90 deg)"
        ),
    )
    parser.add_argument(
        "--point",
        type=float,
        nargs=2,
        metavar=("U", "V"),
        default=None,
        help="non-interactive manually verified tube center in pixels",
    )
    parser.add_argument(
        "--xy-step-mm",
        type=float,
        default=1.0,
        help="TCP X/Y keyboard jog step in millimetres (default: 1.0)",
    )
    parser.add_argument(
        "--z-step-mm",
        type=float,
        default=1.0,
        help="TCP Z keyboard jog step in millimetres (default: 1.0)",
    )
    parser.add_argument(
        "--use-slot-xy",
        action="store_true",
        help=(
            "start from the selected slot's four-corner-interpolated XY "
            "instead of preserving the startup feedback XY"
        ),
    )
    parser.add_argument(
        "--yaw-step-deg",
        type=float,
        default=1.0,
        help="TCP-Z yaw keyboard jog step in degrees (default: 1.0)",
    )
    parser.add_argument(
        "--gripper-width-m",
        type=float,
        default=None,
        metavar="M",
        help=(
            "initial teaching gripper width in metres; default is the current "
            "grasp.approach_gripper_width_m value"
        ),
    )
    parser.add_argument(
        "--gripper-width-mm",
        type=float,
        default=None,
        metavar="MM",
        help=(
            "initial teaching gripper width in millimetres; easier-to-read "
            "alias for --gripper-width-m"
        ),
    )
    parser.add_argument(
        "--gripper-step-mm",
        type=float,
        default=1.0,
        metavar="MM",
        help="interactive [ and ] gripper adjustment step (default: 1 mm)",
    )
    parser.add_argument(
        "--keep-enabled",
        action="store_true",
        help=(
            "preserve the hand-positioned arm pose: do not reset or change "
            "payload, but ensure the arm is enabled in position-control mode"
        ),
    )
    parser.add_argument("--results-root", default=None)
    return parser


def _select_point(
    hardware: PiperHardware,
    camera: WristCamera,
    image: np.ndarray,
    gripper_center: np.ndarray,
    arm_config,
    grasp_config,
    xy_step_m: float,
    z_step_m: float,
    yaw_step_rad: float,
    gripper_width_m: float,
    gripper_step_m: float,
    gripper_max_width_m: float,
    gripper_force_n: float,
    gripper_tolerance_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Jog XYZ/yaw/width while viewing D435, then select the tube axis."""
    selected: list[tuple[float, float]] = []
    current_image = image
    current_gripper = np.asarray(gripper_center, dtype=np.float64)
    step_m = float(xy_step_m)
    vertical_step_m = float(z_step_m)
    step_rad = float(yaw_step_rad)
    current_gripper_width_m = float(gripper_width_m)
    commanded_pose = hardware.snapshot().tcp_pose.copy()
    command_pending = False
    last_command_at = 0.0
    last_report_at = 0.0
    command_period_s = 0.08
    live_frame_number = 0

    def on_mouse(event, x, y, flags, parameter):
        del flags, parameter
        if event == cv2.EVENT_LBUTTONDOWN:
            selected[:] = [(float(x), float(y))]

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    print(
        "Keyboard jog: a/d=X-/X+, w/s=Y+/Y-, r/v=Z+/Z-, "
        "q/e=TCP-Z yaw-/yaw+, "
        "[=gripper close, ]=gripper open, f/c=XY/yaw step finer/coarser; "
        "click tube axis; Enter=save, "
        "Backspace=clear, Esc=cancel. Click the D435 window first; "
        "keys typed in the terminal are not read. Low-latency mode sends "
        "the newest accumulated base-frame target without waiting after "
        "each key.",
        flush=True,
    )
    while True:
        # Acquire before drawing so every displayed iteration is a newly
        # delivered RealSense frame.  The old time-gated capture happened
        # after imshow and made the regular 10x10 rack look frozen while
        # interactive motion was in progress.
        live_frame = camera.capture()
        current_image = live_frame.color
        live_frame_number += 1
        canvas = current_image.copy()
        cv2.drawMarker(
            canvas,
            tuple(np.round(current_gripper).astype(int)),
            (0, 255, 255),
            cv2.MARKER_CROSS,
            22,
            2,
        )
        if selected:
            point = tuple(np.round(selected[0]).astype(int))
            cv2.drawMarker(
                canvas, point, (0, 255, 0), cv2.MARKER_CROSS, 22, 2
            )
            cv2.circle(canvas, point, 10, (0, 255, 0), 2)
        cv2.putText(
            canvas,
            "GREEN=manual tube axis  YELLOW=gripper  "
            f"XY={step_m * 1000.0:.1f}mm "
            f"Z={vertical_step_m * 1000.0:.1f}mm "
            f"yaw={np.degrees(step_rad):.1f}deg "
            f"grip={current_gripper_width_m * 1000.0:.1f}mm",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            (
                "TARGET QUEUED"
                if command_pending
                else (
                    "D435 FRAME "
                    + (
                        str(live_frame.source_frame_number)
                        if live_frame.source_frame_number is not None
                        else f"unknown / UI {live_frame_number}"
                    )
                )
            ),
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 165, 255) if command_pending else (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(10) & 0xFF
        if key in (13, 10, 32) and selected:
            if command_pending:
                hardware.command_tcp_target_nowait(commanded_pose)
                command_pending = False
            print("Waiting for the final accumulated target...", flush=True)
            hardware.move_to_tcp_target(
                commanded_pose,
                float(arm_config["motion_position_tolerance_m"]),
                float(arm_config["motion_timeout_s"]),
                stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                orientation_tolerance_rad=float(
                    arm_config["motion_orientation_tolerance_rad"]
                ),
                completion_fraction=float(arm_config["motion_completion_fraction"]),
                label="teach-by-showing final target",
            )
            cv2.destroyWindow(WINDOW_NAME)
            return (
                np.asarray(selected[0], dtype=np.float64),
                current_image,
                current_gripper.copy(),
                current_gripper_width_m,
            )
        if key in (8, 127):
            selected.clear()
        if key in (27,):
            cv2.destroyWindow(WINDOW_NAME)
            raise RuntimeError("operator cancelled teach-by-showing")
        if key in (ord("f"), ord("c")):
            step_m = max(0.00025, step_m * (0.5 if key == ord("f") else 2.0))
            step_rad = max(
                np.deg2rad(0.1),
                step_rad * (0.5 if key == ord("f") else 2.0),
            )
            vertical_step_m = max(
                0.00025,
                vertical_step_m * (0.5 if key == ord("f") else 2.0),
            )
            continue
        if key in (ord("["), ord("]")):
            direction = -1.0 if key == ord("[") else 1.0
            requested_width = float(
                np.clip(
                    current_gripper_width_m + direction * gripper_step_m,
                    0.0,
                    gripper_max_width_m,
                )
            )
            if abs(requested_width - current_gripper_width_m) > 1e-9:
                hardware.move_gripper(
                    requested_width,
                    gripper_force_n,
                    gripper_tolerance_m,
                )
                current_gripper_width_m = requested_width
                refreshed = median_observation(camera.capture_sequence(3))
                current_image = refreshed.color
                current_gripper = _teaching_gripper_center(
                    current_image, grasp_config
                )
                selected.clear()
                print(
                    "teaching gripper width=%.1f mm"
                    % (current_gripper_width_m * 1000.0),
                    flush=True,
                )
            continue
        delta = None
        if key == ord("a"):
            delta = np.asarray([-step_m, 0.0], dtype=np.float64)
        elif key == ord("d"):
            delta = np.asarray([step_m, 0.0], dtype=np.float64)
        elif key == ord("w"):
            delta = np.asarray([0.0, step_m], dtype=np.float64)
        elif key == ord("s"):
            delta = np.asarray([0.0, -step_m], dtype=np.float64)
        if delta is not None:
            commanded_pose[:2] += delta
            command_pending = True
            selected.clear()
        elif key in (ord("r"), ord("v")):
            commanded_pose[2] += (
                vertical_step_m if key == ord("r") else -vertical_step_m
            )
            command_pending = True
            selected.clear()
        elif key in (ord("q"), ord("e")):
            commanded_pose[5] += step_rad if key == ord("e") else -step_rad
            command_pending = True
            selected.clear()

        now = time.monotonic()
        if command_pending and now - last_command_at >= command_period_s:
            hardware.command_tcp_target_nowait(commanded_pose)
            command_pending = False
            last_command_at = now
        if now - last_report_at >= 0.3 and key in (
            ord("a"),
            ord("d"),
            ord("w"),
            ord("s"),
            ord("r"),
            ord("v"),
            ord("q"),
            ord("e"),
        ):
            print(
                "queued base target: X=%.3f Y=%.3f Z=%.3f mm, yaw=%.2f deg"
                % (
                    commanded_pose[0] * 1000.0,
                    commanded_pose[1] * 1000.0,
                    commanded_pose[2] * 1000.0,
                    np.degrees(commanded_pose[5]),
                ),
                flush=True,
            )
            last_report_at = now
def _automatic_center(image: np.ndarray, taught_center: np.ndarray, config):
    """Run the normal local detector beside the manual ground truth."""
    perception = config["perception"]
    local = config["grasp"]["local_servo"]
    observation = detect_local_tube_center(
        image,
        tuple(taught_center),
        max(14, int(config["grasp"]["identity_refine_radius_px"])),
        perception["tube_hue_ranges"],
        int(perception["tube_min_saturation"]),
        float(perception["tube_hough_param1"]),
        float(perception["tube_hough_param2"]),
        int(local["tube_min_radius_px"]),
        int(local["tube_max_radius_px"]),
    )
    return np.asarray(observation.center, dtype=np.float64)


def _save_overlay(
    path: Path,
    image: np.ndarray,
    taught: np.ndarray,
    detected: np.ndarray,
    gripper: np.ndarray,
) -> None:
    """Save all three centers so the calibration can be audited visually."""
    canvas = image.copy()
    for center, color, label in (
        (taught, (0, 255, 0), "MANUAL TRUE CENTER"),
        (detected, (0, 0, 255), "AUTOMATIC CENTER"),
        (gripper, (0, 255, 255), "GRIPPER CENTER"),
    ):
        point = tuple(np.round(center).astype(int))
        cv2.drawMarker(canvas, point, color, cv2.MARKER_CROSS, 20, 2)
        cv2.putText(
            canvas,
            label,
            (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), canvas)


def run(arguments: argparse.Namespace) -> int:
    """Correct wrist posture, collect one manual target, and save its bias."""
    config = load_config(arguments.config)
    arm = config["arm"]
    camera_config = config["camera"]
    grasp = config["grasp"]
    gripper = config["gripper"]
    box = (config["rack_teaching"].get("boxes") or {}).get(str(arguments.box))
    if not isinstance(box, dict):
        raise RuntimeError(f"box {arguments.box} has no rack teaching")
    locked_rpy = np.asarray(box.get("diagonal_rpy"), dtype=np.float64)
    if not arguments.keep_current_rpy and (
        locked_rpy.shape != (3,) or not np.isfinite(locked_rpy).all()
    ):
        raise RuntimeError(f"box {arguments.box} has no valid diagonal RPY")
    if arguments.vertical_down:
        # With Rz(yaw) Ry(pitch) Rx(roll), [pi, 0, yaw] maps TCP +Z to
        # base -Z exactly while yaw sets the horizontal diagonal direction.
        locked_rpy = np.asarray(
            [np.pi, 0.0, np.deg2rad(float(arguments.yaw_deg))],
            dtype=np.float64,
        )
    if not 0.05 < float(arguments.servo_z) < 0.6:
        raise RuntimeError("--servo-z must be between 0.05 and 0.6 m")
    if not 0.0 < float(arguments.xy_step_mm) <= 20.0:
        raise RuntimeError("--xy-step-mm must be between 0 and 20 mm")
    if not 0.0 < float(arguments.z_step_mm) <= 20.0:
        raise RuntimeError("--z-step-mm must be between 0 and 20 mm")
    if not 0.0 < float(arguments.yaw_step_deg) <= 20.0:
        raise RuntimeError("--yaw-step-deg must be between 0 and 20 degrees")
    if not 0.0 < float(arguments.gripper_step_mm) <= 10.0:
        raise RuntimeError("--gripper-step-mm must be between 0 and 10 mm")
    if not -360.0 <= float(arguments.yaw_deg) <= 360.0:
        raise RuntimeError("--yaw-deg must be between -360 and 360 degrees")
    if arguments.keep_current_rpy and not arguments.keep_enabled:
        raise RuntimeError("--keep-current-rpy requires --keep-enabled")
    if (
        arguments.gripper_width_m is not None
        and arguments.gripper_width_mm is not None
    ):
        raise RuntimeError(
            "use only one of --gripper-width-m and --gripper-width-mm"
        )

    hardware = PiperHardware(str(arm["channel"]), with_gripper=True)
    camera = WristCamera(
        serial=str(camera_config["serial"]),
        width=int(camera_config["width"]),
        height=int(camera_config["height"]),
        fps=int(camera_config["fps"]),
        warmup_frames=int(camera_config["warmup_frames"]),
        # Manual tube-axis teaching only consumes RGB.  On this D435/host,
        # opening the synchronized depth stream can leave the RGB member of
        # the frameset frozen while depth continues to advance.  A color-only
        # pipeline also lowers USB load and guarantees that interactive jogs
        # are shown from fresh hardware frames.
        with_depth=False,
        auto_exposure=camera_config.get("auto_exposure"),
        exposure=camera_config.get("exposure"),
        gain=camera_config.get("gain"),
    )
    try:
        hardware.connect()
        if arguments.keep_enabled:
            print(
                "Teach-by-showing: preserving the hand-positioned pose "
                "(no controller reset or payload change)...",
                flush=True,
            )
            hardware.prepare_gripper_without_reset(
                int(arm["speed_percent"]),
            )
        else:
            hardware.prepare_gripper(
                int(arm["speed_percent"]),
                payload_level=str(arm.get("payload", "half")),
                reset_controller=bool(arm.get("startup_reset", False)),
            )
        teaching_gripper_width_m = float(
            arguments.gripper_width_mm / 1000.0
            if arguments.gripper_width_mm is not None
            else (
                grasp["approach_gripper_width_m"]
                if arguments.gripper_width_m is None
                else arguments.gripper_width_m
            )
        )
        maximum_gripper_width_m = float(gripper["open_m"])
        if not 0.0 <= teaching_gripper_width_m <= maximum_gripper_width_m:
            raise RuntimeError(
                "initial gripper width must be between 0 and "
                f"{maximum_gripper_width_m * 1000.0:.1f} mm"
            )
        print(
            "Setting teaching gripper width before arm motion: %.1f mm"
            % (teaching_gripper_width_m * 1000.0),
            flush=True,
        )
        hardware.move_gripper(
            teaching_gripper_width_m,
            float(gripper["force_n"]),
            float(grasp["approach_gripper_tolerance_m"]),
        )
        before = hardware.snapshot().tcp_pose
        if arguments.keep_current_rpy:
            locked_rpy = before[3:].copy()
            print(
                "Teach-by-showing: preserving operator-positioned current "
                "RPY=%s" % np.round(locked_rpy, 6).tolist(),
                flush=True,
            )
        corrected = before.copy()
        if arguments.use_slot_xy:
            slot_pose = interpolate_pregrasp_pose(
                box,
                arguments.slot,
                float(config["rack_teaching"]["orientation_tolerance_rad"]),
            )
            corrected[:2] = slot_pose[:2]
            print(
                "Teach-by-showing: using four-corner slot XY for "
                f"{arguments.box}:{arguments.slot} -> "
                "[%.6f, %.6f] m"
                % (corrected[0], corrected[1]),
                flush=True,
            )
        corrected[2] = float(arguments.servo_z)
        corrected[3:] = locked_rpy
        print(
            "Correcting posture while preserving current TCP XY: "
            "XY=[%.6f, %.6f] m Z=%.6f m RPY=%s"
            % (
                corrected[0],
                corrected[1],
                corrected[2],
                np.round(locked_rpy, 6).tolist(),
            ),
            flush=True,
        )
        hardware.move_to_tcp_target(
            corrected,
            float(arm["motion_position_tolerance_m"]),
            float(arm["motion_timeout_s"]),
            stable_delta_m=float(arm["motion_stable_delta_m"]),
            orientation_tolerance_rad=min(
                float(arm["motion_orientation_tolerance_rad"]),
                float(grasp["ik_orientation_tolerance_rad"]),
            ),
            completion_fraction=float(arm["motion_completion_fraction"]),
            label="teach-by-showing posture correction",
            linear=False,
        )
        latest_snapshot = hardware.snapshot()
        latest = latest_snapshot.tcp_pose
        orientation_error = rotation_error_rad(latest[3:], locked_rpy)
        if orientation_error > float(grasp["ik_orientation_tolerance_rad"]):
            raise RuntimeError(
                "corrected wrist orientation was not reached: "
                f"error={orientation_error:.6f} rad"
            )
        camera.start()
        frame = median_observation(
            camera.capture_sequence(max(3, int(camera_config["median_frames"])))
        )
        gripper_center = _teaching_gripper_center(frame.color, grasp)
        if arguments.point is not None:
            taught_center = np.asarray(arguments.point, dtype=np.float64)
        else:
            (
                taught_center,
                current_image,
                gripper_center,
                teaching_gripper_width_m,
            ) = _select_point(
                hardware,
                camera,
                frame.color,
                gripper_center,
                arm,
                grasp,
                float(arguments.xy_step_mm) / 1000.0,
                float(arguments.z_step_mm) / 1000.0,
                np.deg2rad(float(arguments.yaw_step_deg)),
                teaching_gripper_width_m,
                float(arguments.gripper_step_mm) / 1000.0,
                maximum_gripper_width_m,
                float(gripper["force_n"]),
                float(grasp["approach_gripper_tolerance_m"]),
            )
            frame = type(frame)(
                color=current_image,
                depth_m=frame.depth_m,
                timestamp=frame.timestamp,
            )
        latest_snapshot = hardware.snapshot()
        latest = latest_snapshot.tcp_pose
        saved_servo_rpy = latest[3:].copy()
        height, width = frame.color.shape[:2]
        if not (0 <= taught_center[0] < width and 0 <= taught_center[1] < height):
            raise RuntimeError("taught tube center is outside the D435 image")
        detected_center = _automatic_center(frame.color, taught_center, config)
        bias = taught_center - detected_center

        save_teach_by_showing(
            arguments.config,
            config,
            arguments.box,
            arguments.slot,
            float(latest[2]),
            latest.tolist(),
            detected_center.tolist(),
            taught_center.tolist(),
            gripper_center.tolist(),
            servo_rpy=saved_servo_rpy.tolist(),
            approach_gripper_width_m=teaching_gripper_width_m,
            joint_rad=latest_snapshot.joint_rad.tolist(),
        )
        output = new_run_directory(
            arguments.results_root or config["results_root"]
        )
        overlay = output / (
            f"box{arguments.box}_{arguments.slot}_teach_by_showing.png"
        )
        _save_overlay(
            overlay,
            frame.color,
            taught_center,
            detected_center,
            gripper_center,
        )
        print("Teach-by-showing saved", flush=True)
        print(f"corrected_tcp_pose={latest.tolist()}", flush=True)
        print(f"manual_true_center_px={taught_center.tolist()}", flush=True)
        print(f"automatic_center_px={detected_center.tolist()}", flush=True)
        print(f"center_bias_px={bias.tolist()}", flush=True)
        print(f"gripper_center_px={gripper_center.tolist()}", flush=True)
        print(f"saved_servo_rpy={saved_servo_rpy.tolist()}", flush=True)
        print(
            f"saved_joint_rad={latest_snapshot.joint_rad.tolist()}",
            flush=True,
        )
        print(
            f"approach_gripper_width_m={teaching_gripper_width_m:.6f}",
            flush=True,
        )
        print(f"overlay={overlay}", flush=True)
        return 0
    finally:
        camera.stop()
        if hardware.connected:
            hardware.disconnect()


def main() -> int:
    """CLI entry point."""
    try:
        return run(build_parser().parse_args())
    except Exception as error:
        print(f"Teach-by-showing FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
