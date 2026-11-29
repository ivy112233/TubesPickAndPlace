"""Direct D435-only high XY visual alignment for one occupied tube."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .cli_arguments import slot_name
from .configuration import DEFAULT_CONFIG, load_config
from .result_directories import new_run_directory
from .overlay import draw_detection_overlay
from .perception import (
    WristSceneDetector,
    detect_gripper_center,
    median_observation,
)
from .piper_hardware import PiperHardware, XYMotionRejectedError
from .visual_servo import OnlineImageJacobian, track_target_center
from .wrist_camera import WristCamera


def build_parser() -> argparse.ArgumentParser:
    """Build the high-only alignment CLI."""
    parser = argparse.ArgumentParser(
        description="Align one occupied D435 tube center to the gripper at fixed Z"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), default=1)
    parser.add_argument("--slot", type=slot_name, default="E5")
    parser.add_argument("--results-root", default=None)
    return parser


def _new_run_directory(root: str | Path) -> Path:
    return new_run_directory(root)


def _draw_alignment(
    image: np.ndarray,
    target_center: np.ndarray,
    gripper_center: np.ndarray,
    label: str,
    condition_number: float | None,
) -> np.ndarray:
    canvas = image.copy()
    target = tuple(np.round(target_center).astype(int))
    gripper = tuple(np.round(gripper_center).astype(int))
    cv2.drawMarker(canvas, target, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.drawMarker(canvas, gripper, (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.arrowedLine(canvas, target, gripper, (0, 255, 255), 2)
    error = float(np.linalg.norm(gripper_center - target_center))
    cv2.putText(
        canvas,
        f"{label} error={error:.2f}px cond={condition_number}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _capture_after_motion(camera: WristCamera):
    frames = camera.capture_sequence(3)
    return frames[-1]


def _move_and_measure(
    hardware: PiperHardware,
    camera: WristCamera,
    current_frame,
    target_center: np.ndarray,
    command_xy: np.ndarray,
    locked_tcp_pose: np.ndarray,
    arm_config,
    servo_config,
):
    before_tcp, after_tcp = hardware.move_xy(
        command_xy,
        float(arm_config["motion_position_tolerance_m"]),
        float(arm_config["motion_completion_fraction"]),
        float(arm_config["motion_timeout_s"]),
        stable_delta_m=float(arm_config["motion_stable_delta_m"]),
        orientation_tolerance_rad=float(
            arm_config["motion_orientation_tolerance_rad"]
        ),
        locked_tcp_pose=locked_tcp_pose,
    )
    after_frame = _capture_after_motion(camera)
    track = track_target_center(
        current_frame.color,
        after_frame.color,
        target_center,
        int(servo_config["target_flow_roi_radius_px"]),
        int(servo_config["target_flow_min_points"]),
        float(servo_config["target_flow_max_jump_px"]),
        float(servo_config["target_flow_lk_error_max"]),
    )
    return (
        after_frame,
        track.center,
        after_tcp[:2] - before_tcp[:2],
        track.delta,
        track.points,
        after_tcp,
    )


def _return_to_seed_and_measure(
    hardware: PiperHardware,
    camera: WristCamera,
    current_frame,
    target_center: np.ndarray,
    seed: np.ndarray,
    arm_config,
    servo_config,
):
    before_tcp = hardware.snapshot().tcp_pose
    hardware.move_to_joint_target(
        seed,
        float(arm_config["joint_tolerance_rad"]),
        float(arm_config["joint_timeout_s"]),
    )
    after_tcp = hardware.snapshot().tcp_pose
    after_frame = _capture_after_motion(camera)
    track = track_target_center(
        current_frame.color,
        after_frame.color,
        target_center,
        int(servo_config["target_flow_roi_radius_px"]),
        int(servo_config["target_flow_min_points"]),
        float(servo_config["target_flow_max_jump_px"]),
        float(servo_config["target_flow_lk_error_max"]),
    )
    return (
        after_frame,
        track.center,
        after_tcp[:2] - before_tcp[:2],
        track.delta,
        track.points,
        after_tcp,
    )


def outward_probe_commands(probe_m: float) -> tuple[np.ndarray, ...]:
    """Return three rank-two probes that never command inward base X."""
    probe = float(probe_m)
    if not np.isfinite(probe) or probe <= 0.0:
        raise ValueError("probe distance must be positive and finite")
    return (
        np.asarray([probe, 0.0], dtype=np.float64),
        np.asarray([0.0, probe], dtype=np.float64),
        np.asarray([0.0, -probe], dtype=np.float64),
    )


def _append_trace(writer, phase, target, gripper, command, actual, visual, tcp, jacobian):
    error = gripper - target
    writer.writerow(
        {
            "timestamp": time.monotonic(),
            "phase": phase,
            "target_u": target[0],
            "target_v": target[1],
            "gripper_u": gripper[0],
            "gripper_v": gripper[1],
            "error_u": error[0],
            "error_v": error[1],
            "error_norm": np.linalg.norm(error),
            "command_x_m": command[0],
            "command_y_m": command[1],
            "actual_x_m": actual[0],
            "actual_y_m": actual[1],
            "visual_du_px": visual[0],
            "visual_dv_px": visual[1],
            "tcp_x_m": tcp[0],
            "tcp_y_m": tcp[1],
            "tcp_z_m": tcp[2],
            "jacobian_condition": jacobian.condition_number,
        }
    )


def run(arguments: argparse.Namespace) -> int:
    """Run one real high-only D435 alignment and leave the arm aligned."""
    config = load_config(arguments.config)
    camera_config = config["camera"]
    arm_config = config["arm"]
    gripper_config = config["gripper"]
    perception_config = config["perception"]
    servo_config = config["servo"]
    seed = np.asarray(config["survey_seed"]["joint_rad"], dtype=np.float64)
    if seed.shape != (6,) or not np.isfinite(seed).all():
        raise RuntimeError("survey seed is missing; run capture_seed first")
    run_directory = _new_run_directory(
        arguments.results_root or config["results_root"]
    )
    result = {
        "outcome": "FAIL",
        "mode": "d435-wrist-high-only",
        "box": arguments.box,
        "slot": arguments.slot,
        "reason": None,
    }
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
    hardware = PiperHardware(str(arm_config["channel"]), with_gripper=True)
    latest_frame = None
    target_center = None
    gripper_center = None
    gripper_prepared = False
    gripper_is_open = False
    trace_fields = (
        "timestamp",
        "phase",
        "target_u",
        "target_v",
        "gripper_u",
        "gripper_v",
        "error_u",
        "error_v",
        "error_norm",
        "command_x_m",
        "command_y_m",
        "actual_x_m",
        "actual_y_m",
        "visual_du_px",
        "visual_dv_px",
        "tcp_x_m",
        "tcp_y_m",
        "tcp_z_m",
        "jacobian_condition",
    )
    try:
        hardware.connect()
        hardware.prepare_gripper(
            int(arm_config["speed_percent"]),
            payload_level=str(arm_config.get("payload", "half")),
            reset_controller=bool(arm_config.get("startup_reset", False)),
        )
        gripper_prepared = True
        print("Moving to saved D435 survey seed...", flush=True)
        hardware.move_to_joint_target(
            seed,
            float(arm_config["joint_tolerance_rad"]),
            float(arm_config["joint_timeout_s"]),
        )
        print("Survey seed verified", flush=True)
        locked_tcp_pose = hardware.snapshot().tcp_pose
        camera.start()
        open_width = hardware.move_gripper(
            float(gripper_config["open_m"]),
            float(gripper_config["force_n"]),
            float(gripper_config["open_tolerance_m"]),
        )
        gripper_is_open = True
        open_frame = median_observation(
            camera.capture_sequence(int(camera_config["median_frames"]))
        )
        closed_width = hardware.move_gripper(
            float(gripper_config["initialization_closed_m"]),
            float(gripper_config["force_n"]),
            float(gripper_config["closed_tolerance_m"]),
        )
        gripper_is_open = False
        closed_frame = median_observation(
            camera.capture_sequence(int(camera_config["median_frames"]))
        )
        cv2.imwrite(str(run_directory / "wrist_open.png"), open_frame.color)
        cv2.imwrite(str(run_directory / "wrist_closed.png"), closed_frame.color)
        tool = detect_gripper_center(
            open_frame.color,
            closed_frame.color,
            int(perception_config["tool_min_component_area"]),
            str(perception_config["tool_distal_image_side"]),
        )
        scene = WristSceneDetector(perception_config).detect(closed_frame)
        selected = scene.grids[arguments.box].slots[arguments.slot]
        if not selected.occupied:
            raise RuntimeError(
                f"selected source {arguments.box}:{arguments.slot} is not occupied"
            )
        initial_overlay = draw_detection_overlay(
            closed_frame.color,
            scene,
            tool,
            arguments.box,
            arguments.slot,
        )
        cv2.imwrite(str(run_directory / "initial_overlay.png"), initial_overlay)
        hardware.move_gripper(
            float(gripper_config["open_m"]),
            float(gripper_config["force_n"]),
            float(gripper_config["open_tolerance_m"]),
        )
        gripper_is_open = True
        latest_frame = _capture_after_motion(camera)
        gripper_center = np.asarray(tool.center, dtype=np.float64)
        initial_target = np.asarray(selected.tube_center, dtype=np.float64)
        initial_track = track_target_center(
            closed_frame.color,
            latest_frame.color,
            initial_target,
            int(servo_config["target_flow_roi_radius_px"]),
            int(servo_config["target_flow_min_points"]),
            float(servo_config["target_flow_max_jump_px"]),
            float(servo_config["target_flow_lk_error_max"]),
        )
        target_center = initial_track.center
        print(
            "Wrist initialization verified: target=(%.2f, %.2f), "
            "gripper=(%.2f, %.2f), widths=%.4f/%.4f m"
            % (
                target_center[0],
                target_center[1],
                gripper_center[0],
                gripper_center[1],
                open_width,
                closed_width,
            ),
            flush=True,
        )
        jacobian = OnlineImageJacobian(
            float(servo_config["jacobian_condition_max"])
        )
        probe = float(servo_config["probe_xy_m"])
        probes = outward_probe_commands(probe)
        with (run_directory / "servo_trace.csv").open(
            "w", newline="", encoding="utf-8"
        ) as trace_stream:
            writer = csv.DictWriter(trace_stream, fieldnames=trace_fields)
            writer.writeheader()
            print(
                "Running outward D435 XY probes with "
                "joint-space seed returns...",
                flush=True,
            )
            for command in probes:
                (
                    latest_frame,
                    target_center,
                    actual,
                    visual,
                    points,
                    tcp,
                ) = _move_and_measure(
                    hardware,
                    camera,
                    latest_frame,
                    target_center,
                    command,
                    locked_tcp_pose,
                    arm_config,
                    servo_config,
                )
                jacobian.add(actual, visual)
                _append_trace(
                    writer,
                    "PROBE_OUT",
                    target_center,
                    gripper_center,
                    command,
                    actual,
                    visual,
                    tcp,
                    jacobian,
                )
                trace_stream.flush()
                print(
                    "probe out actual=[%.5f, %.5f] m visual=[%.2f, %.2f] px "
                    "points=%d cond=%s"
                    % (
                        actual[0],
                        actual[1],
                        visual[0],
                        visual[1],
                        points,
                        jacobian.condition_number,
                    ),
                    flush=True,
                )
                (
                    latest_frame,
                    target_center,
                    actual,
                    visual,
                    points,
                    tcp,
                ) = _return_to_seed_and_measure(
                    hardware,
                    camera,
                    latest_frame,
                    target_center,
                    seed,
                    arm_config,
                    servo_config,
                )
                jacobian.add(actual, visual)
                _append_trace(
                    writer,
                    "PROBE_RETURN",
                    target_center,
                    gripper_center,
                    -command,
                    actual,
                    visual,
                    tcp,
                    jacobian,
                )
                trace_stream.flush()
                print(
                    "seed return actual=[%.5f, %.5f] m "
                    "visual=[%.2f, %.2f] px points=%d cond=%s"
                    % (
                        actual[0],
                        actual[1],
                        visual[0],
                        visual[1],
                        points,
                        jacobian.condition_number,
                    ),
                    flush=True,
                )
            if not jacobian.valid:
                raise RuntimeError(
                    f"D435 image Jacobian is ill-conditioned: "
                    f"{jacobian.condition_number}"
                )
            print(
                f"D435 Jacobian verified: condition={jacobian.condition_number:.3f}",
                flush=True,
            )
            stable = 0
            final_error = None
            for step_index in range(int(servo_config["maximum_steps"])):
                desired = gripper_center - target_center
                error_norm = float(np.linalg.norm(desired))
                final_error = error_norm
                if error_norm <= float(servo_config["alignment_tolerance_px"]):
                    stable += 1
                    if stable >= int(servo_config["alignment_stable_frames"]):
                        break
                    next_frame = camera.capture()
                    track = track_target_center(
                        latest_frame.color,
                        next_frame.color,
                        target_center,
                        int(servo_config["target_flow_roi_radius_px"]),
                        int(servo_config["target_flow_min_points"]),
                        float(servo_config["target_flow_max_jump_px"]),
                        float(servo_config["target_flow_lk_error_max"]),
                    )
                    target_center = track.center
                    latest_frame = next_frame
                    continue
                stable = 0
                if error_norm <= float(servo_config["fine_error_px"]):
                    step_max = float(servo_config["fine_step_m"])
                elif error_norm <= float(servo_config["medium_error_px"]):
                    step_max = float(servo_config["medium_step_m"])
                else:
                    step_max = float(servo_config["coarse_step_m"])
                candidates = jacobian.axis_aligned_motion_candidates(
                    desired,
                    float(servo_config["jacobian_damping"]),
                    step_max,
                )
                rejection_messages = []
                used_fallback = False
                for candidate_index, command in enumerate(candidates):
                    try:
                        (
                            latest_frame,
                            target_center,
                            actual,
                            visual,
                            points,
                            tcp,
                        ) = _move_and_measure(
                            hardware,
                            camera,
                            latest_frame,
                            target_center,
                            command,
                            locked_tcp_pose,
                            arm_config,
                            servo_config,
                        )
                        used_fallback = candidate_index > 0
                        break
                    except XYMotionRejectedError as error:
                        rejection_messages.append(str(error))
                        actual = error.latest[:2] - error.before[:2]
                        _append_trace(
                            writer,
                            "ALIGN_REJECTED",
                            target_center,
                            gripper_center,
                            command,
                            actual,
                            np.zeros(2, dtype=np.float64),
                            error.latest,
                            jacobian,
                        )
                        trace_stream.flush()
                        axis = "X" if abs(command[0]) > 0.0 else "Y"
                        sign = "+" if float(np.sum(command)) > 0.0 else "-"
                        print(
                            f"align {axis}{sign} rejected at local reach "
                            "boundary; trying alternate axis",
                            flush=True,
                        )
                else:
                    raise RuntimeError(
                        "all axis-aligned visual commands were rejected: "
                        + " | ".join(rejection_messages)
                    )
                jacobian.add(actual, visual)
                _append_trace(
                    writer,
                    "ALIGN_FALLBACK" if used_fallback else "ALIGN",
                    target_center,
                    gripper_center,
                    command,
                    actual,
                    visual,
                    tcp,
                    jacobian,
                )
                trace_stream.flush()
                print(
                    "align step=%d error=%.2f px command=[%.5f, %.5f] m "
                    "target=[%.2f, %.2f] points=%d"
                    % (
                        step_index + 1,
                        np.linalg.norm(gripper_center - target_center),
                        command[0],
                        command[1],
                        target_center[0],
                        target_center[1],
                        points,
                    ),
                    flush=True,
                )
            else:
                raise RuntimeError("high XY alignment exceeded maximum steps")
        final_tcp = hardware.snapshot().tcp_pose
        final_overlay = _draw_alignment(
            latest_frame.color,
            target_center,
            gripper_center,
            f"ALIGNED {arguments.box}:{arguments.slot}",
            jacobian.condition_number,
        )
        cv2.imwrite(str(run_directory / "aligned_overlay.png"), final_overlay)
        result.update(
            {
                "outcome": "PASS",
                "reason": None,
                "target_center_px": target_center.tolist(),
                "gripper_center_px": gripper_center.tolist(),
                "final_error_px": final_error,
                "final_tcp_pose": final_tcp.tolist(),
                "jacobian": jacobian.matrix.tolist(),
                "jacobian_condition": jacobian.condition_number,
            }
        )
        print(f"D435 high alignment PASS: {run_directory}", flush=True)
        print(f"final visual error={final_error:.3f} px", flush=True)
        return 0
    except Exception as error:
        result["reason"] = str(error)
        if latest_frame is not None and target_center is not None and gripper_center is not None:
            failure_overlay = _draw_alignment(
                latest_frame.color,
                target_center,
                gripper_center,
                "ALIGNMENT FAILED",
                None,
            )
            cv2.imwrite(str(run_directory / "failure_overlay.png"), failure_overlay)
        print(f"D435 high alignment FAIL: {run_directory}", flush=True)
        print(str(error), flush=True)
        return 1
    finally:
        (run_directory / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        camera.stop()
        if gripper_prepared and not gripper_is_open:
            try:
                hardware.move_gripper(
                    float(gripper_config["open_m"]),
                    float(gripper_config["force_n"]),
                    float(gripper_config["open_tolerance_m"]),
                )
            except Exception as error:
                print(f"final gripper reopen failed: {error}", flush=True)
        hardware.disconnect()


def main() -> int:
    """CLI entry point."""
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
