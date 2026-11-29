"""Run wrist-only step A and save the complete center overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .cli_arguments import slot_name
from .configuration import DEFAULT_CONFIG, load_config
from .result_directories import new_run_directory
from .overlay import draw_detection_overlay, save_detection_json
from .perception import (
    WristSceneDetector,
    detect_gripper_center,
    median_observation,
)
from .piper_hardware import PiperHardware
from .wrist_camera import WristCamera


def build_parser() -> argparse.ArgumentParser:
    """Build the step-A preview CLI."""
    parser = argparse.ArgumentParser(
        description="Extract all D435 tube centers and the markerless gripper center"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), default=1)
    parser.add_argument("--slot", type=slot_name, default="E5")
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--show", action="store_true")
    return parser


def _new_run_directory(root: str | Path) -> Path:
    return new_run_directory(root)


def run(arguments: argparse.Namespace) -> int:
    """Execute the D435 open/closed initialization and scene overlay."""
    config = load_config(arguments.config)
    camera_config = config["camera"]
    arm_config = config["arm"]
    gripper_config = config["gripper"]
    perception_config = config["perception"]
    root = arguments.results_root or config["results_root"]
    run_directory = _new_run_directory(root)
    hardware = PiperHardware(
        channel=str(arm_config["channel"]),
        with_gripper=True,
    )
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
    gripper_prepared = False
    gripper_restored_open = False
    try:
        hardware.connect()
        snapshot = hardware.snapshot()
        hardware.prepare_gripper(
            int(arm_config["speed_percent"]),
            payload_level=str(arm_config.get("payload", "half")),
            reset_controller=bool(arm_config.get("startup_reset", False)),
        )
        gripper_prepared = True
        camera.start()
        open_width = hardware.move_gripper(
            float(gripper_config["open_m"]),
            float(gripper_config["force_n"]),
            float(gripper_config["open_tolerance_m"]),
        )
        open_frames = camera.capture_sequence(int(camera_config["median_frames"]))
        open_frame = median_observation(open_frames)
        closed_width = hardware.move_gripper(
            float(gripper_config["initialization_closed_m"]),
            float(gripper_config["force_n"]),
            float(gripper_config["closed_tolerance_m"]),
        )
        closed_frames = camera.capture_sequence(int(camera_config["median_frames"]))
        closed_frame = median_observation(closed_frames)
        cv2.imwrite(str(run_directory / "wrist_open.png"), open_frame.color)
        cv2.imwrite(str(run_directory / "wrist_closed.png"), closed_frame.color)
        tool = detect_gripper_center(
            open_frame.color,
            closed_frame.color,
            min_component_area=int(perception_config["tool_min_component_area"]),
            distal_side=str(perception_config["tool_distal_image_side"]),
        )
        scene = WristSceneDetector(perception_config).detect(closed_frame)
        overlay = draw_detection_overlay(
            closed_frame.color,
            scene,
            tool,
            arguments.box,
            arguments.slot,
        )
        cv2.imwrite(str(run_directory / "wrist_detection_overlay.png"), overlay)
        save_detection_json(
            run_directory / "detections.json",
            scene,
            tool,
            {
                "camera_serial": str(camera_config["serial"]),
                "selected_box": arguments.box,
                "selected_slot": arguments.slot,
                "joint_rad": snapshot.joint_rad.tolist(),
                "tcp_pose": snapshot.tcp_pose.tolist(),
                "gripper_open_feedback_m": open_width,
                "gripper_closed_feedback_m": closed_width,
            },
        )
        hardware.move_gripper(
            float(gripper_config["open_m"]),
            float(gripper_config["force_n"]),
            float(gripper_config["open_tolerance_m"]),
        )
        gripper_restored_open = True
        if arguments.show:
            cv2.imshow("wrist-only step A", overlay)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        print(f"D435 center extraction PASS: {run_directory}", flush=True)
        print(
            f"tubes={scene.occupied_count}, gripper_center={tool.center}, "
            f"confidence={tool.confidence:.3f}",
            flush=True,
        )
        selected_grid = scene.grids[arguments.box]
        print(
            "tube centers: hough=%d, lattice+dark=%d, lattice-only=%d"
            % (
                sum(slot.local_score >= 0.99 for slot in selected_grid.slots.values()),
                sum(
                    0.79 <= slot.local_score < 0.99
                    for slot in selected_grid.slots.values()
                ),
                sum(
                    0.64 <= slot.local_score < 0.79
                    for slot in selected_grid.slots.values()
                ),
            ),
            flush=True,
        )
        return 0
    except Exception as error:
        print(f"D435 center extraction FAIL: {run_directory}", flush=True)
        print(str(error), flush=True)
        return 1
    finally:
        camera.stop()
        if gripper_prepared and not gripper_restored_open:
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
