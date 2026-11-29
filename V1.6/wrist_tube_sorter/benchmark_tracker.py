"""Benchmark calibration-free TAPIR before using it around live hardware."""

from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np

from .learned_tracker import DEFAULT_TAPIR_CHECKPOINT, TapirPointTracker
from .configuration import DEFAULT_CONFIG, load_config
from .wrist_camera import WristCamera


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "load causal BootsTAPIR on CUDA and verify per-frame inference speed; "
            "this command never connects to or moves the robot"
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_TAPIR_CHECKPOINT),
    )
    parser.add_argument("--image", default=None)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--minimum-fps", type=float, default=15.0)
    parser.add_argument("--input-height", type=int, default=320)
    parser.add_argument("--input-width", type=int, default=320)
    parser.add_argument("--live-camera", action="store_true")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    return parser


def _benchmark_image(path: str | None) -> np.ndarray:
    if path is not None:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"benchmark image could not be read: {path}")
        return image
    image = np.full((480, 640, 3), 35, dtype=np.uint8)
    for row in range(10):
        for column in range(10):
            center = (190 + 20 * column, 140 + 20 * row)
            cv2.circle(image, center, 8, (0, 0, 210), 2)
            cv2.circle(image, center, 4, (25, 25, 25), -1)
    return image


def main() -> int:
    arguments = build_parser().parse_args()
    if arguments.frames < 3 or arguments.warmup_frames < 1:
        raise RuntimeError("benchmark frames must be >=3 and warmup frames >=1")
    if arguments.minimum_fps <= 0.0:
        raise RuntimeError("--minimum-fps must be positive")
    camera = None
    if arguments.live_camera:
        config = load_config(arguments.config)
        camera_config = config["camera"]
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
        camera.start()
        image = camera.capture().color
    else:
        image = _benchmark_image(arguments.image)
    center = np.asarray(
        [0.5 * (image.shape[1] - 1), 0.5 * (image.shape[0] - 1)],
        dtype=np.float64,
    )
    tracker = TapirPointTracker(
        arguments.checkpoint,
        {
            "device": "cuda",
            "input_height": arguments.input_height,
            "input_width": arguments.input_width,
            "query_ring_points": 16,
            "minimum_visible_points": 6,
            "benchmark_warmup_frames": arguments.warmup_frames,
            "benchmark_frames": arguments.frames,
            "minimum_fps": arguments.minimum_fps,
        },
    )
    try:
        fps = tracker.initialize(image, center, 8.0, run_benchmark=True)
        live_fps = None
        if camera is not None:
            tracker.torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(arguments.frames):
                live_frame = camera.capture().color
                tensor = tracker._frame_tensor(live_frame)
                tracker._predict_tensor(tensor)
                tracker.torch.cuda.synchronize()
            live_fps = arguments.frames / max(
                time.perf_counter() - started,
                1e-9,
            )
            if live_fps < arguments.minimum_fps:
                raise RuntimeError(
                    "combined D435 + TAPIR benchmark failed: %.2f FPS < %.2f FPS"
                    % (live_fps, arguments.minimum_fps)
                )
    finally:
        if camera is not None:
            camera.stop()
    print(
        json.dumps(
            {
                "outcome": "PASS",
                "device": tracker.device_description,
                "input": [tracker.model_width, tracker.model_height],
                "queries": len(tracker.initial_points),
                "measured_fps": fps,
                "minimum_fps": arguments.minimum_fps,
                "peak_cuda_memory_mb": tracker.last_peak_memory_mb,
                "live_camera_fps": live_fps,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
