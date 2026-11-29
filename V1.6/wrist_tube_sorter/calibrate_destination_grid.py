"""Interactively calibrate a fixed 10x10 destination grid quadrilateral."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .configuration import (
    DEFAULT_CONFIG,
    load_config,
    save_destination_grid_corners,
)
from .perception import (
    median_observation,
    order_quadrilateral,
    project_grid_centers,
)
from .wrist_camera import WristCamera
from .result_directories import new_run_directory


def build_parser() -> argparse.ArgumentParser:
    """Build the four-click destination-grid calibration CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Click the outer TL, TR, BR, BL corners of one fixed 10x10 "
            "slot area and save its homography calibration"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), required=True)
    parser.add_argument(
        "--image",
        default=None,
        help=(
            "use one saved observation image; when omitted, capture one "
            "stationary frame from the configured D435 without moving the arm"
        ),
    )
    parser.add_argument(
        "--overlay",
        default=None,
        help="optional path for the saved 100-center verification overlay",
    )
    return parser


def _load_calibration_image(arguments, config) -> np.ndarray:
    """Load a supplied image or capture one current stationary D435 view."""
    if arguments.image is not None:
        path = Path(arguments.image).expanduser().resolve()
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cannot read calibration image: {path}")
        return image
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
    with camera:
        return median_observation(
            camera.capture_sequence(int(camera_config["median_frames"]))
        ).color


def draw_fixed_grid_overlay(
    image: np.ndarray,
    corners_px,
    topology,
) -> np.ndarray:
    """Draw a calibrated quadrilateral and all A1..K10 projected centers."""
    canvas = np.asarray(image).copy()
    quad = order_quadrilateral(np.asarray(corners_px, dtype=np.float32))
    cv2.polylines(
        canvas,
        [np.rint(quad).astype(np.int32)],
        True,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    centers = project_grid_centers(quad, topology)
    for name, center in centers.items():
        point = tuple(np.rint(center).astype(int))
        cv2.circle(canvas, point, 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            name,
            (point[0] + 3, point[1] - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.28,
            (0, 180, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def run(arguments: argparse.Namespace) -> int:
    """Collect four clicks, preview the fixed grid and save the calibration."""
    config = load_config(arguments.config)
    image = _load_calibration_image(arguments, config)
    points: list[tuple[float, float]] = []
    window = f"Box {arguments.box} fixed 10x10 grid calibration"
    topology = {
        "rows_increase_toward": str(config["perception"]["rows_increase_toward"]),
        "columns_increase_toward": str(
            config["perception"]["columns_increase_toward"]
        ),
    }

    def on_mouse(event, x, y, _flags, _parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((float(x), float(y)))

    print("依次点击槽位区域外角：左上、右上、右下、左下。", flush=True)
    print("四点完成后按 S/Enter 保存，R 重选，Q/Esc 取消。", flush=True)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            canvas = image.copy()
            for index, point in enumerate(points):
                pixel = tuple(np.rint(point).astype(int))
                cv2.circle(canvas, pixel, 6, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    str(index + 1),
                    (pixel[0] + 8, pixel[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            if len(points) == 4:
                canvas = draw_fixed_grid_overlay(canvas, points, topology)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                print("标定已取消，配置未修改。", flush=True)
                return 1
            if key == ord("r"):
                points.clear()
                continue
            if key in (ord("s"), 10, 13) and len(points) == 4:
                ordered = order_quadrilateral(
                    np.asarray(points, dtype=np.float32)
                )
                if abs(float(cv2.contourArea(ordered))) < 1000.0:
                    print("四边形面积过小，请按 R 后重新选择。", flush=True)
                    continue
                save_destination_grid_corners(
                    arguments.config,
                    config,
                    int(arguments.box),
                    ordered.astype(float).tolist(),
                )
                overlay_path = (
                    Path(arguments.overlay).expanduser().resolve()
                    if arguments.overlay is not None
                    else new_run_directory(config["results_root"])
                    / f"fixed_grid_box_{int(arguments.box)}_overlay.png"
                )
                overlay_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(overlay_path),
                    draw_fixed_grid_overlay(image, ordered, topology),
                )
                print(
                    f"Box {arguments.box} 固定10x10四角标定已保存："
                    f"{Path(arguments.config).expanduser().resolve()}",
                    flush=True,
                )
                print(f"验证图：{overlay_path}", flush=True)
                return 0
    finally:
        cv2.destroyWindow(window)


def main() -> int:
    """CLI entry point."""
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
