"""Manually calibrate one fixed rack in the D415 side image."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

from .configuration import DEFAULT_CONFIG, _save_config, load_config
from .wrist_camera import WristCamera


POINT_NAMES = ("A1", "A10", "K10", "K1")
WINDOW = "D415 side grid calibration"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="点击D415图像中的 A1、A10、K10、K1 槽位中心"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), required=True)
    parser.add_argument("--serial", default=None)
    return parser


def run(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    side = dict(config.get("side_camera") or {})
    serial = str(arguments.serial or side.get("serial") or "")
    if not serial:
        raise RuntimeError("D415 serial is missing; pass --serial")
    camera = WristCamera(
        serial=serial,
        width=int(side.get("width", 640)),
        height=int(side.get("height", 480)),
        fps=int(side.get("fps", 30)),
        warmup_frames=int(side.get("warmup_frames", 20)),
        expected_model="D415",
        role="side camera",
        with_depth=False,
    )
    points: list[tuple[float, float]] = []
    window_created = False
    try:
        camera.start()
        frame = camera.capture()
        image = frame.color.copy()

        def clicked(event, x, y, _flags, _parameter):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
                points.append((float(x), float(y)))

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        window_created = True
        cv2.setMouseCallback(WINDOW, clicked)
        while True:
            canvas = image.copy()
            for index, point in enumerate(points):
                pixel = tuple(np.rint(point).astype(int))
                cv2.circle(canvas, pixel, 6, (0, 0, 255), -1)
                cv2.putText(
                    canvas,
                    POINT_NAMES[index],
                    (pixel[0] + 8, pixel[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )
            prompt = (
                f"Click {POINT_NAMES[len(points)]} center"
                if len(points) < 4
                else "Press S to save; R to reset; Q to cancel"
            )
            cv2.putText(
                canvas,
                prompt,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                print("D415 side-grid calibration cancelled", flush=True)
                return 1
            if key == ord("r"):
                points.clear()
            if key == ord("s") and len(points) == 4:
                config_path = Path(arguments.config)
                backup_path = config_path.with_name(
                    f"{config_path.stem}.before_side_grid_recalibration.yaml"
                )
                if not backup_path.exists():
                    shutil.copy2(config_path, backup_path)
                side["serial"] = serial
                side.setdefault("width", 640)
                side.setdefault("height", 480)
                side.setdefault("fps", 30)
                side.setdefault("warmup_frames", 20)
                grids = dict(side.get("grid_centers_px") or {})
                grids[str(arguments.box)] = [list(point) for point in points]
                side["grid_centers_px"] = grids
                config["side_camera"] = side
                _save_config(config_path, config)
                print(
                    "D415 side grid saved for box %d: %s"
                    % (arguments.box, points),
                    flush=True,
                )
                print(f"Backup saved: {backup_path}", flush=True)
                return 0
    finally:
        camera.stop()
        if window_created:
            cv2.destroyWindow(WINDOW)


def main() -> int:
    try:
        return run(build_parser().parse_args())
    except Exception as error:
        print(f"D415 side-grid calibration FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
