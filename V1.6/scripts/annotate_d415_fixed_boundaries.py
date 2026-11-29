"""Manually fit D415 slot-boundary rays for columns 0 and 10."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


def _click_line(image, label):
    points = []
    window = f"D415 column {label} (click points, ENTER accept, BACKSPACE undo, ESC cancel)"
    while True:
        canvas = image.copy()
        cv2.putText(canvas, f"column {label}: click >=3 points on intersections",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
        for index, (x, y) in enumerate(points, 1):
            cv2.circle(canvas, (int(round(x)), int(round(y))), 4, (0, 255, 0), -1)
            cv2.putText(canvas, str(index), (int(round(x)) + 5, int(round(y)) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
        if len(points) >= 2:
            fit = np.polyfit([p[1] for p in points], [p[0] for p in points], 1)
            y0, y1 = 0, image.shape[0] - 1
            cv2.line(canvas, (int(np.polyval(fit, y0)), y0),
                     (int(np.polyval(fit, y1)), y1), (0, 220, 255), 1)
        cv2.imshow(window, canvas)

        def mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((float(x), float(y)))

        cv2.setMouseCallback(window, mouse)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("annotation cancelled")
        if key in (8, 127) and points:
            points.pop()
        if key in (10, 13):
            if len(points) < 3 or np.ptp([p[1] for p in points]) < 40:
                print("Need at least 3 points spanning 40 px in Y")
                continue
            cv2.destroyWindow(window)
            fit = np.polyfit([p[1] for p in points], [p[0] for p in points], 1)
            return fit.tolist(), [[y, x] for x, y in points]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True,
                        help="latest, unmodified D415 image")
    parser.add_argument("--input", type=Path, default=Path("config/d415_fixed_grid.json"))
    parser.add_argument("--output", type=Path, default=Path("config/d415_fixed_grid.json"))
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"cannot read {args.image}")
    data = json.loads(args.input.read_text(encoding="utf-8"))
    if data.get("size") != [image.shape[1], image.shape[0]]:
        raise SystemExit("image size does not match fixed-grid reference")

    boundaries = list(data["boundaries"])
    supports = list(data.get("direct_support", []))
    for index in (0, 10):
        fit, points = _click_line(image, index)
        boundaries[index] = fit
        support = {"index": index, "index_semantics": "manual_crossbar_box_intersection",
                   "source": "operator_clicked_intersections", "points_yx": points,
                   "max_residual_px": float(max(
                       abs(x - np.polyval(fit, y)) for y, x in points))}
        supports[index] = support

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_name = "d415_fixed_grid_raw.png"
    raw_path = output.parent / raw_name
    if not cv2.imwrite(str(raw_path), image):
        raise SystemExit("cannot save fixed-grid raw image")
    overlay = image.copy()
    top, bottom = data.get("measured_y_range_px", [0, image.shape[0] - 1])
    for index, fit in enumerate(boundaries):
        color = (0, 220, 255) if index in (0, 10) else (0, 255, 0)
        a, b = (int(round(np.polyval(fit, y))) for y in (top, bottom))
        cv2.line(overlay, (a, int(top)), (b, int(bottom)), color, 1, cv2.LINE_AA)
        cv2.putText(overlay, str(index), (a - 5, int(top) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
    overlay_path = output.parent / "d415_fixed_grid_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    data.update(boundaries=boundaries, direct_support=supports,
                image=raw_name, overlay=overlay_path.name,
                image_sha256=sha256(raw_path.read_bytes()).hexdigest())
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(f"Saved manual column 0/10 lines: {output}")
    print(f"Overlay: {overlay_path}")


if __name__ == "__main__":
    main()
