"""Per-slot occupancy estimates from local HSV red-pixel coverage."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .slot_points import rack_bounds, read_points, slot_key
from tube_sorting.common.recording.storage import atomic_json


@dataclass(frozen=True)
class RedOccupancyOptions:
    """OpenCV HSV thresholds and local sampling geometry in original pixels."""

    hue_low_max: int = 12
    hue_high_min: int = 168
    saturation_min: int = 80
    value_min: int = 40
    radius_pitch_fraction: float = 0.30
    red_fraction_threshold: float = 0.50
    offset_x_px: float = 0.0
    offset_y_px: float = 0.0
    min_roi_pixels: int = 16
    review_margin: float = 0.10

    def validate(self):
        """Reject malformed thresholds rather than silently changing their meaning."""
        integers = [self.hue_low_max, self.hue_high_min, self.saturation_min,
                    self.value_min, self.min_roi_pixels]
        if any(type(v) is not int for v in integers):
            raise ValueError("HSV limits and min_roi_pixels must be integers")
        if not 0 <= self.hue_low_max < self.hue_high_min <= 179:
            raise ValueError("Hue limits must satisfy 0 <= low < high <= 179")
        if not 1 <= self.saturation_min <= 255 or not 0 <= self.value_min <= 255:
            raise ValueError("Saturation must be 1..255; value must be 0..255")
        values = [self.radius_pitch_fraction, self.red_fraction_threshold,
                  self.offset_x_px, self.offset_y_px, self.review_margin]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Sampling parameters must be finite")
        if not 0 < self.radius_pitch_fraction < 0.5:
            raise ValueError("ROI radius must be less than half the slot pitch")
        if not 0 < self.red_fraction_threshold <= 1 or self.min_roi_pixels < 1:
            raise ValueError("Invalid red fraction threshold or minimum ROI size")
        if not 0 <= self.review_margin <= 0.5:
            raise ValueError("Review margin must be in [0, 0.5]")


def red_mask(image, options):
    """Threshold both ends of the red hue interval, excluding gray and darkness."""
    options.validate()
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an original uint8 BGR image")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    return (((hue <= options.hue_low_max) | (hue >= options.hue_high_min))
            & (saturation >= options.saturation_min) & (value >= options.value_min))


def estimate_occupancy(image, names, points, pitches, options=None):
    """Estimate occupancy within non-overlapping circular ROIs around slot points."""
    options = options or RedOccupancyOptions()
    mask = red_mask(image, options)
    height, width = mask.shape
    offset = np.array([options.offset_x_px, options.offset_y_px])
    if np.linalg.norm(offset) >= 0.5 * min(pitches):
        raise ValueError("ROI offset must be smaller than half the minimum slot pitch")
    records = []
    for name, point, pitch in zip(names, points, pitches):
        center = np.asarray(point) + offset
        radius = float(pitch * options.radius_pitch_fraction)
        x, y = center
        left, top = max(0, math.ceil(x - radius)), max(0, math.ceil(y - radius))
        right, bottom = min(width, math.floor(x + radius) + 1), min(height, math.floor(y + radius) + 1)
        yy, xx = np.mgrid[top:max(top, bottom), left:max(left, right)]
        roi = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        total = int(roi.sum())
        count = int(mask[top:max(top, bottom), left:max(left, right)][roi].sum())
        fraction = float(count / total) if total else None
        clipped = x - radius < 0 or y - radius < 0 or x + radius > width - 1 or y + radius > height - 1
        reasons = []
        if clipped:
            reasons.append("roi_clipped")
        if total < options.min_roi_pixels:
            reasons.append("roi_too_small")
        occupied = None if reasons else fraction >= options.red_fraction_threshold
        if not reasons and abs(fraction - options.red_fraction_threshold) <= options.review_margin:
            reasons.append("near_threshold")
        records.append({
            "slot": name, "point_px": np.asarray(point).tolist(),
            "sample_center_px": center.tolist(), "radius_px": radius,
            "pitch_px": float(pitch), "roi_pixels": total, "red_pixels": count,
            "red_fraction": fraction, "occupied": occupied,
            "status": "unknown" if occupied is None else "occupied" if occupied else "empty",
            "review_reasons": reasons,
        })
    return mask, records


COLORS = {"occupied": (50, 220, 60), "empty": (255, 180, 40), "unknown": (0, 200, 255)}


def write_image(path, image):
    """Check writes of all diagnostic images."""
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def render_outputs(image, mask, records, bounds, output):
    """Show the actual sampling regions, color mask, and per-slot decisions."""
    overlay = image.copy()
    for record in records:
        center = tuple(round(v) for v in record["sample_center_px"])
        point = tuple(round(v) for v in record["point_px"])
        cv2.circle(overlay, center, round(record["radius_px"]), COLORS[record["status"]], 1)
        cv2.drawMarker(overlay, point, (255, 255, 255), cv2.MARKER_CROSS, 3, 1)
    write_image(output / "overlay.png", overlay)
    write_image(output / "red_mask.png", mask.astype(np.uint8) * 255)
    x1, y1, x2, y2 = bounds
    scale = min(4., 600. / max(x2 - x1, y2 - y1))
    counts = {s: sum(r["status"] == s for r in records) for s in COLORS}
    titles = ["Original wrist RGB", f"Red threshold: {counts['occupied']} occupied / {counts['empty']} empty"]
    panels = []
    for frame, title in zip([image, overlay], titles):
        panel = cv2.resize(frame[y1:y2, x1:x2], None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_NEAREST)
        panel = cv2.copyMakeBorder(panel, 56, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(panel, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (240, 240, 240), 1, cv2.LINE_AA)
        if frame is overlay:
            cv2.putText(panel, "Green: occupied | blue: empty | white +: saved point", (10, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, .37, (230, 230, 230), 1, cv2.LINE_AA)
        panels.append(panel)
    write_image(output / "comparison.png", cv2.hconcat(panels))
    rows = sorted({slot_key(r["slot"])[0] for r in records})
    columns = sorted({slot_key(r["slot"])[1] for r in records})
    sheet = np.full((len(rows) * 134, len(columns) * 112, 3), 24, dtype=np.uint8)
    height, width = image.shape[:2]
    for record in records:
        row, column = slot_key(record["slot"])
        sx, sy = columns.index(column) * 112, rows.index(row) * 134
        x, y = record["sample_center_px"]
        radius = record["pitch_px"] * .52
        left, top = max(0, math.floor(x - radius)), max(0, math.floor(y - radius))
        right, bottom = min(width, math.ceil(x + radius)), min(height, math.ceil(y + radius))
        crop = overlay[top:bottom, left:right].copy()
        if crop.size:
            side = max(crop.shape[:2])
            crop = cv2.copyMakeBorder(crop, 0, side - crop.shape[0], 0, side - crop.shape[1],
                                      cv2.BORDER_CONSTANT, value=(24, 24, 24))
            sheet[sy + 22:sy + 118, sx + 8:sx + 104] = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_NEAREST)
        color = COLORS[record["status"]]
        suffix = {"occupied": "YES", "empty": "NO", "unknown": "?"}[record["status"]]
        cv2.putText(sheet, f"{record['slot']} {suffix}", (sx + 5, sy + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
        ratio = record["red_fraction"]
        label = "no pixels" if ratio is None else f"red {ratio:.0%}"
        cv2.putText(sheet, label, (sx + 5, sy + 131), cv2.FONT_HERSHEY_SIMPLEX,
                    .36, color, 1, cv2.LINE_AA)
    write_image(output / "slot_sheet.png", sheet)


def detect_saved_image(image_path, points_path, output, *, settings=None, overrides=None,
                       slots=None, box_id=None):
    """Run threshold-only occupancy detection and write an independent observation."""
    image_path, points_path, output = (Path(p).resolve() for p in [image_path, points_path, output])
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unreadable original image: {image_path}")
    image_hash = sha256(image_path.read_bytes()).hexdigest()
    points_hash = sha256(points_path.read_bytes()).hexdigest()
    config = json.loads(Path(settings).read_text()) if settings else {}
    if config.get("image_sha256", image_hash) != image_hash or config.get("points_sha256", points_hash) != points_hash:
        raise ValueError("These ROI settings belong to a different saved image or point table")
    if "box_id" in config and config["box_id"] != box_id:
        raise ValueError("These ROI settings belong to a different box; select the matching --box")
    values = dict(config.get("options", {}))
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})
    options = RedOccupancyOptions(**values)
    options.validate()
    names, points, pitches = read_points(points_path, image.shape, box_id=box_id)
    selected = set(names if slots is None else slots)
    if not selected or not selected <= set(names):
        raise ValueError("--slots must name slots in the complete point table")
    started = time.perf_counter()
    mask, records = estimate_occupancy(image, names, points, pitches, options)
    elapsed_ms = (time.perf_counter() - started) * 1000
    records = [r for r in records if r["slot"] in selected]
    summary = {s: sum(r["status"] == s for r in records) for s in COLORS}
    summary.update(total=len(records), review_slots=[r["slot"] for r in records if r["review_reasons"]])
    output.mkdir(parents=True, exist_ok=False)
    render_outputs(image, mask, records, rack_bounds(points, pitches, image.shape), output)
    report = {
        "schema_version": 1, "method": "hsv_red_fraction", "basis": "single_image_color_estimate",
        "image": {"path": str(image_path), "sha256": image_hash, "width": image.shape[1], "height": image.shape[0]},
        "points": {"path": str(points_path), "sha256": points_hash, "box_id": box_id},
        "settings": config, "options": asdict(options), "opencv_version": cv2.__version__,
        "detection_ms": elapsed_ms, "summary": summary,
        "occupancy": {r["slot"]: r["occupied"] for r in records}, "slots": records,
        "notes": ["Only red tubes in visible ROIs are covered by this color rule.",
                  "Offsets adjust sampling only; saved projected points are unchanged.",
                  "Results are visual estimates, not verified inventory or grasp centers."],
    }
    atomic_json(output / "occupancy.json", report)
    return {"output": str(output), "method": report["method"], **summary}
