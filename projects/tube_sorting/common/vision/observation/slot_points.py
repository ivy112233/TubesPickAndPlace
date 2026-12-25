"""Read saved slot projections and retain their original-image coordinates."""

import json
from pathlib import Path
import re

import numpy as np


def slot_key(slot):
    """Sort rack names numerically, retaining the missing I row."""
    match = re.fullmatch(r"([A-Z]+)([1-9][0-9]*)", slot)
    if not match:
        raise ValueError(f"Invalid slot name: {slot!r}")
    return match.group(1), int(match.group(2))


def read_points(path, image_shape, *, box_id=None):
    """Load a complete point table and derive each point's nearest-slot pitch."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and data.get("kind") == "dual_box_projection":
        if box_id is None or str(box_id) not in data["boxes"]:
            raise ValueError("Select --box 1 or --box 2 from the dual-box point table")
        if data.get("plane") != "mouth":
            raise ValueError("Tube occupancy requires the mouth plane, not slot-top points")
        if (data.get("coordinate_system") != "original_image_pixels"
                or (data["image"]["height"], data["image"]["width"]) != tuple(image_shape[:2])):
            raise ValueError("Point table must match the original image coordinates and resolution")
        data = data["boxes"][str(box_id)]["slots_px"]
    return slot_samples(data, image_shape)


def slot_samples(data: dict, image_shape) -> tuple:
    """Use identical sampling geometry for in-memory and exported projections."""
    if not isinstance(data, dict) or len(data) < 2:
        raise ValueError("Supply the full mouth point table (at least two slots)")
    names = sorted(data, key=slot_key)
    points = np.asarray([data[name] for name in names], dtype=float)
    if points.shape != (len(names), 2) or not np.isfinite(points).all():
        raise ValueError("Slot points must be finite [x, y] pairs")
    height, width = image_shape[:2]
    if ((points < 0).any() or (points[:, 0] >= width).any()
            or (points[:, 1] >= height).any()):
        raise ValueError("Slot points must be inside the original image")
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    pitches = distances.min(axis=1)
    if (pitches < 2).any():
        raise ValueError("Duplicate or indistinguishable slot points")
    return names, points, pitches


def rack_bounds(points, pitches, image_shape):
    """Enclose the rack and one pitch of context, clipped to the frame."""
    pad = float(np.median(pitches))
    low = np.floor(points.min(axis=0) - pad).astype(int)
    high = np.ceil(points.max(axis=0) + pad).astype(int) + 1
    height, width = image_shape[:2]
    return [max(0, int(low[0])), max(0, int(low[1])),
            min(width, int(high[0])), min(height, int(high[1]))]
