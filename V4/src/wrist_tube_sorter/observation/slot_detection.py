"""Canonical offline slot feature pipeline with interchangeable endpoint methods."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .slot_corners import extract_lower_corners
from .slot_local_sides import extract_local_side_intersections
from .slot_signals import make_signal


@dataclass(frozen=True)
class PreprocessingOptions:
    """Gray/CLAHE/unsharp settings shared by both endpoint methods."""

    clahe_clip_limit: float = 1.5
    clahe_tile_grid: tuple = (4, 4)
    unsharp_amount: float = .5
    unsharp_sigma: float = 1.

    def validate(self):
        if (not np.isfinite([self.clahe_clip_limit, self.unsharp_amount, self.unsharp_sigma]).all()
                or self.clahe_clip_limit <= 0 or not 0 <= self.unsharp_amount <= 2
                or not .3 <= self.unsharp_sigma <= 3
                or len(self.clahe_tile_grid) != 2
                or any(type(x) is not int or x <= 0 for x in self.clahe_tile_grid)):
            raise ValueError("Invalid slot preprocessing options")


def processed_signal(patch, options=None):
    """Return Gray -> CLAHE -> unsharp; keep every input pixel available."""
    options = options or PreprocessingOptions()
    options.validate()
    signal = make_signal(patch, "gray_clahe", {
        "clahe_clip_limit": options.clahe_clip_limit,
        "clahe_tile_grid": options.clahe_tile_grid})
    pixels = signal.astype(np.float32)
    low = cv2.GaussianBlur(pixels, (0, 0), options.unsharp_sigma)
    return np.rint(np.clip(pixels + options.unsharp_amount * (pixels - low), 0, 255)).astype(np.uint8)


def detect_slot_features(image, image_to_rectified, *, lower_anchor_rectified,
                         clear_width_pitch, endpoint_method="local_sides", options=None,
                         preprocessing=None, corner_options=None, side_options=None):
    """Use a common signal/lower detector and choose local corners or short sides."""
    preprocessing = preprocessing or PreprocessingOptions()
    preprocessing.validate()
    common = dict(lower_anchor_rectified=lower_anchor_rectified,
                  clear_width_pitch=clear_width_pitch, options=options,
                  signal_transform=lambda patch: processed_signal(patch, preprocessing))
    if endpoint_method == "corners":
        result, patch, valid = extract_lower_corners(
            image, image_to_rectified, corner_options=corner_options,
            content_mask=False, **common)
    elif endpoint_method == "local_sides":
        result, patch, valid = extract_local_side_intersections(
            image, image_to_rectified, side_options=side_options, **common)
    else:
        raise ValueError(f"Unknown endpoint method: {endpoint_method}")
    result["preprocessing"] = asdict(preprocessing)
    result["processing_order"] = ["rectified_rgb", "gray", "clahe", "unsharp",
                                  "gaussian_5x5_sigma_0.8", "lower_edge", endpoint_method]
    return result, patch, valid
