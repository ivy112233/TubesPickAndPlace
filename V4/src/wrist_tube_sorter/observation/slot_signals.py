"""Three deterministic image signals; no pixels are excluded by color or value."""

import cv2
import numpy as np

METHODS = ("gray_clahe", "b_minus_r_clahe", "hsv_red_suppression")
DEFAULTS = {"clahe_clip_limit": 1.5, "clahe_tile_grid": [4, 4],
            "red_attenuation": .7, "hue_weight_power": 4}


def make_signal(bgr, method, parameters=None):
    """Return a uint8 intensity image; OpenCV input channel order is B,G,R."""
    if method not in METHODS:
        raise ValueError(f"Unknown signal method: {method}")
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected uint8 BGR")
    settings = {**DEFAULTS, **(parameters or {})}
    clip = float(settings["clahe_clip_limit"])
    tile = tuple(settings["clahe_tile_grid"])
    alpha = float(settings["red_attenuation"])
    power = int(settings["hue_weight_power"])
    if (not np.isfinite([clip, alpha]).all() or clip <= 0
            or not 0 <= alpha < 1 or not 1 <= power <= 16
            or len(tile) != 2 or any(type(v) is not int or v <= 0 for v in tile)):
        raise ValueError("Invalid signal parameters")
    if method == "gray_clahe":
        signal = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    elif method == "b_minus_r_clahe":
        # Signed subtraction first; a fixed mapping, never uint8 wraparound,
        # clipped cv2.subtract, or per-frame min/max normalization.
        difference = bgr[:, :, 0].astype(np.int16) - bgr[:, :, 2].astype(np.int16)
        signal = np.rint((difference.astype(np.float32) + 255.) * .5).astype(np.uint8)
    else:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1] / 255., hsv[:, :, 2]
        redness = saturation * ((1. + np.cos(2. * np.pi * hue / 180.)) * .5) ** power
        # Continuous attenuation only. The multiplier remains >= 0.3 with
        # defaults, so red pixels are not deleted or turned into an ROI mask.
        return np.rint(np.clip(value * (1. - alpha * redness), 0, 255)).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tile).apply(signal)
