"""Complete pale-edge contour plus AMS ellipse, shared by replay and recovery."""

import cv2
import numpy as np

from .rim import red_support
from .rim_detection import _ellipse_arc_coverage_degrees, _ellipse_point_residuals


def contour_ellipse(image: np.ndarray, hint, pitch: float) -> dict:
    """Return the reviewed purple-method candidate in original RGB coordinates."""
    hint = np.asarray(hint, dtype=float)
    if hint.shape != (2,) or not np.isfinite(hint).all() or not np.isfinite(pitch) or pitch < 4:
        raise ValueError("AMS detector needs finite target hint and pitch >=4px")
    radius = int(np.ceil(max(14, pitch*.95)))
    x, y = np.rint(hint).astype(int)
    x0, y0 = max(0, x-radius), max(0, y-radius)
    x1, y1 = min(image.shape[1], x+radius+1), min(image.shape[0], y+radius+1)
    patch = image[y0:y1, x0:x1]
    if min(patch.shape[:2], default=0) < 18:
        raise RuntimeError("AMS tube ROI is outside the image")
    b, g, r = cv2.split(patch)
    pale = np.uint8((r >= 80) & (np.minimum(b, g) >= .38*np.maximum(r, 1))
                   & (r >= .82*g) & (r >= .82*b))*255
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (3, 3), .6), 35, 100)
    edges &= cv2.dilate(pale, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        points = contour.reshape(-1, 2).astype(np.float32)+[x0, y0]
        if len(points) < 12:
            continue
        points = points.astype(np.float32)
        ellipse = cv2.fitEllipseAMS(points.reshape(-1, 1, 2))
        center, diameters, angle = ellipse
        axes = np.array(diameters)/2
        if (not np.isfinite(axes).all() or min(axes) < max(2., pitch*.12)
                or max(axes) > pitch*.48 or min(axes)/max(axes) < .42
                or np.linalg.norm(np.array(center)-hint) > .5*pitch):
            continue
        residual, parameters = _ellipse_point_residuals(points, ellipse)
        mask = residual <= 1.6
        coverage = _ellipse_arc_coverage_degrees(parameters[mask])
        if mask.sum() < 12 or mask.mean() < .65 or coverage < 200:
            continue
        lip, quadrant = red_support(image, np.array(center), axes, np.deg2rad(angle))
        if lip < .6 or quadrant < .25:
            continue
        extent = np.sqrt([(axes[0]*np.cos(np.deg2rad(angle)))**2+(axes[1]*np.sin(np.deg2rad(angle)))**2,
                          (axes[0]*np.sin(np.deg2rad(angle)))**2+(axes[1]*np.cos(np.deg2rad(angle)))**2])
        if np.any(np.array(center)-extent < 1) or np.any(np.array(center)+extent >= np.array(image.shape[1::-1])-1):
            continue
        score = mask.mean()+coverage/360.-np.linalg.norm(np.array(center)-hint)/pitch
        candidates.append((score, {"center_px": list(center), "ellipse_axes_px": list(diameters),
                                   "ellipse_angle_deg": angle, "arc_coverage_deg": coverage,
                                   "inlier_fraction": float(mask.mean()), "lip_support": lip}))
    if not candidates:
        raise RuntimeError("No complete pale-edge contour ellipse passed geometry and red-support gates")
    candidates.sort(key=lambda item: item[0], reverse=True)
    result = candidates[0][1]
    result.update(candidate_count=len(candidates), roi=[x0, y0, x1, y1])
    return result
