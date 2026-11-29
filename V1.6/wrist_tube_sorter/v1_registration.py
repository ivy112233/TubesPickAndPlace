"""Transfer destination calibration to the current view using rack features."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=4)
def _reference(metadata_path, modified_ns):
    path = Path(metadata_path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    image_path = path.parent / meta["image"]
    if sha256(image_path.read_bytes()).hexdigest() != meta["image_sha256"]:
        raise RuntimeError("destination reference image hash changed")
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError("destination reference image cannot be loaded")
    return meta, image


def register_destination_quad(image, calibrated_quad, config):
    """Require distributed rack matches before transferring the saved grid."""
    path = Path(config["destination_registration_reference"])
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    meta, reference = _reference(str(path), path.stat().st_mtime_ns)
    quad = np.asarray(calibrated_quad, np.float32)
    if not np.allclose(quad, meta["grid_corners_px"], atol=0.01):
        raise RuntimeError("destination grid calibration changed; rebind reference")
    if image.shape != reference.shape:
        raise RuntimeError("destination reference resolution mismatch")
    if config.get("destination_runtime_camera_serial") != meta["camera_serial"]:
        raise RuntimeError("destination reference camera serial mismatch")
    mask = np.zeros(reference.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
    mask = cv2.dilate(mask, np.ones((17, 17), np.uint8))
    sift = cv2.SIFT_create(nfeatures=1600)
    keys_a, features_a = sift.detectAndCompute(
        cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), mask
    )
    keys_b, features_b = sift.detectAndCompute(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        cv2.dilate(mask, np.ones((41, 41), np.uint8)),
    )
    if features_a is None or features_b is None or len(features_b) < 2:
        raise RuntimeError("destination rack has insufficient registration texture")
    matches = [
        pair[0] for pair in cv2.BFMatcher().knnMatch(features_a, features_b, k=2)
        if len(pair) == 2 and pair[0].distance < 0.70 * pair[1].distance
    ]
    if len(matches) < 24:
        raise RuntimeError("destination rack has fewer than 24 unique feature matches")
    source = np.float32([keys_a[m.queryIdx].pt for m in matches])
    target = np.float32([keys_b[m.trainIdx].pt for m in matches])
    transform, inliers = cv2.findHomography(source, target, cv2.RANSAC, 1.5)
    if transform is None or inliers is None:
        raise RuntimeError("destination rack registration could not fit homography")
    good = inliers.ravel().astype(bool)
    support = int(good.sum())
    if support < 24 or support / len(matches) < 0.60:
        raise RuntimeError("destination rack registration lacks inlier consensus")
    coverage = cv2.contourArea(cv2.convexHull(source[good])) / abs(cv2.contourArea(quad))
    if coverage < 0.40:
        raise RuntimeError("destination rack matches cover too little of the rack")
    # Repeated grid features must not determine the integer cell phase alone.
    # Require matches in the labelled/frame border as well as the interior.
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    uv = (source[good] - lo) / (hi - lo)
    border = np.any((uv < 0.10) | (uv > 0.90), axis=1)
    if int(border.sum()) < 8:
        raise RuntimeError("destination registration lacks outer-frame identity evidence")
    current = cv2.perspectiveTransform(quad[None], transform)[0]
    pitch = min(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[3] - quad[0])) / 10
    # This mode supports the removed 6.3 mm offset, not arbitrary camera moves.
    if not np.isfinite(current).all() or np.max(np.linalg.norm(current - quad, axis=1)) > 0.8 * pitch:
        raise RuntimeError("destination view moved outside sub-slot registration envelope")
    ratio = cv2.contourArea(current) / cv2.contourArea(quad)
    if not 0.90 <= ratio <= 1.10:
        raise RuntimeError("destination rack scale/orientation changed")
    print(f"Destination rack reference registered: inliers={support}/{len(matches)} coverage={coverage:.2f}", flush=True)
    return current


def detect_registered_destination(image, configured_quad, config, slot, *, image_side):
    from .perception import detect_fixed_grid_destination

    quad = register_destination_quad(image, configured_quad, config)
    return detect_fixed_grid_destination(image, quad, config, slot, image_side=image_side)
