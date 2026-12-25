"""Offline, review-only extraction of a lower divider clipped by two side edges."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BoundaryOptions:
    """Search limits in rectified grid pitches; anchor must be supplied explicitly."""

    pitch_px: int = 80
    lower_search_half_pitch: float = .45
    side_search_half_pitch: float = .22
    minimum_gradient: float = 2.5
    minimum_bottom_coverage: float = .55
    minimum_side_coverage: float = .45
    maximum_gap_fraction: float = .40
    maximum_fit_rms_px: float = 1.5

    def validate(self):
        values = np.array(list(asdict(self).values()), float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Boundary options must be positive and finite")
        if (type(self.pitch_px) is not int or not 32 <= self.pitch_px <= 240
                or not 0 < self.lower_search_half_pitch < .5
                or not 0 < self.side_search_half_pitch < .5
                or not 0 < self.minimum_bottom_coverage <= 1
                or not 0 < self.minimum_side_coverage <= 1
                or not 0 < self.maximum_gap_fraction < 1):
            raise ValueError("Invalid boundary search/coverage limits")


def _map(points, transform):
    return cv2.perspectiveTransform(np.asarray(points, float).reshape(-1, 1, 2),
                                    np.asarray(transform, float)).reshape(-1, 2)


def _longest_missing(valid):
    runs = np.diff(np.r_[0, (~valid).astype(int), 0])
    starts, ends = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
    return int(max(ends - starts, default=0))


def _line(gradient, valid, independent, anchor, search, options):
    """Fit dependent = slope * (independent - midpoint) + intercept."""
    independent = np.asarray(independent, int)
    middle = float(np.mean(independent))
    fits = []
    for intercept in np.arange(anchor - search, anchor + search + .1, 1.):
        for slope in np.linspace(-.10, .10, 9):
            dependent = np.rint(intercept + slope * (independent - middle)).astype(int)
            inside = ((dependent >= 2) & (dependent < gradient.shape[0] - 2)
                      & (independent >= 2) & (independent < gradient.shape[1] - 2))
            if not inside.all():
                continue
            g = gradient[dependent, independent]
            visible = valid[dependent, independent]
            support = visible & (g >= options.minimum_gradient)
            score = np.minimum(g.clip(0), 12)[visible].sum() / len(independent)
            score -= .02 * abs(intercept - anchor)
            fits.append((float(score), float(intercept), float(slope), support))
    if not fits:
        return None
    fits.sort(key=lambda row: row[0], reverse=True)
    _, intercept, slope, _ = fits[0]
    # One subpixel ridge observation per independent coordinate. Masked pixels
    # are missing evidence, never endpoints of a shortened boundary segment.
    values, coordinates, strengths = [], [], []
    for coordinate in independent:
        prediction = intercept + slope * (coordinate - middle)
        candidates = np.arange(round(prediction) - 2, round(prediction) + 3)
        candidates = candidates[(candidates >= 1) & (candidates < gradient.shape[0] - 1)]
        candidates = candidates[valid[candidates, coordinate]]
        if not len(candidates):
            continue
        index = int(candidates[np.argmax(gradient[candidates, coordinate])])
        strength = gradient[index, coordinate]
        if strength < options.minimum_gradient:
            continue
        a, b, c = gradient[index - 1:index + 2, coordinate]
        denominator = a - 2 * b + c
        delta = 0. if abs(denominator) < 1e-6 else np.clip(.5 * (a - c) / denominator, -.5, .5)
        values.append(index + float(delta))
        coordinates.append(coordinate)
        strengths.append(float(strength))
    if len(values) < 4:
        return None
    coordinates, values = np.array(coordinates), np.array(values)
    design = np.c_[coordinates - middle, np.ones(len(coordinates))]
    weights = np.minimum(strengths, 12)
    keep = np.ones(len(values), bool)
    for _ in range(3):
        if keep.sum() < 4:
            return None
        coeff = np.linalg.lstsq(design[keep] * np.sqrt(weights[keep, None]),
                                values[keep] * np.sqrt(weights[keep]), rcond=None)[0]
        residual = values - design @ coeff
        keep = abs(residual) <= 2.
    support = np.isin(independent, coordinates[keep])
    coverage = float(support.mean())
    rms = float(np.sqrt(np.mean((values[keep] - design[keep] @ coeff) ** 2)))
    # Compare spatially distinct lines, not the two edges of one thin divider.
    alternatives = [row for row in fits if abs(row[1] - intercept) > options.pitch_px * .20]
    ambiguous = bool(alternatives and alternatives[0][0] >= fits[0][0] * .85)
    return {
        "slope": float(coeff[0]), "intercept": float(coeff[1]), "origin": middle,
        "coverage": coverage, "rms_rectified_px": rms,
        "longest_gap_fraction": _longest_missing(support) / len(independent),
        "ambiguous": ambiguous,
        "support_independent_dependent": np.c_[coordinates[keep], values[keep]].tolist(),
    }


def _prepare_patch(image, image_to_rectified, lower_anchor_rectified, clear_width_pitch, options,
                   *, content_mask=False, signal_transform=None):
    """Rectify and compute gradients; content masking is archival opt-in only."""
    options = options or BoundaryOptions()
    options.validate()
    if (image is None or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8):
        raise ValueError("Expected an 8-bit BGR image")
    transform = np.asarray(image_to_rectified, float)
    if (transform.shape != (3, 3) or not np.isfinite(transform).all()
            or abs(np.linalg.det(transform)) < 1e-10):
        raise ValueError("Invalid rectification homography")
    if not np.isfinite(clear_width_pitch) or not .5 < clear_width_pitch < 1.05:
        raise ValueError("Clear width must be expressed relative to grid pitch")
    anchor = np.asarray(lower_anchor_rectified, float)
    if anchor.shape != (2,) or not np.isfinite(anchor).all():
        raise ValueError("An explicit finite lower-boundary search anchor is required")
    pitch, size = options.pitch_px, options.pitch_px * 4
    patch = cv2.warpPerspective(image, transform, (size, size))
    valid = cv2.warpPerspective(np.ones(image.shape[:2], np.uint8), transform,
                                (size, size), flags=cv2.INTER_NEAREST).astype(bool)
    if content_mask:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        red = (((hsv[:, :, 0] <= 15) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 70))
        invalid = red | (hsv[:, :, 2] < 30) | ~valid
        invalid = cv2.dilate(invalid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        valid = ~invalid
    signal = (cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if signal_transform is None
              else signal_transform(patch))
    signal = np.asarray(signal, np.float32)
    if signal.shape != patch.shape[:2] or not np.isfinite(signal).all():
        raise ValueError("Image signal must be a finite single-channel rectified image")
    gray = cv2.GaussianBlur(signal, (5, 5), .8)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8
    return options, patch, valid, gray, gx, gy, anchor


def _detect_lower(gx, gy, valid, anchor, clear_width_pitch, options):
    """Fit the shared lower line without requiring either complete side edge."""
    x, y = anchor
    pitch = options.pitch_px
    half = pitch * clear_width_pitch / 2
    along = np.arange(round(x - half + 4), round(x + half - 4) + 1)
    horizontal = -gy
    horizontal[abs(gx) > abs(gy) * .7] = 0
    return _line(horizontal, valid, along, y, pitch * options.lower_search_half_pitch, options)


def extract_lower_boundary(image, image_to_rectified, *, lower_anchor_rectified,
                           clear_width_pitch, options=None, content_mask=False, signal_transform=None):
    """Find a local candidate; slot identity and absolute plane remain unverified.

    The lower anchor is a boundary search hint, NOT an assumed correct slot
    centre. Left/right brightness transitions and the lower bright-to-dark
    divider edge define the visible-edge convention in this initial experiment.
    """
    options, patch, valid, _, gx, gy, anchor = _prepare_patch(
        image, image_to_rectified, lower_anchor_rectified, clear_width_pitch, options,
        content_mask=content_mask, signal_transform=signal_transform)
    transform = np.asarray(image_to_rectified, float)
    pitch, size = options.pitch_px, options.pitch_px * 4
    x, y = anchor
    half = pitch * clear_width_pitch / 2
    bottom = _detect_lower(gx, gy, valid, anchor, clear_width_pitch, options)
    reasons = []
    sides = {}
    endpoints = midpoint = None
    if bottom is None:
        reasons.append("lower_edge_missing")
    else:
        if bottom["coverage"] < options.minimum_bottom_coverage:
            reasons.append("lower_edge_insufficient_support")
        if bottom["longest_gap_fraction"] > options.maximum_gap_fraction:
            reasons.append("lower_edge_support_gap")
        if bottom["ambiguous"]:
            reasons.append("multiple_lower_edges")
        vertical_range = np.arange(round(bottom["intercept"] - pitch * .85),
                                   round(bottom["intercept"] - pitch * .10) + 1)
        for name, location, sign in (("left", x - half, -1), ("right", x + half, 1)):
            vertical = sign * gx.copy()
            vertical[abs(gy) > abs(gx) * .7] = 0
            line = _line(vertical.T, valid.T, vertical_range, location,
                         pitch * options.side_search_half_pitch, options)
            sides[name] = line
            if line is None:
                reasons.append(f"{name}_edge_missing")
                continue
            if line["coverage"] < options.minimum_side_coverage:
                reasons.append(f"{name}_edge_insufficient_support")
            if line["longest_gap_fraction"] > options.maximum_gap_fraction:
                reasons.append(f"{name}_edge_support_gap")
            if line["ambiguous"]:
                reasons.append(f"multiple_{name}_edges")
        if all(sides.get(name) is not None for name in ("left", "right")):
            intersections = []
            for name in ("left", "right"):
                side = sides[name]
                # y = a*x+b; x = c*y+d.
                a = bottom["slope"]
                b = bottom["intercept"] - a * bottom["origin"]
                c = side["slope"]
                d = side["intercept"] - c * side["origin"]
                if abs(1 - a * c) < .2:
                    reasons.append("ill_conditioned_intersection")
                    break
                u = (c * b + d) / (1 - a * c)
                intersections.append([u, a * u + b])
            if len(intersections) == 2:
                intersections = np.array(intersections)
                width = intersections[1, 0] - intersections[0, 0]
                if not .65 * pitch <= width <= 1.15 * pitch:
                    reasons.append("implausible_width_or_crossed_sides")
                if not np.all((intersections >= 0) & (intersections < size)):
                    reasons.append("intersection_outside_patch")
                # Average in the rectified plane before mapping back: not the
                # midpoint of whichever part of the lower line remains visible.
                inverse = np.linalg.inv(transform)
                endpoints = _map(intersections, inverse).tolist()
                midpoint = _map(intersections.mean(axis=0)[None], inverse)[0].tolist()
                raw = np.asarray(endpoints)
                if (not np.isfinite(raw).all() or not np.isfinite(midpoint).all()
                        or not np.all((raw[:, 0] >= 0) & (raw[:, 0] < image.shape[1])
                                      & (raw[:, 1] >= 0) & (raw[:, 1] < image.shape[0]))):
                    reasons.append("intersection_outside_image")
    for name, line in [("lower", bottom), *sides.items()]:
        if line is not None and (line["rms_rectified_px"] > options.maximum_fit_rms_px
                                 or abs(line["slope"]) > .18):
            reasons.append(f"{name}_edge_bad_fit")
    result = {
        "kind": "offline_lower_boundary_candidate", "schema_version": 1,
        "content_mask": bool(content_mask),
        "status": "candidate" if not reasons and midpoint is not None else "rejected",
        "rejection_reasons": reasons, "review_required": True,
        "slot_identity_verified": False, "plane_verified": False, "servo_ready": False,
        "pixel_coordinates": "raw_color_pixels",
        "edge_convention": "lower bright-to-dark divider edge; left/right aperture-facing transitions",
        "midpoint_definition": "rectified midpoint between fitted side/lower intersections, mapped to raw pixels",
        "lower_anchor_rectified": anchor.tolist(), "image_to_rectified": transform.tolist(),
        "options": asdict(options), "clear_width_pitch": float(clear_width_pitch),
        "lines_rectified": {"lower": bottom, **sides},
        "diagnostic_endpoints_uv": endpoints, "diagnostic_midpoint_uv": midpoint,
        "endpoints_uv": endpoints if not reasons else None,
        "midpoint_uv": midpoint if not reasons else None,
    }
    return result, patch, valid


def draw_boundary(image, result, *, label=""):
    """Draw fitted lines and clipped boundary without touching original pixels."""
    overlay = image.copy()
    inverse = np.linalg.inv(np.asarray(result["image_to_rectified"]))
    pitch = result["options"]["pitch_px"]
    for name, line in result["lines_rectified"].items():
        if line is None:
            continue
        origin = line["origin"]
        independent = np.array([origin - pitch * .48, origin + pitch * .48])
        dependent = line["slope"] * (independent - origin) + line["intercept"]
        points = np.c_[independent, dependent] if name == "lower" else np.c_[dependent, independent]
        points = np.rint(_map(points, inverse)).astype(int)
        cv2.line(overlay, tuple(points[0]), tuple(points[1]), (255, 200, 0), 1, cv2.LINE_AA)
    if result["diagnostic_endpoints_uv"] is not None:
        points = np.rint(result["diagnostic_endpoints_uv"]).astype(int)
        colour = (0, 255, 0) if result["status"] == "candidate" else (0, 140, 255)
        cv2.line(overlay, tuple(points[0]), tuple(points[1]), colour, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(overlay, tuple(point), 3, colour, 1)
        mid = tuple(np.rint(result["diagnostic_midpoint_uv"]).astype(int))
        cv2.drawMarker(overlay, mid, colour, cv2.MARKER_CROSS, 13, 1)
    cv2.putText(overlay, f"{label} | {result['status']} | REVIEW ONLY", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1, cv2.LINE_AA)
    return overlay
