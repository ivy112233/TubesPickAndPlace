"""Grayscale silhouette of the tube bottom exposed in front of the gripper."""

from itertools import product

import cv2
import numpy as np


def measure_gray_tip(gray, config, previous_x=None, diagnostics=None,
                     previous_edges=None, silhouette_mask=None):
    """Fit both outer sides and require an end contour inside a fixed ROI.

    Coordinates are calibrated at 640x480. Neither red pixels nor their
    connected components participate in this measurement. Internal bright
    stripes are enclosed by the widest continuous, dark silhouette.
    ``previous_edges`` refers to measured edges in the fixed middle side
    band, not the extrapolated end coordinates returned for alignment.
    Changes are diagnostic here; fresh-frame confirmation decides whether
    re-identification is necessary.
    """
    height, width = gray.shape
    sx, sy = width / 640., height / 480.
    roi = np.asarray(config.get("held_gray_tip_roi_xyxy", [295, 225, 385, 325]),
                     dtype=float) * [sx, sy, sx, sy]
    x0, y0, x1, y1 = np.rint(roi).astype(int)
    if not (8 <= x0 < x1 <= width - 8 and 0 <= y0 < y1 <= height):
        raise RuntimeError("D435 gray tube-bottom ROI is outside the image")
    nominal_x = float(config.get("held_gray_tip_expected_x_px", 335.)) * sx
    center_x = nominal_x if previous_x is None else float(previous_x)
    center_gate = float(config.get(
        "held_gray_tip_initial_center_gate_px" if previous_x is None else
        "held_gray_tip_track_gate_px", 12. if previous_x is None else 6.,
    )) * sx
    if not np.isfinite(center_x) or not x0 < center_x < x1:
        raise RuntimeError("D435 gray tube-bottom prior is outside the gripper ROI")
    band_height = max(4, int(round(float(config.get("held_gray_tip_band_height_px", 20)) * sy)))
    min_width = float(config.get("held_gray_tip_min_width_px", 38.)) * sx
    max_width = float(config.get("held_gray_tip_max_width_px", 70.)) * sx
    max_side_fit_residual = float(config.get(
        "held_gray_tip_max_side_fit_residual_px", 3.)) * sx
    side_y0 = y1 - 3 * band_height
    if side_y0 - y0 < 10 * sy:
        raise RuntimeError("D435 gray tube-bottom ROI lacks end-contour clearance")
    if diagnostics is not None:
        diagnostics["gray_tip_reference_source"] = (
            "verified_held_contour" if previous_x is not None else "fixed_gripper_roi"
        )
        diagnostics["gray_tip_previous_edges_px"] = (
            None if previous_edges is None else np.asarray(previous_edges).tolist()
        )
        diagnostics["gray_tip_search_xyxy"] = [int(x0), int(y0), int(x1), int(y1)]
        diagnostics["gray_tip_prior_x_px"] = center_x
        diagnostics["gray_tip_center_gate_px"] = center_gate
    blur = cv2.GaussianBlur(gray, (5, 5), 1.)
    dx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    # A closed, elongated dark body at two levels establishes tube identity.
    # Its threshold-dependent centre is not a second position measurement:
    # reflections can move that centre while the physical outer edges stay put.
    contour_count = 0
    if silhouette_mask is not None:
        if (silhouette_mask.shape != gray.shape or silhouette_mask.dtype != np.uint8
                or not np.any(silhouette_mask)):
            raise RuntimeError("D435 learned tube silhouette is invalid")
    levels = (config.get("held_gray_tip_levels", [75, 85, 95])
              if silhouette_mask is None else [None])
    for level in levels:
        mask = cv2.morphologyEx(
            ((blur[y0:y1, x0:x1] < float(level)).astype(np.uint8)
             if silhouette_mask is None else (silhouette_mask[y0:y1, x0:x1] > 0).astype(np.uint8)),
            cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        level_contours = 0
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if (area < 150 * sx * sy or h < 48 * sy or x == 0
                    or x + w >= x1 - x0 or y == 0
                    or y + h < y1 - y0 - 2):
                continue
            rows, sides = [], []
            for row in range(side_y0, y1):
                xs = np.flatnonzero(labels[row - y0] == label)
                if len(xs) >= 5 * sx:
                    rows.append(row)
                    sides.append([xs[0] + x0, xs[-1] + x0])
            if len(rows) < .9 * (y1 - side_y0):
                continue
            sides = np.asarray(sides)
            fits = [np.polyfit(rows, sides[:, i], 1) for i in (0, 1)]
            residual = max(float(np.quantile(np.abs(
                np.polyval(fits[i], rows) - sides[:, i]), .9)) for i in (0, 1))
            if (residual <= max_side_fit_residual
                    and min_width <= np.median(sides[:, 1] - sides[:, 0]) <= max_width
                    and all(abs(f[0]) <= .25 * sx / sy for f in fits)):
                level_contours += 1
        if level_contours == 1:
            contour_count += 1
    if contour_count < (2 if silhouette_mask is None else 1):
        raise RuntimeError("D435 gray tube-bottom lacks a continuous outer contour")
    bands = []
    for start in range(side_y0, y1, band_height):
        p = np.median(dx[start:start + band_height], axis=0)
        v = np.median(blur[start:start + band_height], axis=0)
        lefts = [x for x in range(x0, int(center_x - 10 * sx))
                 if p[x] <= -30 and p[x] <= p[x - 1] and p[x] < p[x + 1]]
        rights = [x for x in range(int(center_x + 10 * sx), x1)
                  if p[x] >= 30 and p[x] >= p[x - 1] and p[x] > p[x + 1]]
        if silhouette_mask is not None:
            boundaries = []
            for row in range(start, start + band_height):
                xs = np.flatnonzero(silhouette_mask[row, x0:x1])
                if xs.size:
                    boundaries.append([xs[0] + x0, xs[-1] + x0])
            if len(boundaries) < .9 * band_height:
                raise RuntimeError("D435 learned silhouette lacks bilateral band support")
            prior_left, prior_right = np.median(boundaries, axis=0)
            lefts = [x for x in lefts if abs(x - prior_left) <= 4 * sx]
            rights = [x for x in rights if abs(x - prior_right) <= 4 * sx]
        pairs = []
        for left, right in product(lefts, rights):
            if not min_width <= right - left <= max_width:
                continue
            if abs(.5 * (left + right) - center_x) > center_gate:
                continue
            inside = float(np.median(v[left + 4:right - 3]))
            outside = min(float(np.median(v[left - 7:left - 2])),
                          float(np.median(v[right + 3:right + 8])))
            if outside - inside >= 5.:
                pairs.append((left, right, float(-p[left] + p[right])))
        bands.append((start, start + band_height, pairs))
    if diagnostics is not None:
        diagnostics["gray_tip_band_candidates"] = [
            {"y_range": [a, b], "pairs": [list(p) for p in pairs]}
            for a, b, pairs in bands]
    if any(not band[2] for band in bands) or any(len(band[2]) > 16 for band in bands):
        raise RuntimeError("D435 gray tube-bottom lacks continuous bilateral edges")
    band_y = np.asarray([.5 * (a + b - 1) for a, b, _ in bands])
    fitted = []
    for triple in product(*(band[2] for band in bands)):
        values = np.asarray(triple, dtype=float)
        fits = [np.polyfit(band_y, values[:, side], 1) for side in (0, 1)]
        residual = max(float(np.max(np.abs(np.polyval(fits[i], band_y)
                                          - values[:, i]))) for i in (0, 1))
        if residual > 2.5 * sx or any(abs(f[0]) > .25 * sx / sy for f in fits):
            continue
        # The end must close the dark body above the three side bands. A
        # rack divider alone has no such transverse dark end contour.
        end_profile = []
        for y in range(y0 + 4, side_y0 - 3):
            left, right = [int(round(np.polyval(f, y))) for f in fits]
            if left < x0 or right >= x1:
                continue
            end_profile.append((float(np.median(dy[y, left + 5:right - 4])), y))
        if not end_profile:
            continue
        strength, end_y = min(end_profile)
        left, right = [int(round(np.polyval(f, end_y))) for f in fits]
        interior = slice(left + 5, right - 4)
        end_support = np.mean(np.min(
            dy[max(y0, end_y - 6):min(side_y0, end_y + 7), interior], axis=0
        ) < -30.)
        end_x = float(sum(np.polyval(f, end_y) for f in fits) / 2.)
        # One end-contour quality check replaces the duplicate intensity and
        # threshold-mask centre gates. Bilateral continuity remains required.
        if (strength > -30. or end_support < .65
                or abs(end_x - center_x) > center_gate):
            continue
        fitted.append((values, fits, residual, end_x, end_y, float(end_support)))
    if not fitted:
        raise RuntimeError("D435 gray tube-bottom sides/end contour are unreliable")
    widest = max(float(np.median(item[0][:, 1] - item[0][:, 0])) for item in fitted)
    outer = [item for item in fitted
             if np.median(item[0][:, 1] - item[0][:, 0]) >= widest - 2 * sx]
    if diagnostics is not None:
        diagnostics["gray_tip_fitted_candidates"] = [
            {"pairs": item[0][:, :2].tolist(), "center": [item[3], item[4]],
             "residual": item[2]} for item in outer]
    # Choose from the widest continuous silhouettes before applying a prior;
    # a narrower internal reflection cannot replace an available outer edge.
    values, fits, residual, end_x, end_y, support = min(outer, key=lambda item: (
        abs(item[3] - center_x), item[2], -float(np.sum(item[0][:, 2])),
    ))
    edges = tuple(float(np.polyval(f, end_y)) for f in fits)
    # Compare directly observed edges at the same fixed height. Extrapolating
    # these lines up to a changing end_y amplifies tiny side/slope noise.
    observed_edges = values[len(values) // 2, :2]
    observed_y = float(band_y[len(band_y) // 2])
    if diagnostics is not None:
        diagnostics["gray_tip_observed_edges_px"] = observed_edges.tolist()
        diagnostics["gray_tip_observed_y_px"] = observed_y
    if previous_edges is not None:
        previous = np.asarray(previous_edges, dtype=float)
        geometry_gate = float(config.get("held_gray_tip_consensus_spread_px", 3.)) * sx
        # Check both sides and width with the same geometry tolerance used by
        # the stationary confirmation; a centre alone can hide a wrong edge.
        if (previous.shape != (2,) or not np.isfinite(previous).all()
                or previous[1] <= previous[0]):
            raise ValueError("D435 previous tube edges must be two finite ordered values")
        change = max(float(np.max(np.abs(observed_edges - previous))),
                     abs(np.diff(observed_edges)[0] - np.diff(previous)[0]))
        if diagnostics is not None:
            diagnostics["gray_tip_geometry_change_px"] = change
            diagnostics["gray_tip_geometry_changed"] = bool(change > geometry_gate)
    if diagnostics is not None:
        diagnostics["gray_tip_selected_band_pairs"] = values[:, :2].tolist()
        diagnostics["gray_tip_edge_lines"] = [fit.tolist() for fit in fits]
        diagnostics["gray_tip_edge_fit_residual_px"] = residual
        diagnostics["gray_tip_end_support_fraction"] = support
        diagnostics["gray_tip_center_px"] = [end_x, float(end_y)]
        diagnostics["gray_tip_outer_candidates"] = len(outer)
    return edges, (float(end_y), float(y1)), float(end_y), tuple(
        tuple(fit) for fit in fits)
