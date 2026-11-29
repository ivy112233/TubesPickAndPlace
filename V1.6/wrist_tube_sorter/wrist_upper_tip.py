"""Measure the exposed upper tube bottom independently of its red identity."""

from itertools import product

import cv2
import numpy as np


def measure_upper_tip(gray, component, identity_edges, diagnostics=None):
    """Find persistent outer silhouette edges above the held red body.

    The lower red body supplies identity and a search anchor only. Its mask
    must never supply the measured upper-bottom width or center.
    """
    height, width = gray.shape
    left, right = map(float, identity_edges)
    span = right - left + 1.
    center = .5 * (left + right)
    core_left = max(0, int(round(center - .25 * span)))
    core_right = min(width, int(round(center + .25 * span)) + 1)
    core_rows = np.flatnonzero(
        np.mean(component[:, core_left:core_right] != 0, axis=1) >= .8
    )
    groups = np.split(core_rows, np.flatnonzero(np.diff(core_rows) > 1) + 1)
    lower = [group for group in groups if len(group) >= 1.7 * span
             and group[-1] >= .8 * height]
    if len(lower) != 1:
        raise RuntimeError("D435 upper tube bottom lacks a unique lower-body anchor")
    cap_top = int(lower[0][0])
    y0, y1 = cap_top - 70, cap_top - 10
    x0 = max(8, int(np.floor(left - .4 * span)))
    x1 = min(width - 8, int(np.ceil(right + .3 * span)))
    if y0 < 0 or y1 >= height or x0 >= x1:
        raise RuntimeError("D435 upper tube bottom search is outside the image")
    blur = cv2.GaussianBlur(gray, (5, 5), 1.)
    gradient = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    # The upper silhouette can lie left of the lower red body's right edge.
    right_search_start = int(center + .1 * span)
    bands = []
    for start in range(y0, y1, 20):
        profile = np.median(gradient[start:start + 20], axis=0)
        intensity = np.median(blur[start:start + 20], axis=0)
        lefts = [x for x in range(x0, int(center - .2 * span))
                 if profile[x] <= -30 and profile[x] <= profile[x - 1]
                 and profile[x] < profile[x + 1]]
        rights = [x for x in range(right_search_start, x1)
                  if profile[x] >= 30 and profile[x] >= profile[x - 1]
                  and profile[x] > profile[x + 1]]
        pairs = []
        for a, b in product(lefts, rights):
            if not .8 * span <= b - a <= 1.65 * span:
                continue
            if abs(.5 * (a + b) - center) > .4 * span:
                continue
            # The outer silhouette must enclose a darker body, rather than
            # a bright rack wall or the tube's internal reflection stripe.
            inside = float(np.median(intensity[a + 4:b - 3]))
            outside = min(float(np.median(intensity[a - 7:a - 2])),
                          float(np.median(intensity[b + 3:b + 8])))
            if outside - inside < 5.:
                continue
            pairs.append((a, b, float(-profile[a] + profile[b])))
        bands.append((start, start + 20, pairs))
    if diagnostics is not None:
        diagnostics["upper_tip_search_xyxy"] = [x0, y0, x1, y1]
        diagnostics["upper_tip_right_search_start_x_px"] = right_search_start
        diagnostics["upper_tip_red_body_top_y_px"] = cap_top
        diagnostics["upper_tip_band_candidates"] = [
            dict(y_range=[a, b], pairs=[list(p) for p in pairs])
            for a, b, pairs in bands
        ]
    if any(not band[2] for band in bands):
        raise RuntimeError("D435 could not verify both upper tube-bottom sides in three bands")
    if any(len(band[2]) > 16 for band in bands):
        raise RuntimeError("D435 upper tube-bottom evidence is too cluttered")
    consistent = [np.asarray(triple, dtype=float) for triple in product(
        *(band[2] for band in bands))
        if np.ptp([pair[0] for pair in triple]) <= 10.
        and np.ptp([pair[1] for pair in triple]) <= 10.]
    sample_y = .5 * (y0 + y1 - 1)
    band_y = np.asarray([.5 * (a + b - 1) for a, b, _ in bands])
    fitted = []
    for values in consistent:
        fits = [np.polyfit(band_y, values[:, side], 1) for side in (0, 1)]
        residual = max(float(np.max(np.abs(np.polyval(fits[side], band_y)
                                          - values[:, side]))) for side in (0, 1))
        if residual <= 2.5 and all(abs(fit[0]) <= .25 for fit in fits):
            fitted.append((values, fits, residual))
    if not fitted:
        raise RuntimeError("D435 upper tube-bottom sides lack a consistent edge fit")
    # Persistent outer edges enclose internal reflection edges. Prefer the
    # widest consistent silhouette, then strong, repeatable edge evidence.
    selected, fits, residual = max(fitted, key=lambda item: (
        float(np.median(item[0][:, 1] - item[0][:, 0])),
        float(np.sum(item[0][:, 2]) - 3. * np.sum(np.ptp(item[0][:, :2], axis=0))),
    ))
    edges = tuple(float(np.polyval(fit, sample_y)) for fit in fits)
    if diagnostics is not None:
        diagnostics["upper_tip_selected_band_pairs"] = selected[:, :2].tolist()
        diagnostics["upper_tip_edge_lines"] = [fit.tolist() for fit in fits]
        diagnostics["upper_tip_edge_fit_residual_px"] = residual
        diagnostics["upper_tip_edges_px"] = list(edges)
        diagnostics["upper_tip_center_px"] = [.5 * sum(edges), sample_y]
        diagnostics["upper_tip_sample_y_range"] = [y0, y1]
        diagnostics["upper_tip_edge_spread_px"] = np.ptp(selected[:, :2], axis=0).tolist()
    return edges, (float(y0), float(y1)), sample_y
