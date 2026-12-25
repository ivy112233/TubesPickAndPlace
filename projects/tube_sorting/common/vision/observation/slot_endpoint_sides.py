"""Method 2: fit an outer slot side through measured row-divider endpoints."""

import itertools

import numpy as np

from .slot_boundary import BoundaryOptions, _detect_lower, _prepare_patch
from .slot_detection import PreprocessingOptions, processed_signal
from tube_sorting.common.workflow.types import ROW_LABELS, slot_indices


def endpoint(gx, gy, valid, line, side, anchor, width, options, *,
             search_half_pitch=.32, low_gradient_ratio=None):
    """Find a termination of horizontal evidence, never a fitted vertical edge.

    Search on the fitted lower line around the nominal side. Bridge at most three
    missing pixels, then take the outer end of a sufficiently long support run.
    Runs reaching the search/image boundary are censored, not valid endpoints.
    With a low/high ratio, retain weak runs only when connected to strong evidence.
    """
    if low_gradient_ratio is not None and not 0. < low_gradient_ratio < 1.:
        raise ValueError("Endpoint low/high gradient ratio must be between zero and one")
    pitch = options.pitch_px
    hint = anchor[0] + (-1 if side == "left" else 1) * width * pitch / 2
    xs = np.arange(round(hint - search_half_pitch * pitch), round(hint + search_half_pitch * pitch) + 1)
    horizontal = -gy.copy()
    horizontal[abs(gx) > abs(gy) * .7] = 0
    strengths, covered = [], []
    for x in xs:
        prediction = line["intercept"] + line["slope"] * (x - line["origin"])
        yy = np.arange(round(prediction) - 2, round(prediction) + 3)
        if x < 1 or x >= valid.shape[1] - 1 or yy.min() < 1 or yy.max() >= valid.shape[0] - 1:
            strengths.append(0.); covered.append(False)
            continue
        usable = valid[yy, x]
        yy = yy[usable]
        if len(yy) == 0:
            strengths.append(0.); covered.append(False)
            continue
        best = yy[np.argmax(horizontal[yy, x])]
        strengths.append(float(horizontal[best, x])); covered.append(True)
    strengths = np.asarray(strengths)
    covered = np.array(covered)
    high = options.minimum_gradient
    strong = covered & (strengths >= high)
    low = high if low_gradient_ratio is None else high * low_gradient_ratio
    support = strong.copy()
    if low_gradient_ratio is not None:
        weak = covered & (strengths >= low)
        changes = np.diff(np.r_[False, weak, False].astype(int))
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            if strong[start:end].any():
                support[start:end] = True
    bridged = support.copy()
    indices = np.flatnonzero(support)
    for a, b in zip(indices[:-1], indices[1:]):
        if b - a <= 4 and covered[a:b + 1].all():
            bridged[a:b + 1] = True
    changes = np.diff(np.r_[False, bridged, False].astype(int))
    candidates = []
    for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        # Need a genuine segment terminating inside the search region and visible
        # absence beyond it. Image/crop boundaries must not masquerade as endpoints.
        index = start if side == "left" else end - 1
        outside = slice(max(0, index - 3), index) if side == "left" else slice(index + 1, index + 4)
        if (end - start < 10 or index < 3 or index > len(xs) - 4
                or not covered[outside].all() or support[outside].any()):
            continue
        inward = xs[start:end] - hint if side == "left" else hint - xs[start:end]
        if np.count_nonzero(inward > 4) < 6:
            continue
        # One endpoint per row; prefer the connected run with most actual support.
        score = np.count_nonzero(strong[start:end]) - .1 * abs(xs[index] - hint)
        x = float(xs[index])
        y = float(line["intercept"] + line["slope"] * (x - line["origin"]))
        candidates.append({"point_local_rectified": [x, y], "score": float(score),
                           "support_run_x": [int(xs[start]), int(xs[end - 1])],
                           "actual_support_pixels": int(support[start:end].sum()),
                           "endpoint_hint_distance_px": float(abs(x - hint)),
                           "strong_support_pixels": int(strong[start:end].sum()),
                           "gradient_thresholds": {"high": high, "low": low}})
    return max(candidates, key=lambda c: c["score"], default=None)


def fit_endpoints(points, *, tolerance=3., minimum_span=80.):
    """Deterministic pair consensus then least squares, one vote per grid row."""
    points = np.asarray(points, float).reshape(-1, 2)
    if len(points) < 3:
        return None, "fewer_than_three_row_endpoints"
    best = None
    best_relaxed = None
    for i, j in itertools.combinations(range(len(points)), 2):
        if abs(points[j, 1] - points[i, 1]) < 40:
            continue
        slope = (points[j, 0] - points[i, 0]) / (points[j, 1] - points[i, 1])
        if abs(slope) > .18:
            continue
        intercept = points[i, 0] - slope * points[i, 1]
        residual = abs(points[:, 0] - slope * points[:, 1] - intercept)
        keep = residual <= tolerance
        score = (int(keep.sum()), float(np.ptp(points[keep, 1])), -float(residual[keep].mean()))
        if best is None or score > best[0]:
            best = score, keep
        # Two noisy endpoints can shift a seed line away from the final fit.
        # Give a wider seed a chance to refit when the strict seeds lack support.
        relaxed = residual <= 2 * tolerance
        score = (int(relaxed.sum()), float(np.ptp(points[relaxed, 1])), -float(residual[relaxed].mean()))
        if best_relaxed is None or score > best_relaxed[0]:
            best_relaxed = score, relaxed
    if best is None:
        return None, "no_consistent_endpoint_line"
    keep = best[1] if best[0][0] >= 3 else best_relaxed[1]
    design = np.c_[points[:, 1], np.ones(len(points))]
    for _ in range(4):
        if keep.sum() < 3:
            return None, "fewer_than_three_inliers"
        slope, intercept = np.linalg.lstsq(design[keep], points[keep, 0], rcond=None)[0]
        keep = abs(points[:, 0] - design @ [slope, intercept]) <= tolerance
    if keep.sum() < 3:
        return None, "fewer_than_three_inliers"
    slope, intercept = np.linalg.lstsq(design[keep], points[keep, 0], rcond=None)[0]
    span = float(np.ptp(points[keep, 1]))
    if span < minimum_span or abs(slope) > .18:
        return None, "insufficient_span_or_implausible_slope"
    residual = points[:, 0] - design @ [slope, intercept]
    if np.any(np.abs(residual[keep]) > tolerance):
        return None, "inlier_residual_exceeds_tolerance"
    return {"equation": "x = slope * y + intercept (common rectified pixels)",
            "slope": float(slope), "intercept": float(intercept),
            "inlier_indices": np.flatnonzero(keep).tolist(),
            "outlier_indices": np.flatnonzero(~keep).tolist(),
            "inlier_count": int(keep.sum()), "span_pitch": span / 80.,
            "rms_rectified_px": float(np.sqrt(np.mean(residual[keep] ** 2))),
            "y_range": [float(points[keep, 1].min()), float(points[keep, 1].max())]}, None


def method2_side(slot):
    """Choose the outer side only for columns 1 and 10."""
    _, column = slot_indices(slot)
    return "left" if column == 0 else "right" if column == 9 else None


def extract_endpoint_side(image, transform, anchor, width, slot, options=None, *,
                          excluded_rows=(), low_gradient_ratio=None):
    """Return a global-side-compatible fit, with all row diagnostics retained."""
    options = options or BoundaryOptions()
    preprocessing = PreprocessingOptions()
    side = method2_side(slot)
    if side is None:
        raise ValueError("Method 2 is restricted to outer columns")
    target_row, _ = slot_indices(slot)
    points, rows = [], []
    for index, label in enumerate(ROW_LABELS):
        if label in excluded_rows:
            rows.append({"row": label, "endpoint_rectified": None,
                         "rejection_reasons": ["excluded_unreliable_last_row"]})
            continue
        delta = (index - target_row) * options.pitch_px
        row_transform = np.array([[1.,0,0],[0,1.,-delta],[0,0,1.]]) @ transform
        _, patch, valid, _, gx, gy, row_anchor = _prepare_patch(
            image, row_transform, anchor, width, options, content_mask=False,
            signal_transform=lambda p: processed_signal(p, preprocessing))
        entry = {"row": label, "rejection_reasons": [], "endpoint_rectified": None}
        rows.append(entry)
        x0, x1 = round(anchor[0]-width*options.pitch_px/2), round(anchor[0]+width*options.pitch_px/2)
        ya, yb = round(anchor[1]-.45*options.pitch_px), round(anchor[1]+.45*options.pitch_px)
        region = valid[max(0,ya):min(valid.shape[0],yb), max(0,x0):min(valid.shape[1],x1+1)]
        if region.size == 0 or region.mean() < .55:
            entry["rejection_reasons"].append("row_not_sufficiently_in_frame")
            continue
        lower = _detect_lower(gx.copy(), gy.copy(), valid, row_anchor, width, options)
        entry["lower_line"] = lower
        if lower is None:
            entry["rejection_reasons"].append("lower_edge_missing")
            continue
        if lower["coverage"] < options.minimum_bottom_coverage:
            entry["rejection_reasons"].append("lower_edge_insufficient_support")
        if lower["longest_gap_fraction"] > options.maximum_gap_fraction:
            entry["rejection_reasons"].append("lower_edge_support_gap")
        if lower["ambiguous"]:
            entry["rejection_reasons"].append("multiple_lower_edges")
        if lower["rms_rectified_px"] > options.maximum_fit_rms_px or abs(lower["slope"]) > .18:
            entry["rejection_reasons"].append("lower_edge_bad_fit")
        ep = endpoint(gx, gy, valid, lower, side, row_anchor, width, options,
                      low_gradient_ratio=low_gradient_ratio)
        entry["termination"] = ep
        if ep is None:
            entry["rejection_reasons"].append("no_uncensored_horizontal_termination")
        else:
            point = np.array(ep["point_local_rectified"]) + [0,delta]
            entry["endpoint_rectified"] = point.tolist()
            if not entry["rejection_reasons"]:
                entry["point_index"] = len(points)
                points.append(point.tolist())
    fit, reason = fit_endpoints(points, minimum_span=options.pitch_px)
    line = None
    if fit is not None:
        chosen = np.array(points)[fit["inlier_indices"]]
        line = {**fit, "origin": 0., "rejection_reasons": [],
                "support_points_rectified": chosen.tolist(), "method": "method2_row_endpoints"}
    for row in rows:
        if "point_index" in row:
            row["fit_inlier"] = fit is not None and row["point_index"] in fit["inlier_indices"]
    return {"method": "method2_row_endpoints", "line": line, "rows": rows,
            "fit_rejection_reasons": [reason] if reason else [],
            "observation_points_rectified": points}
