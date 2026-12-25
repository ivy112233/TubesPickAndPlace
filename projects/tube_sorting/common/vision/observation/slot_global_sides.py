"""Fit visible grid-column side evidence across the full image, without color masks."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .slot_boundary import _detect_lower, _map, _prepare_patch
from .slot_detection import PreprocessingOptions, processed_signal
from .slot_local_sides import _intersection


@dataclass(frozen=True)
class GlobalSideOptions:
    """Robust fit limits in the existing rectified grid coordinate system."""

    search_half_pitch: float = .30
    maximum_slope: float = .12
    inlier_distance_px: float = 2.
    minimum_span_pitch: float = 2.
    minimum_supported_bins: int = 3
    minimum_points_per_bin: int = 8
    minimum_row_coverage: float = .12
    maximum_rms_px: float = 1.5
    maximum_width_error_pitch: float = .12  # Retained lower-width tolerance.
    maximum_pair_width_px: float = 90.  # Absolute upper limit in rectified pixels.
    maximum_centre_error_pitch: float = .5

    def validate(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Global side options must be finite")
        if (not 0 < self.search_half_pitch < .45
                or not 0 < self.maximum_slope <= .3
                or not .5 <= self.inlier_distance_px <= 4
                or not 1 <= self.minimum_span_pitch <= 8
                or type(self.minimum_supported_bins) is not int or self.minimum_supported_bins < 2
                or type(self.minimum_points_per_bin) is not int or self.minimum_points_per_bin < 3
                or not 0 < self.minimum_row_coverage <= 1
                or not 0 < self.maximum_rms_px <= 3
                or not 0 < self.maximum_width_error_pitch < .3
                or self.maximum_pair_width_px <= 0
                or not 0 < self.maximum_centre_error_pitch <= .5):
            raise ValueError("Invalid global side options")


def _global_atlas(image, transform, pitch, preprocessing):
    corners = np.array([[0, 0], [image.shape[1] - 1, 0],
                        [image.shape[1] - 1, image.shape[0] - 1], [0, image.shape[0] - 1]], float)
    homogeneous = np.c_[corners, np.ones(4)] @ transform.T
    if np.min(homogeneous[:, 2]) <= 1e-6:
        raise ValueError("Full-image rectification crosses the homography horizon")
    projected = _map(corners, transform)
    y0, y1 = int(np.floor(projected[:, 1].min())) - 2, int(np.ceil(projected[:, 1].max())) + 3
    if y1 - y0 > pitch * 20:
        raise ValueError("Full-image rectification is too large")
    offset = np.array([[1., 0, 0], [0, 1., -y0], [0, 0, 1.]])
    atlas_transform = offset @ transform
    shape = (pitch * 4, y1 - y0)
    patch = cv2.warpPerspective(image, atlas_transform, shape)
    coverage = cv2.warpPerspective(np.ones(image.shape[:2], np.uint8), atlas_transform,
                                   shape, flags=cv2.INTER_NEAREST).astype(bool)
    signal = processed_signal(patch, preprocessing)
    smooth = cv2.GaussianBlur(signal.astype(np.float32), (5, 5), .8)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8
    vertical = abs(gx)
    vertical[abs(gy) > abs(gx) * .7] = 0
    return patch, coverage, signal, vertical, y0


def _observations(vertical, valid, hint, y_offset, pitch, settings, minimum, *, x_range=None):
    half = pitch * settings.search_half_pitch
    low, high = x_range if x_range is not None else (hint - half, hint + half)
    x0, x1 = max(2, int(low)), min(vertical.shape[1] - 2, int(high) + 1)
    if x0 >= x1:
        return np.empty((0, 2)), np.empty(0), 0
    # Find all horizontal maxima in one pass, then preserve the original
    # strongest-first suppression within each row (leftmost wins a tie).
    coverage = valid[2:-2, x0:x1]
    available_rows = int(coverage.any(axis=1).sum())
    g = vertical[2:-2, x0:x1]
    peaks = ((g >= minimum) & coverage & (g >= vertical[2:-2, x0-1:x1-1])
             & (g > vertical[2:-2, x0+1:x1+1]))
    # Suppress neighbours of the strongest remaining peak in every row at
    # once. argmax takes the leftmost maximum, just like the stable sort.
    scores = np.where(peaks, g, -np.inf)
    selected = np.full((len(g), 6), -1, dtype=int)
    rows = np.arange(len(g))
    for rank in range(selected.shape[1]):
        xs = scores.argmax(axis=1)
        active = np.isfinite(scores[rows, xs])
        if not active.any():
            break
        selected[active, rank] = xs[active] + x0
        neighbours = np.clip(xs[active, None] + np.arange(-2, 3), 0, scores.shape[1] - 1)
        scores[rows[active, None], neighbours] = -np.inf

    row, rank = np.nonzero(selected >= 0)
    x, y = selected[row, rank], row + 2
    a, b, c = vertical[y, x - 1], vertical[y, x], vertical[y, x + 1]
    # Preserve the scalar fit's float32 subtraction and float64 division.
    denominator = a - 2 * b.astype(float) + c
    delta = np.divide(.5 * (a - c).astype(float), denominator,
                      out=np.zeros(len(x)), where=abs(denominator) >= 1e-6)
    points = np.column_stack((x + np.clip(delta, -.5, .5), y + y_offset))
    return points, np.minimum(b.astype(float), 12.), available_rows


def _nearest_inliers(points, strengths, origin, slope, intercept, tolerance):
    residual = abs(points[:, 0] - (intercept + slope * (points[:, 1] - origin)))
    indices = np.flatnonzero(residual <= tolerance)
    if len(indices) < 2:
        return indices
    # Points from _observations are grouped by row. Keep the first winner
    # on equal merit, and preserve the row order for the least squares fit.
    rows = points[indices, 1]
    if np.any(rows[1:] < rows[:-1]):
        indices = indices[np.argsort(rows, kind="stable")]
        rows = points[indices, 1]
    starts = np.flatnonzero(rows[1:] != rows[:-1]) + 1
    if len(starts) == len(indices) - 1:
        return indices
    starts = np.concatenate(([0], starts))
    merit = strengths[indices] - 3 * residual[indices]
    best = np.maximum.reduceat(merit, starts)
    winners = merit == np.repeat(best, np.diff(np.append(starts, len(merit))))
    first = np.minimum.reduceat(np.where(winners, np.arange(len(merit)), len(merit)), starts)
    return indices[first]


def _global_candidates(points, strengths, available_rows, hint, origin, pitch, settings, *, x_range=None):
    """Search/refine internal line parameters before choosing one final line."""
    if len(points) < 12:
        return []
    half = pitch * settings.search_half_pitch
    low, high = x_range if x_range is not None else (hint - half, hint + half)
    models = []
    # A deterministic coarse Hough-like vote supplies robust seeds. Only ridge points
    # near each hypothesis count; disconnected visible pieces can support one line.
    # Band membership is independent of the line. Group once and tally all
    # intercept hypotheses for one slope together, retaining the per-band cap.
    ordered = points[np.argsort(points[:, 1])]
    dy = ordered[:, 1] - origin
    starts = np.r_[0, np.flatnonzero(np.diff(np.floor(dy / pitch))) + 1]
    offsets = np.arange(low, high + .1, 1.)
    for slope in np.linspace(-settings.maximum_slope, settings.maximum_slope, 25):
        intercepts = ordered[:, 0] - slope * dy
        near = abs(intercepts - offsets[:, None]) <= settings.inlier_distance_px
        counts = np.add.reduceat(near, starts, axis=1)
        scores = np.minimum(counts, pitch * .5).sum(axis=1)
        for index in np.flatnonzero(counts.sum(axis=1) >= 12):
            models.append((float(scores[index]), float(slope), float(offsets[index])))
    models.sort(reverse=True)
    seeds = []
    for model in models:
        if any(abs(model[2] - s[2]) < 2 and abs(model[1] - s[1]) < .025 for s in seeds):
            continue
        seeds.append(model)
        if len(seeds) == 80:
            break
    candidates = []
    design = np.column_stack((points[:, 1] - origin, np.ones(len(points))))
    weights = np.sqrt(strengths)
    weighted_design = design * weights[:, None]
    weighted_x = points[:, 0] * weights
    for _, slope, intercept in seeds:
        previous = None
        for _ in range(4):
            keep = _nearest_inliers(points, strengths, origin, slope, intercept, settings.inlier_distance_px)
            # Identical inliers give exactly the same weighted least squares fit.
            if len(keep) < 12 or np.array_equal(keep, previous):
                break
            previous = keep
            slope, intercept = np.linalg.lstsq(weighted_design[keep], weighted_x[keep], rcond=None)[0]
        else:
            # Only a fit on the final iteration can have changed the inliers.
            keep = _nearest_inliers(points, strengths, origin, slope, intercept, settings.inlier_distance_px)
        if len(keep) < 12:
            continue
        selected = points[keep]
        residual = selected[:, 0] - intercept - slope * (selected[:, 1] - origin)
        rms = float(np.sqrt(np.mean(residual ** 2)))
        bins, counts = np.unique(np.floor((selected[:, 1] - origin) / pitch).astype(int), return_counts=True)
        populated = int((counts >= settings.minimum_points_per_bin).sum())
        span = float(np.ptp(selected[:, 1]) / pitch)
        coverage = len(keep) / max(1, available_rows)
        reasons = []
        if populated < settings.minimum_supported_bins:
            reasons.append("too_few_supported_grid_rows")
        if span < settings.minimum_span_pitch:
            reasons.append("global_side_span_too_short")
        if coverage < settings.minimum_row_coverage:
            reasons.append("global_side_support_too_sparse")
        if rms > settings.maximum_rms_px or abs(slope) > settings.maximum_slope:
            reasons.append("bad_global_side_fit")
        if not low <= intercept <= high:
            reasons.append("global_side_outside_target_column")
        support = float(np.minimum(counts, pitch * .5).sum() / max(1, available_rows))
        score = (support * 2 + coverage + .06 * populated
                 + .2 * float(strengths[keep].mean() / 12) - .08 * rms
                 - .002 * abs(intercept - hint))
        candidates.append({"slope": float(slope), "intercept": float(intercept), "origin": float(origin),
                           "score": score, "rms_rectified_px": rms, "row_coverage": coverage,
                           "span_pitch": span, "supported_grid_rows": populated,
                           "grid_row_bins": bins.tolist(), "grid_row_support_counts": counts.tolist(),
                           "support_points_rectified": selected.tolist(), "rejection_reasons": reasons})
    unique = []
    for item in sorted(candidates, key=lambda c: (bool(c["rejection_reasons"]), -c["score"])):
        if any(abs(item["intercept"] - other["intercept"]) < 2.
               and abs(item["slope"] - other["slope"]) < .025 for other in unique):
            continue
        unique.append(item)
    return unique[:12]


def _best_supported_pair(candidates, bottom, centre, min_width, max_width,
                         centre_tolerance, nominal_width):
    """Rank geometrically valid pairs by edge evidence, then nominal width."""
    best_key, best_pair = None, None
    for left in candidates["left"]:
        ll = _intersection(bottom, left)
        if ll is None or ll[0] >= centre:
            continue
        for right in candidates["right"]:
            rr = _intersection(bottom, right)
            if rr is None or rr[0] <= centre:
                continue
            width = rr[0] - ll[0]
            if not min_width <= width <= max_width or abs((ll[0] + rr[0]) / 2 - centre) > centre_tolerance:
                continue
            key = (-left.get("score", 0.) - right.get("score", 0.),
                   abs(width - nominal_width))
            if best_key is None or key < best_key:
                best_key, best_pair = key, (left, right)
    return best_pair


def extract_global_side_intersections(image, image_to_rectified, *, lower_anchor_rectified,
                                      clear_width_pitch, options=None, preprocessing=None,
                                      global_options=None, side_overrides=None, lower_override=None,
                                      expand_side_search=False):
    """Use the unchanged local lower line and globally visible side-column ridges."""
    settings = global_options or GlobalSideOptions()
    settings.validate()
    preprocessing = preprocessing or PreprocessingOptions()
    preprocessing.validate()
    options, local_patch, local_valid, _, gx, gy, anchor = _prepare_patch(
        image, image_to_rectified, lower_anchor_rectified, clear_width_pitch, options,
        content_mask=False, signal_transform=lambda p: processed_signal(p, preprocessing))
    bottom = (lower_override["line"] if lower_override is not None else
              _detect_lower(gx, gy, local_valid, anchor, clear_width_pitch, options))
    if callable(side_overrides):
        side_overrides = side_overrides() if bottom is not None else {}
    transform = np.asarray(image_to_rectified, float)
    atlas, valid, signal, vertical, y_offset = _global_atlas(image, transform, options.pitch_px, preprocessing)
    reasons, local = [], {}
    endpoints = midpoint = intersections = None
    side_search = "nominal"
    if lower_override is not None:
        reasons.extend(lower_override["rejection_reasons"])
    if bottom is None:
        reasons.append("lower_edge_missing")
    else:
        if lower_override is None:
            if bottom["coverage"] < options.minimum_bottom_coverage:
                reasons.append("lower_edge_insufficient_support")
            if bottom["longest_gap_fraction"] > options.maximum_gap_fraction:
                reasons.append("lower_edge_support_gap")
            if bottom["ambiguous"]:
                reasons.append("multiple_lower_edges")
        if bottom["rms_rectified_px"] > options.maximum_fit_rms_px or abs(bottom["slope"]) > .18:
            reasons.append("lower_edge_bad_fit")
        pitch = options.pitch_px
        half = pitch * clear_width_pitch / 2
        minimum_width = max(.7 * pitch, 2 * half - settings.maximum_width_error_pitch * pitch)
        def fit_side(name, hint, x_range=None):
            if side_overrides is not None and name in side_overrides:
                side = {"hint_x_rectified": float(hint), **side_overrides[name]}
                line = side["line"]
                return side, [] if line is None else [line]
            points, strengths, available = _observations(vertical, valid, hint, y_offset, pitch,
                                                        settings, options.minimum_gradient, x_range=x_range)
            candidates = _global_candidates(points, strengths, available, hint, bottom["intercept"], pitch,
                                            settings, x_range=x_range)
            usable = [line for line in candidates if not line["rejection_reasons"]]
            side = {"method": "method1_vertical_ridges", "hint_x_rectified": float(hint),
                    "available_rows": available, "observation_points_rectified": points.tolist(),
                    "line": next(iter(usable), None),
                    "fit_rejection_reasons": candidates[0]["rejection_reasons"] if candidates and not usable else []}
            if x_range is not None:
                side["search_x_range_rectified"] = list(x_range)
            return side, usable

        centre, reach = anchor[0], settings.maximum_pair_width_px
        centre_tolerance = settings.maximum_centre_error_pitch * pitch
        hints = {"left": centre - half, "right": centre + half}
        local = {name: fit_side(name, hint)[0] for name, hint in hints.items()}
        if expand_side_search and not reasons:
            original = {name: [side["line"]] if side["line"] is not None else []
                        for name, side in local.items()}
            if _best_supported_pair(original, bottom, centre, minimum_width, reach,
                                    centre_tolerance, 2 * half) is None:
                expanded = {}
                candidates = {}
                for name, bounds in (("left", (centre - reach, centre)), ("right", (centre, centre + reach))):
                    expanded[name], candidates[name] = fit_side(name, hints[name], bounds)
                pair = _best_supported_pair(candidates, bottom, centre, minimum_width, reach,
                                            centre_tolerance, 2 * half)
                if pair is None:
                    reasons.append("no_valid_pair_bracketing_target")
                    side_search = "expanded_no_pair"
                else:
                    local = expanded
                    local["left"]["line"], local["right"]["line"] = pair
                    side_search = "expanded"
        for name, side in local.items():
            if side["line"] is None:
                method = "method2" if side_overrides is not None and name in side_overrides else "global"
                reasons.append(f"{name}_{method}_side_missing")
        left, right = local["left"]["line"], local["right"]["line"]
        if left is not None and right is not None:
            ll, rr = _intersection(bottom, left), _intersection(bottom, right)
            if ll is None or rr is None:
                reasons.append("ill_conditioned_intersection")
            else:
                intersections = np.array([ll, rr])
        if intersections is not None:
            width = float(intersections[1, 0] - intersections[0, 0])
            if not minimum_width <= width <= settings.maximum_pair_width_px:
                reasons.append("implausible_global_pair_width")
            if abs(intersections[:, 0].mean() - anchor[0]) > settings.maximum_centre_error_pitch * pitch:
                reasons.append("global_pair_centre_outside_target")
            inverse = np.linalg.inv(transform)
            endpoints = _map(intersections, inverse).tolist()
            midpoint = _map(intersections.mean(axis=0)[None], inverse)[0].tolist()
            raw = np.array(endpoints)
            if not np.isfinite(raw).all() or not np.all((raw[:, 0] >= 0) & (raw[:, 0] < image.shape[1])
                                                       & (raw[:, 1] >= 0) & (raw[:, 1] < image.shape[0])):
                reasons.append("intersection_outside_image")
    result = {"kind": "offline_global_side_intersections", "schema_version": 2,
              "selection_strategy": "nominal_then_expanded_side_search" if expand_side_search else "best_valid_line_per_side",
              "side_search": side_search,
              "status": "candidate" if not reasons and midpoint is not None else "rejected",
              "rejection_reasons": reasons, "content_mask": False, "review_required": True,
              "slot_identity_verified": False, "plane_verified": False, "servo_ready": False,
              "image_to_rectified": transform.tolist(), "lower_anchor_rectified": anchor.tolist(),
              "clear_width_pitch": float(clear_width_pitch), "options": asdict(options),
              "preprocessing": asdict(preprocessing), "global_options": asdict(settings),
              "atlas_y_offset": y_offset, "atlas_size_wh": [atlas.shape[1], atlas.shape[0]],
              "pixel_coordinates": "raw_color_pixels", "lines_rectified": {"lower": bottom},
              "global_sides": local,
              "intersections_rectified": intersections.tolist() if intersections is not None else None,
              "diagnostic_endpoints_uv": endpoints, "diagnostic_midpoint_uv": midpoint,
              "endpoints_uv": endpoints if not reasons else None, "midpoint_uv": midpoint if not reasons else None,
              "edge_convention": "dominant unsigned vertical ridges across full visible target-column bands",
              "midpoint_definition": "rectified-plane midpoint of fitted side/lower intersections mapped to raw pixels"}
    return result, {"local_rgb": local_patch, "global_rgb": atlas, "global_signal": signal,
                    "vertical_gradient": vertical, "source_coverage": valid}


def draw_global_sides(image, result, *, show_support=False, show_lines=True):
    """Show full-image fitted lines, the unchanged lower line, endpoints and midpoint."""
    overlay = image.copy()
    inverse = np.linalg.inv(np.array(result["image_to_rectified"]))
    bottom = result["lines_rectified"]["lower"]
    if bottom is None:
        return overlay
    for i, name in enumerate(("left", "right")):
        side = result["global_sides"].get(name, {}).get("line")
        if side is not None:
            points = np.array(side["support_points_rectified"])
            if show_support:
                for p in np.rint(_map(points[::3], inverse)).astype(int):
                    cv2.circle(overlay, tuple(p), 1, (255, 255, 0) if i == 0 else (255, 0, 255), -1)
            ys = np.array([result["atlas_y_offset"], result["atlas_y_offset"] + result["atlas_size_wh"][1] - 1])
            xx = side["intercept"] + side["slope"] * (ys - side["origin"])
            raw = np.rint(_map(np.c_[xx, ys], inverse)).astype(int)
            c = (255, 255, 0) if i == 0 else (255, 0, 255)
            if show_lines:
                cv2.line(overlay, tuple(raw[0]), tuple(raw[1]), c, 1, cv2.LINE_AA)
    xs = np.array([result["lower_anchor_rectified"][0] - 60, result["lower_anchor_rectified"][0] + 60])
    ys = bottom["intercept"] + bottom["slope"] * (xs - bottom["origin"])
    raw = np.rint(_map(np.c_[xs, ys], inverse)).astype(int)
    cv2.line(overlay, tuple(raw[0]), tuple(raw[1]), (255, 100, 0), 1, cv2.LINE_AA)
    if result["diagnostic_endpoints_uv"]:
        points = np.rint(result["diagnostic_endpoints_uv"]).astype(int)
        cv2.line(overlay, tuple(points[0]), tuple(points[1]), (0, 255, 255), 2, cv2.LINE_AA)
        for p in points:
            cv2.circle(overlay, tuple(p), 4, (0, 255, 255), 1, cv2.LINE_AA)
        centre = tuple(np.rint(result["diagnostic_midpoint_uv"]).astype(int))
        cv2.drawMarker(overlay, centre, (0, 255, 0), cv2.MARKER_CROSS, 17, 2)
    cv2.putText(overlay, f"{result.get('slot', '')} global fit | {result['status']} | REVIEW ONLY", (7, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 255, 255), 1, cv2.LINE_AA)
    return overlay
