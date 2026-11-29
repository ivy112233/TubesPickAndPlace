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


def _observations(vertical, valid, hint, y_offset, pitch, settings, minimum):
    half = pitch * settings.search_half_pitch
    x0, x1 = max(2, int(hint - half)), min(vertical.shape[1] - 2, int(hint + half) + 1)
    points, strengths = [], []
    available_rows = 0
    for y in range(2, vertical.shape[0] - 2):
        if not valid[y, x0:x1].any():
            continue
        available_rows += 1
        xs = np.arange(x0, x1)
        g = vertical[y, xs]
        peaks = xs[(g >= minimum) & valid[y, xs]
                   & (g >= vertical[y, xs - 1]) & (g > vertical[y, xs + 1])]
        selected = []
        for x in sorted(peaks, key=lambda x: float(vertical[y, x]), reverse=True):
            if any(abs(x - other) < 3 for other in selected):
                continue
            a, b, c = vertical[y, x - 1:x + 2]
            denominator = a - 2 * b + c
            delta = 0. if abs(denominator) < 1e-6 else float(np.clip(.5 * (a - c) / denominator, -.5, .5))
            points.append([x + delta, float(y + y_offset)])
            strengths.append(float(min(b, 12.)))
            selected.append(x)
            if len(selected) == 6:
                break
    return np.asarray(points, float).reshape(-1, 2), np.asarray(strengths), available_rows


def _nearest_inliers(points, strengths, origin, slope, intercept, tolerance):
    residual = abs(points[:, 0] - (intercept + slope * (points[:, 1] - origin)))
    indices = np.flatnonzero(residual <= tolerance)
    # One contribution per image row prevents thick/duplicated edges from inflating support.
    chosen = {}
    for index in indices:
        row = points[index, 1]
        merit = strengths[index] - 3 * residual[index]
        if row not in chosen or merit > chosen[row][0]:
            chosen[row] = (merit, index)
    return np.array([item[1] for item in chosen.values()], int)


def _global_candidates(points, strengths, available_rows, hint, origin, pitch, settings):
    """Search/refine internal line parameters before choosing one final line."""
    if len(points) < 12:
        return []
    half = pitch * settings.search_half_pitch
    models = []
    # A deterministic coarse Hough-like vote supplies robust seeds. Only ridge points
    # near each hypothesis count; disconnected visible pieces can support one line.
    for slope in np.linspace(-settings.maximum_slope, settings.maximum_slope, 25):
        intercepts = points[:, 0] - slope * (points[:, 1] - origin)
        for intercept in np.arange(hint - half, hint + half + .1, 1.):
            near = abs(intercepts - intercept) <= settings.inlier_distance_px
            if near.sum() < 12:
                continue
            bins = np.floor((points[near, 1] - origin) / pitch).astype(int)
            _, counts = np.unique(bins, return_counts=True)
            # Cap the contribution of one grid-row band to resist a single tube outline.
            score = float(np.minimum(counts, pitch * .5).sum())
            models.append((score, float(slope), float(intercept)))
    models.sort(reverse=True)
    seeds = []
    for model in models:
        if any(abs(model[2] - s[2]) < 2 and abs(model[1] - s[1]) < .025 for s in seeds):
            continue
        seeds.append(model)
        if len(seeds) == 80:
            break
    candidates = []
    for _, slope, intercept in seeds:
        for _ in range(4):
            keep = _nearest_inliers(points, strengths, origin, slope, intercept, settings.inlier_distance_px)
            if len(keep) < 12:
                break
            design = np.c_[points[keep, 1] - origin, np.ones(len(keep))]
            weights = np.sqrt(strengths[keep])
            slope, intercept = np.linalg.lstsq(design * weights[:, None],
                                              points[keep, 0] * weights, rcond=None)[0]
        if len(keep) < 12:
            continue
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
        if abs(intercept - hint) > half:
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


def extract_global_side_intersections(image, image_to_rectified, *, lower_anchor_rectified,
                                      clear_width_pitch, options=None, preprocessing=None,
                                      global_options=None, side_overrides=None, lower_override=None):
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
        for name, hint in (("left", anchor[0] - half), ("right", anchor[0] + half)):
            if side_overrides is not None and name in side_overrides:
                local[name] = {"hint_x_rectified": float(hint), **side_overrides[name]}
                if local[name]["line"] is None:
                    reasons.append(f"{name}_method2_side_missing")
                continue
            points, strengths, available = _observations(vertical, valid, hint, y_offset, pitch,
                                                        settings, options.minimum_gradient)
            candidates = _global_candidates(points, strengths, available, hint, bottom["intercept"], pitch, settings)
            best = next((line for line in candidates if not line["rejection_reasons"]), None)
            local[name] = {"method": "method1_vertical_ridges", "hint_x_rectified": float(hint), "available_rows": available,
                           "observation_points_rectified": points.tolist(), "line": best,
                           "fit_rejection_reasons": (candidates[0]["rejection_reasons"]
                                                     if candidates and best is None else [])}
            if best is None:
                reasons.append(f"{name}_global_side_missing")
        left, right = local["left"]["line"], local["right"]["line"]
        if left is not None and right is not None:
            ll, rr = _intersection(bottom, left), _intersection(bottom, right)
            if ll is None or rr is None:
                reasons.append("ill_conditioned_intersection")
            else:
                intersections = np.array([ll, rr])
        if intersections is not None:
            width = float(intersections[1, 0] - intersections[0, 0])
            minimum_width = max(.7 * pitch, 2 * half - settings.maximum_width_error_pitch * pitch)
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
              "selection_strategy": "best_valid_line_per_side",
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
