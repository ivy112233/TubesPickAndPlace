"""Offline endpoint inference from short side ridges around a lower divider."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .slot_boundary import _detect_lower, _map, _prepare_patch, draw_boundary


@dataclass(frozen=True)
class LocalSideOptions:
    """Spatial limits use the rectified grid pitch, not raw image pixels."""

    horizontal_half_pitch: float = .24
    vertical_span_pitch: float = .30
    junction_gap_pitch: float = .05
    minimum_total_coverage: float = .30
    minimum_branch_coverage: float = .55
    maximum_slope: float = .20
    maximum_branch_disagreement_px: float = 4.
    maximum_width_error_pitch: float = .12
    pair_ambiguity_ratio: float = .90
    distinct_endpoint_px: float = 4.

    def validate(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Local side options must be finite")
        if (not 0 < self.horizontal_half_pitch < .4
                or not 0 < self.junction_gap_pitch < self.vertical_span_pitch < .5
                or not 0 < self.minimum_total_coverage <= 1
                or not 0 < self.minimum_branch_coverage <= 1
                or not 0 < self.maximum_slope <= .4
                or not 0 < self.maximum_branch_disagreement_px <= 10
                or not 0 < self.maximum_width_error_pitch < .25
                or not 0 < self.pair_ambiguity_ratio <= 1
                or not 0 < self.distinct_endpoint_px <= 10):
            raise ValueError("Invalid local side options")


def _fit_ridge(gradient, valid, rows, origin, x_seed, slope_seed, minimum):
    points, strengths = [], []
    for y in rows:
        if not 2 <= y < gradient.shape[0] - 2:
            continue
        expected = x_seed + slope_seed * (y - origin)
        xs = np.arange(round(expected) - 2, round(expected) + 3)
        xs = xs[(xs >= 1) & (xs < gradient.shape[1] - 1)]
        xs = xs[valid[y, xs]]
        if not len(xs):
            continue
        x = int(xs[np.argmax(gradient[y, xs])])
        strength = float(gradient[y, x])
        if strength < minimum:
            continue
        a, b, c = gradient[y, x - 1:x + 2]
        denominator = a - 2 * b + c
        delta = (0. if abs(denominator) < 1e-6 else
                 float(np.clip(.5 * (a - c) / denominator, -.5, .5)))
        points.append([x + delta, float(y)])
        strengths.append(min(strength, 12.))
    if len(points) < 6:
        return None
    points, strengths = np.array(points), np.array(strengths)
    design = np.c_[points[:, 1] - origin, np.ones(len(points))]
    keep = np.ones(len(points), bool)
    for _ in range(3):
        if keep.sum() < 6:
            return None
        coefficients = np.linalg.lstsq(
            design[keep] * np.sqrt(strengths[keep, None]),
            points[keep, 0] * np.sqrt(strengths[keep]), rcond=None)[0]
        keep = abs(points[:, 0] - design @ coefficients) <= 1.75
    if keep.sum() < 6:
        return None
    # Refit to the final inliers; all reported fit metrics use this same set.
    coefficients = np.linalg.lstsq(
        design[keep] * np.sqrt(strengths[keep, None]),
        points[keep, 0] * np.sqrt(strengths[keep]), rcond=None)[0]
    rms = float(np.sqrt(np.mean((points[keep, 0] - design[keep] @ coefficients) ** 2)))
    return coefficients, points[keep], strengths[keep], rms


def _short_side_candidates(gx, gy, valid, bottom, hint, name, options, settings):
    pitch = options.pitch_px
    y0 = float(bottom["intercept"] + bottom["slope"] * (hint - bottom["origin"]))
    span, gap = round(pitch * settings.vertical_span_pitch), round(pitch * settings.junction_gap_pitch)
    offsets = np.r_[np.arange(-span, -gap + 1), np.arange(gap, span + 1)]
    rows = np.rint(y0 + offsets).astype(int)
    half = pitch * settings.horizontal_half_pitch
    # Match aperture-facing transitions: bright-to-dark on the left, dark-to-bright
    # on the right. Lower/upper evidence uses the same polarity and geometric line.
    gradient = (-gx if name == "left" else gx).copy()
    gradient[abs(gy) > abs(gx) * .7] = 0
    seeds = []
    for x in np.arange(hint - half, hint + half + .1, 1.):
        best = None
        for slope in np.linspace(-settings.maximum_slope, settings.maximum_slope, 9):
            xs = np.rint(x + slope * (rows - y0)).astype(int)
            inside = ((rows >= 2) & (rows < gx.shape[0] - 2)
                      & (xs >= 2) & (xs < gx.shape[1] - 2))
            strengths = np.zeros(len(rows))
            yy, xx = rows[inside], xs[inside]
            strengths[inside] = np.where(valid[yy, xx], gradient[yy, xx], 0.)
            score = float(np.minimum(strengths.clip(0), 12).mean())
            if best is None or score > best[0]:
                best = (score, float(x), float(slope))
        seeds.append(best)
    candidates = []
    for _, x, slope in sorted(seeds, reverse=True):
        fit = _fit_ridge(gradient, valid, rows, y0, x, slope, options.minimum_gradient)
        if fit is None:
            continue
        coefficients, points, strengths, rms = fit
        slope, intercept = map(float, coefficients)
        upper = points[:, 1] < y0
        upper_coverage = float(upper.sum() / (offsets < 0).sum())
        lower_coverage = float((~upper).sum() / (offsets > 0).sum())
        coverage = float(len(points) / len(rows))
        reasons = []
        if coverage < settings.minimum_total_coverage:
            reasons.append("insufficient_total_support")
        if max(upper_coverage, lower_coverage) < settings.minimum_branch_coverage:
            reasons.append("neither_short_branch_supported")
        if rms > options.maximum_fit_rms_px or abs(slope) > settings.maximum_slope:
            reasons.append("bad_local_side_fit")
        if abs(intercept - hint) > half:
            reasons.append("side_outside_search_window")
        branch_positions = {}
        for branch, selection, fraction in (("upper", upper, upper_coverage),
                                             ("lower", ~upper, lower_coverage)):
            if fraction >= settings.minimum_branch_coverage and selection.sum() >= 6:
                branch_positions[branch] = float(np.linalg.lstsq(
                    np.c_[points[selection, 1] - y0, np.ones(selection.sum())],
                    points[selection, 0], rcond=None)[0][1])
        disagreement = (abs(branch_positions["upper"] - branch_positions["lower"])
                        if len(branch_positions) == 2 else None)
        if disagreement is not None and disagreement > settings.maximum_branch_disagreement_px:
            reasons.append("upper_lower_side_disagree")
        score = (coverage + .4 * max(upper_coverage, lower_coverage)
                 + .5 * float(strengths.mean() / 12) - .10 * rms
                 - .002 * abs(intercept - hint))
        item = {"slope": slope, "intercept": intercept, "origin": y0,
                "coverage": coverage, "upper_coverage": upper_coverage,
                "lower_coverage": lower_coverage, "rms_rectified_px": rms,
                "branch_intercepts": branch_positions, "branch_disagreement_px": disagreement,
                "support_points_rectified": points.tolist(), "score": score,
                "rejection_reasons": reasons}
        candidates.append(item)
    # Many seed positions converge on the same ridge. Keep its best fit once;
    # separated ridges remain independent hypotheses for the pair ambiguity gate.
    unique = []
    for item in sorted(candidates, key=lambda c: (bool(c["rejection_reasons"]), -c["score"])):
        if any(abs(item["intercept"] - other["intercept"]) < 2. for other in unique):
            continue
        unique.append(item)
    return {"search_hint_rectified": [float(hint), y0],
            "search_y_intervals_rectified": [[float(rows[0]), float(rows[len(rows) // 2 - 1])],
                                             [float(rows[len(rows) // 2]), float(rows[-1])]],
            "candidates": unique, "accepted_count": sum(not c["rejection_reasons"] for c in unique)}


def _intersection(bottom, side):
    a, b = bottom["slope"], bottom["intercept"] - bottom["slope"] * bottom["origin"]
    c, d = side["slope"], side["intercept"] - side["slope"] * side["origin"]
    denominator = 1 - a * c
    if abs(denominator) < .2:
        return None
    x = (c * b + d) / denominator
    return [float(x), float(a * x + b)]


def extract_local_side_intersections(image, image_to_rectified, *, lower_anchor_rectified,
                                     clear_width_pitch, options=None, side_options=None,
                                     signal_transform=None):
    """Fit short sides above/below the lower line and retain ambiguous alternatives."""
    settings = side_options or LocalSideOptions()
    settings.validate()
    options, patch, valid, _, gx, gy, anchor = _prepare_patch(
        image, image_to_rectified, lower_anchor_rectified, clear_width_pitch,
        options, content_mask=False, signal_transform=signal_transform)
    bottom = _detect_lower(gx, gy, valid, anchor, clear_width_pitch, options)
    reasons, local, pairs, rejected_pairs = [], {}, [], []
    chosen = endpoints = midpoint = None
    if bottom is None:
        reasons.append("lower_edge_missing")
    else:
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
            local[name] = _short_side_candidates(gx, gy, valid, bottom, hint, name, options, settings)
            if not local[name]["accepted_count"]:
                reasons.append(f"{name}_local_side_missing")
        for li, left in enumerate(local["left"]["candidates"]):
            for ri, right in enumerate(local["right"]["candidates"]):
                if left["rejection_reasons"] or right["rejection_reasons"]:
                    continue
                ll, rr = _intersection(bottom, left), _intersection(bottom, right)
                if ll is None or rr is None:
                    continue
                points = np.array([ll, rr])
                width = points[1, 0] - points[0, 0]
                pair_reasons = []
                if not .70 * pitch <= width <= 1.12 * pitch:
                    pair_reasons.append("implausible_width_or_reversed_pair")
                if abs(width - 2 * half) > pitch * settings.maximum_width_error_pitch:
                    pair_reasons.append("width_differs_from_clear_opening")
                if abs(points[:, 0].mean() - anchor[0]) > pitch * .20:
                    pair_reasons.append("pair_centre_outside_neighbourhood")
                pair = {"side_indices": [li, ri], "corners_rectified": points.tolist(),
                        "width_pitch": float(width / pitch),
                        "score": float(left["score"] + right["score"] - .01 * abs(width - 2 * half))}
                if pair_reasons:
                    rejected_pairs.append({**pair, "rejection_reasons": pair_reasons})
                else:
                    pairs.append(pair)
        pairs.sort(key=lambda p: p["score"], reverse=True)
        if pairs:
            chosen = pairs[0]
            points = np.array(chosen["corners_rectified"])
            for alternative in pairs[1:]:
                separation = np.max(abs(np.array(alternative["corners_rectified"])[:, 0] - points[:, 0]))
                if (separation >= settings.distinct_endpoint_px
                        and alternative["score"] >= chosen["score"] * settings.pair_ambiguity_ratio):
                    reasons.append("ambiguous_side_pair")
                    break
            inverse = np.linalg.inv(np.asarray(image_to_rectified))
            endpoints = _map(points, inverse).tolist()
            midpoint = _map(points.mean(axis=0)[None], inverse)[0].tolist()
            raw = np.asarray(endpoints)
            if not np.isfinite(raw).all() or not np.all(
                    (raw[:, 0] >= 0) & (raw[:, 0] < image.shape[1])
                    & (raw[:, 1] >= 0) & (raw[:, 1] < image.shape[0])):
                reasons.append("intersection_outside_image")
        elif not any("local_side_missing" in r for r in reasons):
            reasons.append("no_geometrically_valid_side_pair")
    result = {"kind": "offline_local_side_intersections", "schema_version": 1,
              "method": "lower_line_and_short_sides", "content_mask": False,
              "status": "candidate" if not reasons and midpoint is not None else "rejected",
              "rejection_reasons": reasons, "review_required": True,
              "slot_identity_verified": False, "plane_verified": False, "servo_ready": False,
              "pixel_coordinates": "raw_color_pixels", "options": asdict(options),
              "side_options": asdict(settings), "image_to_rectified": np.asarray(image_to_rectified).tolist(),
              "lower_anchor_rectified": anchor.tolist(), "clear_width_pitch": float(clear_width_pitch),
              "edge_convention": "lower bright-to-dark edge; aperture-facing signed side ridges above/below it",
              "midpoint_definition": "midpoint of line intersections in rectified plane mapped to raw pixels",
              "lines_rectified": {"lower": bottom}, "local_sides": local,
              "side_pairs": pairs, "selected_pair": chosen, "pair_geometry_rejections": rejected_pairs,
              "diagnostic_endpoints_uv": endpoints, "diagnostic_midpoint_uv": midpoint,
              "endpoints_uv": endpoints if not reasons else None,
              "midpoint_uv": midpoint if not reasons else None}
    return result, patch, valid


def draw_local_sides(image, result, *, label=""):
    """Draw only the short side extents used by this method, plus search windows."""
    overlay = draw_boundary(image, result, label=label)
    inverse = np.linalg.inv(np.asarray(result["image_to_rectified"]))
    half = result["side_options"]["horizontal_half_pitch"] * result["options"]["pitch_px"]
    chosen = result["selected_pair"]
    for index, (name, local) in enumerate(result["local_sides"].items()):
        hint = local["search_hint_rectified"][0]
        for y0, y1 in local["search_y_intervals_rectified"]:
            polygon = _map([[hint - half, y0], [hint + half, y0],
                            [hint + half, y1], [hint - half, y1]], inverse)
            cv2.polylines(overlay, [np.rint(polygon).astype(np.int32)], True, (180, 130, 80), 1)
        for i, side in enumerate(local["candidates"]):
            if side["rejection_reasons"]:
                continue
            selected = chosen is not None and chosen["side_indices"][index] == i
            colour = (255, 0, 255) if selected else (160, 160, 160)
            for branch, (y0, y1) in zip(("upper", "lower"), local["search_y_intervals_rectified"]):
                if side[f"{branch}_coverage"] < result["side_options"]["minimum_branch_coverage"]:
                    continue
                points = np.array([[side["intercept"] + side["slope"] * (y - side["origin"]), y]
                                   for y in (y0, y1)])
                raw = np.rint(_map(points, inverse)).astype(int)
                cv2.line(overlay, tuple(raw[0]), tuple(raw[1]), colour, 2 if selected else 1, cv2.LINE_AA)
    return overlay
