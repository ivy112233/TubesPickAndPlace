"""Current-frame placement geometry under partial tube occlusion.

Only placement uses these helpers. Frame edges anchor integer slot identity;
red caps and dark tool pixels never contribute divider evidence.
"""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np


def _runs(mask):
    points = np.flatnonzero(mask)
    return [r for r in np.split(points, np.flatnonzero(np.diff(points) > 1) + 1)
            if len(r)]


def _frame_edge_masks(regions, width, height):
    """Restrict observed inner edges without creating crop-boundary edges."""
    if regions is None:
        return None
    reference_size = np.asarray(regions["image_size_px"], dtype=np.float64)
    if (reference_size.shape != (2,) or not np.isfinite(reference_size).all()
            or np.any(reference_size <= 0)):
        raise ValueError("D415 frame-edge regions need a valid image size")
    scale = np.asarray((width, height)) / reference_size
    masks = {}
    for side in ("left", "right"):
        points = np.asarray(regions[side], dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or not np.isfinite(points).all()):
            raise ValueError("D415 frame-edge region must be a finite polygon")
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.rint(points * scale).astype(np.int32)], 1)
        masks[side] = mask
    return masks


def _frame_samples(
    yellow, row_top, width, height, diagnostics=None, edge_regions=None,
):
    """Require both rack edges to follow one consistent pair of rays.

    Fixed-camera regions select the original yellow-run inner endpoints.
    An occluded edge outside its region is missing evidence, rather than a
    replacement edge on another face of the frame or on a background object.
    The original mask is never cropped, so ROI borders cannot become anchors.
    """
    edge_masks = _frame_edge_masks(edge_regions, width, height)
    samples = []
    outside_regions = []
    for y in range(max(12, int(row_top) - 80),
                   min(height - 20, int(row_top) + 150), 8):
        runs = [r for r in _runs(np.mean(yellow[y - 3:y + 4], axis=0) > .6)
                if 5 <= len(r) <= .10 * width]
        left = [r for r in runs if .06 * width < r.mean() < .40 * width]
        right = [r for r in runs if .70 * width < r.mean() < .98 * width]
        if edge_masks is not None:
            for side, candidates, endpoint in (
                ("left", left, -1), ("right", right, 0),
            ):
                outside_regions.extend(
                    {"y_px": y, "side": side, "x_px": int(run[endpoint])}
                    for run in candidates
                    if not edge_masks[side][y, run[endpoint]]
                )
            left = [r for r in left if edge_masks["left"][y, r[-1]]]
            right = [r for r in right if edge_masks["right"][y, r[0]]]
        if len(left) != 1 or len(right) != 1:
            continue
        lo, hi = float(left[0][-1]), float(right[0][0])
        pitch = (hi - lo) / 10.0
        if 18 <= pitch <= 60:
            samples.append((float(y), lo, hi))
    if diagnostics is not None:
        diagnostics["candidate_samples"] = samples
        diagnostics["residual_limit_px"] = 4.0
        if edge_regions is not None:
            diagnostics["edge_regions_px"] = edge_regions
            diagnostics["outside_region_endpoints"] = outside_regions
    if len(samples) < 5:
        return []
    points = np.asarray(samples, dtype=np.float64)
    best = None
    minimum_count = max(5, int(np.ceil(0.6 * len(samples))))
    for first, second in combinations(range(len(samples)), 2):
        span = points[second, 0] - points[first, 0]
        if span < 48.0:
            continue
        slopes = (points[second, 1:] - points[first, 1:]) / span
        predicted = points[first, 1:] + (
            points[:, 0] - points[first, 0]
        )[:, None] * slopes
        residual = np.max(np.abs(points[:, 1:] - predicted), axis=1)
        keep = residual <= 4.0
        local_support = keep & (points[:, 0] >= row_top - 18.0)
        if (
            keep.sum() < minimum_count
            or local_support.sum() < 5
            or np.ptp(points[keep, 0]) < 56.0
        ):
            continue
        score = (
            -int(local_support.sum()), -int(keep.sum()),
            float(np.median(residual[keep])),
        )
        if best is None or score < best[0]:
            best = (score, keep)
    if best is None:
        if diagnostics is not None:
            diagnostics["accepted_samples"] = []
        return []
    accepted = [sample for sample, keep in zip(samples, best[1]) if keep]
    if diagnostics is not None:
        diagnostics["accepted_samples"] = accepted
        diagnostics["rejected_samples"] = [
            sample for sample, keep in zip(samples, best[1]) if not keep
        ]
    return accepted


def _fit_tube_center_lattice(
    image, row_top, row_index, frame_samples, diagnostics=None
):
    """Infer divider rays from red tube-mouth centers and rack-frame anchors.

    A tube mouth is a cell-center observation, not a divider observation.  The
    fit therefore uses half-integer column indices and predicts the requested
    integer boundaries.  Frame intersections remain mandatory anchors, so a
    handful of false red blobs cannot move the entire rack model.
    """
    h, w = image.shape[:2]
    if len(frame_samples) < 5:
        raise RuntimeError("D415 tube lattice lacks rack-frame anchors")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] <= 15) | (hsv[..., 0] >= 165))
           & (hsv[..., 1] >= 100))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1.2, 14.0,
        param1=80, param2=22, minRadius=8, maxRadius=28,
    )
    if circles is None:
        raise RuntimeError("D415 tube lattice found no tube-mouth candidates")

    def frame_at(y):
        nearest = min(frame_samples, key=lambda sample: abs(sample[0] - y))
        return nearest[1], nearest[2]

    candidates = []
    for cx, cy, radius in np.asarray(circles[0], dtype=np.float64):
        # The destination rack occupies the lower part of this side view;
        # the red source rack behind it must not become lattice evidence.
        if not (0.0 <= cx < w and max(0.0, row_top - 18) <= cy < h - 4):
            continue
        lo, hi = frame_at(cy)
        pitch = (hi - lo) / 10.0
        if not 18 <= pitch <= 60 or not lo - pitch <= cx <= hi + pitch:
            continue
        yy, xx = np.ogrid[:h, :w]
        distance = np.hypot(xx - cx, yy - cy)
        ring = (distance >= .55 * radius) & (distance <= 1.05 * radius)
        if float(np.mean(red[ring])) < .45:
            continue
        column_half = (cx - lo) / pitch - .5
        column = int(round(column_half))
        if not 0 <= column <= 9 or abs(column_half - column) > .34:
            continue
        candidates.append((float(column) + .5, float(cy), float(cx)))
    # Collapse overlapping Hough hypotheses around one mouth.
    unique = []
    for candidate in sorted(candidates, key=lambda item: (item[1], item[2])):
        if any(abs(candidate[1] - old[1]) < 12
               and abs(candidate[2] - old[2]) < 12 for old in unique):
            continue
        unique.append(candidate)
    if len(unique) < 6 or len({item[0] for item in unique}) < 4:
        raise RuntimeError(
            "D415 tube lattice lacks distributed tube-mouth support"
        )

    # Add frame anchors at u=0 and u=10 with greater weight.  Tube centers
    # correct perspective/nonuniform pitch between the anchors.
    yc = float(np.median([item[0] for item in frame_samples]))
    observations = []
    weights = []
    for y, lo, hi in frame_samples:
        observations.extend(((0.0, y, lo), (10.0, y, hi)))
        weights.extend((3.0, 3.0))
    observations.extend(unique)
    weights.extend([1.0] * len(unique))
    obs = np.asarray(observations, dtype=np.float64)
    u, yy, xx = obs.T
    centered_y = yy - yc
    design = np.column_stack((np.ones(len(obs)), centered_y, u, u * centered_y))
    keep = np.ones(len(obs), dtype=bool)
    for _ in range(4):
        coef = np.linalg.lstsq(
            design[keep] * np.sqrt(np.asarray(weights)[keep, None]),
            xx[keep] * np.sqrt(np.asarray(weights)[keep]),
            rcond=None,
        )[0]
        residual = np.abs(design @ coef - xx)
        keep = residual <= 6.0
        if keep.sum() < 14:
            raise RuntimeError("D415 tube lattice geometric consensus is weak")
    residual = np.abs(design @ coef - xx)
    if float(np.max(residual[keep])) > 6.0:
        raise RuntimeError("D415 tube lattice residual is too high")
    selected = 9 - row_index
    lines = []
    for boundary in (selected, selected + 1):
        slope = float(coef[1] + boundary * coef[3])
        intercept = float(
            coef[0] + boundary * coef[2] - slope * yc
        )
        lines.append((slope, intercept))
    if any(abs(slope) > .4 for slope, _ in lines):
        raise RuntimeError("D415 tube lattice perspective is implausible")
    if diagnostics is not None:
        diagnostics.update(
            model="tube_center_frame_lattice",
            tube_centers=[list(item) for item in unique],
            frame_samples=[list(item) for item in frame_samples],
            inferred_indices=[selected, selected + 1],
            lines=lines,
            max_residual_px=float(np.max(residual[keep])),
        )
    return tuple(lines)


def _side_lattice_dividers(
    image, row_top, row_index, diagnostics=None,
    search_pitch_fraction=0.18, require_direct=False, frame_edge_regions=None,
    line_evidence=None, occlusion_mask=None,
):
    """Fit indexed, masked ridges anchored by both yellow frame edges.

    The frame's equal-pitch estimate only locates the search windows. A wider
    recovery window must measure both requested physical dividers directly;
    it cannot authorize a hidden-boundary extrapolation.
    """
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    contrast = gray - cv2.GaussianBlur(gray, (31, 1), 0)
    yellow = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 40)
              & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 65))
    red = (((hsv[..., 0] <= 15) | (hsv[..., 0] >= 165))
           & (hsv[..., 1] >= 80)).astype(np.uint8)
    blocked = cv2.dilate(red, np.ones((9, 9), np.uint8)) > 0
    if occlusion_mask is not None:
        if occlusion_mask.shape != (h, w):
            raise RuntimeError("D415 learned occlusion mask has invalid shape")
        blocked |= occlusion_mask > 0
    valid = (~blocked & (hsv[..., 1] < 90) & (hsv[..., 2] > 75))
    points, frames = [], []
    # The requested 0.229 m servo pose changes the wrist-camera projection
    # slightly from the old 0.214 m teaching pose.  Search a wider vertical
    # band, while still requiring both live yellow frame edges on every row.
    for sample_y, lo, hi in _frame_samples(
        yellow, row_top, w, h, edge_regions=frame_edge_regions,
    ):
        y = int(sample_y)
        pitch = (hi - lo) / 10
        local_valid = valid[y-4:y+5]
        # Require enough non-occluded pixels; capped bright ridges cannot be
        # invented from a red cap highlight or a single specular pixel.
        support = local_valid.sum(axis=0)
        profile = np.sum(np.where(local_valid, contrast[y-4:y+5], 0), axis=0)
        profile /= np.maximum(support, 1)
        frame_points = []
        for j in range(1, 10):
            expected = lo + j*pitch
            a = max(2, int(expected - search_pitch_fraction * pitch))
            b = min(w-2, int(expected + search_pitch_fraction * pitch)+1)
            peaks = [x for x in range(a,b) if support[x] >= 5
                     and profile[x] > 3 and profile[x] > profile[x-1]
                     and profile[x] >= profile[x+1]
                     and (line_evidence is None
                          or np.count_nonzero(line_evidence[y-4:y+5, x]) >= 5)]
            if not peaks:
                continue
            x = max(peaks, key=lambda k: profile[k])
            frame_points.append((float(j), float(y), float(x)))
        if len(frame_points) >= 3:
            points.extend(frame_points)
            frames.append((y, lo, hi))
    if len(points) < 24 or len(frames) < 5:
        raise RuntimeError('D415 occlusion model lacks visible frame/grid evidence')
    p = np.array(points)
    j, yy, x = p.T
    # Center y for numerical conditioning; perspective over this short span
    # is checked against independent top/bottom subsets below.
    yc = float(np.median(yy)); y = yy-yc
    A = np.column_stack((np.ones(len(p)), y, j, j*y))
    keep = np.ones(len(p), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(A[keep],x[keep],rcond=None)[0]
        keep = np.abs(A@coef-x) <= 2.5
        if keep.sum() < 24:
            raise RuntimeError('D415 occlusion model lacks geometric consensus')
    ids = np.unique(j[keep]); ys = np.unique(yy[keep])
    if len(ids) < 6 or len(ys) < 5 or np.ptp(ys) < 56:
        raise RuntimeError('D415 occlusion model has insufficient distributed support')
    selected = 9-row_index
    # The disjoint windows index each sample from BOTH live frame edges.
    # Prefer the actual target rays; a global approximation must not move a
    # visible divider to accommodate distant walls at different depths.
    lines, inferred, direct_support = [], [], []
    for k in (selected, selected+1):
        local = (j == k) & keep
        if local.sum() >= 5 and np.ptp(yy[local]) >= 40:
            slope, intercept = np.polyfit(yy[local], x[local], 1)
            residuals = np.abs(x[local] - (slope*yy[local]+intercept))
            if np.max(residuals) > 3.5:
                raise RuntimeError('D415 selected divider ray remains inconsistent')
            lines.append((float(slope),float(intercept)))
            direct_support.append({
                "index": k,
                "sample_count": int(local.sum()),
                "span_y_px": float(np.ptp(yy[local])),
                "max_residual_px": float(np.max(residuals)),
            })
        else:
            if require_direct:
                raise RuntimeError(
                    "D415 wider divider search requires both directly visible "
                    "target dividers"
                )
            if k == 0 or k == 10 or not (np.any(ids < k) and np.any(ids > k)):
                raise RuntimeError('D415 hidden boundary lacks bracketing evidence')
            # Check prediction stability with independent halves of the
            # image. Do not infer multiple hidden target boundaries.
            models = []
            for subset in (keep & (yy <= yc), keep & (yy > yc)):
                if subset.sum() < 12 or np.linalg.matrix_rank(A[subset]) < 4:
                    raise RuntimeError('D415 hidden boundary lacks independent support')
                models.append(np.linalg.lstsq(A[subset],x[subset],rcond=None)[0])
            for test_y in (row_top-65, row_top, row_top+60):
                v=np.array([1,test_y-yc,k,k*(test_y-yc)])
                if abs(v@(models[0]-models[1])) > 3.5:
                    raise RuntimeError('D415 inferred boundary uncertainty is too high')
            lines.append((float(coef[1]+k*coef[3]),
                          float(coef[0]+k*coef[2]-(coef[1]+k*coef[3])*yc)))
            inferred.append(k)
    if len(inferred) > 1 or any(abs(slope) > .4 for slope,_ in lines):
        raise RuntimeError('D415 target has insufficient direct divider evidence')
    if diagnostics is not None:
        diagnostics.update(
            model='frame_anchored_masked_lattice',
            points=p[keep].tolist(), frames=frames,
            inferred_indices=inferred, visible_indices=ids.tolist(),
            lines=lines, direct_divider_support=direct_support,
            divider_search_pitch_fraction=float(search_pitch_fraction),
            direct_search_recovery=bool(require_direct),
            max_residual_px=float(np.max(np.abs((A@coef-x)[keep]))),
        )
    return tuple(lines)


def _fit_frame_equalized_lattice(frame_samples, row_index):
    """Predict divider rays from the two live outer-frame edges."""
    if len(frame_samples) < 5:
        raise RuntimeError("D415 frame-equalized lattice lacks frame anchors")
    selected = 9 - row_index
    ys = np.asarray([sample[0] for sample in frame_samples], dtype=np.float64)
    lines = []
    for boundary in (selected, selected + 1):
        values = np.asarray([
            lo + boundary * (hi - lo) / 10.0
            for _, lo, hi in frame_samples
        ], dtype=np.float64)
        slope, intercept = np.polyfit(ys, values, 1)
        lines.append((float(slope), float(intercept)))
    return tuple(lines)


def _line_value(line, y):
    """Evaluate one image-space divider line at image row ``y``."""
    return float(line[0]) * float(y) + float(line[1])


def _line_pair_deviation(lines, reference, sample_rows):
    """Return the largest divider-pair deviation from a reference."""
    return float(max(
        abs(_line_value(current, y) - _line_value(expected, y))
        for y in sample_rows
        for current, expected in zip(lines, reference)
    ))


def _fuse_locked_line_models(
    candidates,
    reference_lines,
    row_top,
    reference_gate_px,
    spread_gate_px,
    reference_blend_alpha=0.35,
    diagnostics=None,
):
    """Fuse candidate divider models while preserving slot-line identity.

    ``side_lattice`` used to choose whichever detector happened to succeed on
    the current frame.  That is unsafe in the D415 view because a red tube or
    a partially visible rack edge can make a neighbouring model win for one
    frame.  A previously accepted divider pair is therefore the identity
    anchor.  Current models are first gated against that anchor and then
    fused at several image rows using a component-wise median.  The returned
    pair is fitted back to two rays, so it is a single stable model even when
    the direct and tube-centre detectors disagree by a few pixels.
    """
    if reference_lines is None:
        raise ValueError("locked line fusion requires a reference pair")
    reference = tuple(
        (float(line[0]), float(line[1])) for line in reference_lines
    )
    if len(reference) != 2:
        raise RuntimeError(
            "D415 locked slot-line reference must contain two lines"
        )
    sample_rows = tuple(float(value) for value in (
        float(row_top) - 60.0, float(row_top), float(row_top) + 80.0,
    ))
    accepted = []
    model_diagnostics = []
    for name, lines, evidence in candidates:
        if lines is None:
            continue
        try:
            normalized = tuple(
                (float(line[0]), float(line[1])) for line in lines
            )
            if len(normalized) != 2 or not np.isfinite(normalized).all():
                raise ValueError("non-finite divider pair")
            width = _line_value(normalized[1], float(row_top)) - _line_value(
                normalized[0], float(row_top)
            )
            if not 18.0 <= width <= 60.0:
                raise ValueError("implausible divider width")
            deviation = _line_pair_deviation(
                normalized, reference, sample_rows
            )
        except (TypeError, ValueError, RuntimeError) as error:
            model_diagnostics.append({
                "model": str(name), "accepted": False,
                "reason": str(error),
            })
            continue
        accepted_flag = deviation <= float(reference_gate_px)
        model_diagnostics.append({
            "model": str(name), "accepted": bool(accepted_flag),
            "deviation_max_px": float(deviation),
            "evidence": evidence,
        })
        if accepted_flag:
            accepted.append((str(name), normalized, evidence))

    if not accepted:
        if diagnostics is not None:
            diagnostics.update({
                "locked_reference_lines": [list(line) for line in reference],
                "locked_reference_gate_px": float(reference_gate_px),
                "locked_model_candidates": model_diagnostics,
            })
        raise RuntimeError(
            "D415 current divider models disagree with the locked slot-line "
            "reference"
        )

    fused_values = []
    for line_index in range(2):
        values_by_row = []
        for y in sample_rows:
            values = [
                _line_value(lines[line_index], y)
                for _, lines, _ in accepted
            ]
            values_by_row.append(float(np.median(np.asarray(values))))
        fused_values.append(values_by_row)
    raw_coefficients = []
    for values in fused_values:
        slope, intercept = np.polyfit(
            np.asarray(sample_rows, dtype=np.float64),
            np.asarray(values, dtype=np.float64),
            1,
        )
        raw_coefficients.append((float(slope), float(intercept)))

    fused_spread = 0.0
    for line_index in range(2):
        for y in sample_rows:
            values = np.asarray([
                _line_value(lines[line_index], y)
                for _, lines, _ in accepted
            ], dtype=np.float64)
            fused_spread = max(
                fused_spread,
                float(np.max(np.abs(values - np.median(values)))),
            )
    if fused_spread > float(spread_gate_px):
        raise RuntimeError(
            "D415 divider model fusion remains ambiguous: "
            f"spread={fused_spread:.2f}px > {float(spread_gate_px):.2f}px"
        )
    if not 0.0 <= float(reference_blend_alpha) <= 1.0:
        raise RuntimeError("D415 locked slot-line blend alpha must be 0..1")
    update_alpha = 1.0
    if fused_spread > 0.5 * float(spread_gate_px):
        # When candidate models disagree, move the reference conservatively.
        # A consistent physical rack translation has low model spread and is
        # still followed at full rate; only uncertain frames are damped.
        update_alpha = float(reference_blend_alpha)
    coefficients = tuple(
        (
            update_alpha * current[0] + (1.0 - update_alpha) * expected[0],
            update_alpha * current[1] + (1.0 - update_alpha) * expected[1],
        )
        for current, expected in zip(raw_coefficients, reference)
    )
    fused_deviation = _line_pair_deviation(
        coefficients, reference, sample_rows
    )
    if fused_deviation > float(reference_gate_px):
        raise RuntimeError(
            "D415 fused divider update exceeded the locked slot-line gate: "
            f"{fused_deviation:.2f}px > {float(reference_gate_px):.2f}px"
        )
    if diagnostics is not None:
        diagnostics.update({
            "model": "locked_fused_lattice",
            "locked_reference_lines": [list(line) for line in reference],
            "locked_reference_gate_px": float(reference_gate_px),
            "locked_model_candidates": model_diagnostics,
            "locked_accepted_models": [name for name, _, _ in accepted],
            "locked_raw_fused_lines": [list(line) for line in raw_coefficients],
            "locked_fused_lines": [list(line) for line in coefficients],
            "locked_fused_deviation_max_px": float(fused_deviation),
            "locked_model_spread_max_px": float(fused_spread),
            "locked_reference_blend_alpha": float(update_alpha),
        })
    return coefficients


def side_lattice(
    image,
    row_top,
    row_index,
    diagnostics=None,
    reference_lines=None,
    reference_gate_px=12.0,
    model_spread_gate_px=8.0,
    reference_blend_alpha=0.35,
    frame_edge_regions=None,
):
    """Detect D415 slot dividers and optionally track a locked pair.

    When ``reference_lines`` is supplied, it is the semantic identity anchor
    for this slot.  Detectors may refine the pair, but they may not switch to
    a different boundary index merely because that edge is stronger in one
    frame.  Accepted models are fused before returning one pair to the servo.
    """
    primary = None
    primary_error = None
    direct_recovery_error = None
    primary_diagnostics = {}
    tube_diagnostics = {}
    try:
        primary = _side_lattice_dividers(
            image, row_top, row_index, primary_diagnostics,
            frame_edge_regions=frame_edge_regions,
        )
    except RuntimeError as error:
        primary_error = str(error)
        # Actual white walls can differ from the outer-frame equal-pitch
        # estimate by more than 0.18 pitch. Search a still-disjoint 0.28-pitch
        # window, retaining every consensus/residual gate and requiring two
        # directly measured target rays. Frame-only guesses cannot pass.
        primary_diagnostics = {}
        try:
            primary = _side_lattice_dividers(
                image, row_top, row_index, primary_diagnostics,
                search_pitch_fraction=0.28, require_direct=True,
                frame_edge_regions=frame_edge_regions,
            )
        except RuntimeError as recovery_error:
            direct_recovery_error = str(recovery_error)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 40)
              & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 65))
    frame_diagnostics = {}
    frame_samples = _frame_samples(
        yellow, row_top, image.shape[1], image.shape[0], frame_diagnostics,
        edge_regions=frame_edge_regions,
    )
    comparison = {
        "direct_model_error": primary_error,
        "direct_model_lines": primary,
        "direct_search_recovery_error": direct_recovery_error,
        "frame_anchor_consensus": frame_diagnostics,
    }

    def selected(lines, evidence):
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(evidence)
            diagnostics.update(comparison)
            diagnostics["selected_lines"] = lines
        return lines

    if (primary is not None
            and primary_diagnostics.get("direct_search_recovery")):
        # Both walls were observed in this frame. An equalized outer-frame or
        # tube-center prior must not pull them back toward the positions that
        # caused the narrow search to miss these walls in the first place.
        if reference_lines is not None:
            deviation = _line_pair_deviation(
                primary, reference_lines, (row_top-60, row_top, row_top+80)
            )
            comparison.update(
                locked_reference_lines=reference_lines,
                locked_reference_gate_px=float(reference_gate_px),
                locked_direct_deviation_max_px=deviation,
            )
            if deviation > float(reference_gate_px):
                if diagnostics is not None:
                    diagnostics.update(primary_diagnostics)
                    diagnostics.update(comparison)
                raise RuntimeError(
                    "D415 directly visible dividers disagree with the locked "
                    "slot-line reference"
                )
            comparison.update(
                model="locked_direct_dividers",
                locked_accepted_models=["frame_anchored_masked_lattice"],
                locked_model_spread_max_px=max(
                    item["max_residual_px"]
                    for item in primary_diagnostics["direct_divider_support"]
                ),
            )
        return selected(primary, primary_diagnostics)

    try:
        tube_result = _fit_tube_center_lattice(
            image, row_top, row_index, frame_samples, tube_diagnostics
        )
    except RuntimeError as error:
        comparison["tube_model_error"] = str(error)
        tube_result = None
        if reference_lines is not None and primary is None:
            # Keep trying the frame-only candidate below.  The locked
            # reference is the identity gate; a single detector failure must
            # not discard an otherwise usable frame model.
            pass
        elif reference_lines is None and primary is not None:
            return selected(primary, primary_diagnostics)
        elif reference_lines is None:
            if diagnostics is not None:
                diagnostics.update(comparison, model="unavailable")
            raise RuntimeError(
                f"{primary_error}; tube-center lattice fallback failed: {error}"
            ) from error

    comparison["tube_model_lines"] = tube_result
    try:
        frame_result = _fit_frame_equalized_lattice(frame_samples, row_index)
    except RuntimeError:
        frame_result = None

    if reference_lines is not None:
        candidates = [
            ("frame_anchored_masked_lattice", primary,
             primary_diagnostics.get("max_residual_px")),
            ("tube_center_frame_lattice", tube_result,
             tube_diagnostics.get("max_residual_px")),
            ("frame_equalized_lattice", frame_result, None),
        ]
        comparison["frame_prior_lines"] = frame_result
        # A directly visible pair of physical divider ridges is authoritative.
        # Correlated frame/tube-center guesses must not outvote real walls.
        # Keep their disagreement in diagnostics/uncertainty, never erase it.
        if (primary is not None and not primary_diagnostics.get("inferred_indices")
                and float(primary_diagnostics.get("max_residual_px", 99)) <= 1.5
                and _line_pair_deviation(primary, reference_lines,
                                         (row_top-60, row_top, row_top+80)) <= reference_gate_px):
            comparison.update(model="locked_direct_dividers", locked_accepted_models=[
                "frame_anchored_masked_lattice"], locked_model_spread_max_px=float(
                    primary_diagnostics["max_residual_px"]))
            return selected(primary, primary_diagnostics)
        locked = _fuse_locked_line_models(
            candidates,
            reference_lines,
            row_top,
            float(reference_gate_px),
            float(model_spread_gate_px),
            float(reference_blend_alpha),
            comparison,
        )
        comparison["model"] = "locked_fused_lattice"
        locked_evidence = {}
        locked_evidence.update(primary_diagnostics)
        locked_evidence.update(tube_diagnostics)
        locked_evidence.update(comparison)
        return selected(locked, locked_evidence)

    if frame_result is not None:
        differences = []
        for y in (float(row_top - 50), float(row_top), float(row_top + 80)):
            for tube, frame in zip(tube_result, frame_result):
                differences.append(abs(
                    (tube[0] * y + tube[1])
                    - (frame[0] * y + frame[1])
                ))
        comparison["tube_frame_difference_max_px"] = float(max(differences))
        comparison["tube_frame_difference_gate_px"] = 8.0
        if max(differences) <= 8.0:
            fused = tuple(
                (
                    0.35 * tube[0] + 0.65 * frame[0],
                    0.35 * tube[1] + 0.65 * frame[1],
                )
                for tube, frame in zip(tube_result, frame_result)
            )
            comparison["frame_prior_lines"] = frame_result
            comparison["model"] = "frame_tube_fused_lattice"
            return selected(fused, tube_diagnostics)
    if primary is not None:
        comparison["model"] = "frame_anchored_masked_lattice"
        return selected(primary, primary_diagnostics)
    return selected(tube_result, tube_diagnostics)
