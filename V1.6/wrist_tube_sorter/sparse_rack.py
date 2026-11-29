"""Current yellow aperture, divider evidence and independent tube instances."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _ordered_quad(points):
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    result = points[np.argsort(angles)]
    result = np.roll(result, -np.argmin(result.sum(axis=1)), axis=0)
    if result[1, 0] < result[-1, 0]:
        result = result[[0, 3, 2, 1]]
    return result


def fit_contour_sides(contour, seed):
    """Fit four robust lines to real contour points, then intersect them.

    The polygon only partitions sides. Interior portions exclude corners and
    local protrusions; measured lines, not simplified vertices, fix geometry.
    """
    points = np.asarray(contour, np.float32).reshape(-1, 2)
    seed = _ordered_quad(seed)
    pitch = np.median(np.linalg.norm(np.roll(seed, -1, axis=0) - seed,
                                   axis=1)) / 10
    lines = []
    for first, second in zip(seed, np.roll(seed, -1, axis=0)):
        vector = second - first
        length = np.linalg.norm(vector)
        unit = vector / length
        relative = points - first
        along = relative @ unit / length
        normal = np.abs(relative[:, 0] * unit[1] - relative[:, 1] * unit[0])
        selection = ((along > .12) & (along < .88)
                     & (normal < .40 * pitch))
        selected = points[selection]
        # A gripper, tube rims, or glare can split one physical rim into
        # several contour runs.  Measure coverage along the predicted side
        # instead of requiring one continuous contour run.  All sufficiently
        # long runs are merged for the robust line fit.
        if len(selected):
            selected_along = along[selection]
            order = np.argsort(selected_along)
            selected_along = selected_along[order]
            selected = selected[order]
        else:
            selected_along = np.empty(0, dtype=np.float32)
        if len(selected_along):
            gap_limit = max(3.0 / max(length, 1.0), .018)
            breaks = np.flatnonzero(np.diff(selected_along) > gap_limit) + 1
            segments = np.split(np.arange(len(selected)), breaks)
            valid_segments = [segment for segment in segments
                              if len(segment) >= max(5, int(.025 * length))]
        else:
            valid_segments = []
        coverage = 0.0
        for segment in valid_segments:
            values = selected_along[segment]
            coverage += max(0.0, float(values[-1] - values[0]))
        # Include gaps only once; this is the union of measured spans.
        if valid_segments:
            coverage = float(max(
                values[-1] for values in
                [selected_along[segment] for segment in valid_segments]
            ) - min(
                values[0] for values in
                [selected_along[segment] for segment in valid_segments]
            ))
        if (len(valid_segments) == 0 or coverage < .30
                or len(selected) < max(12, int(.18 * length))):
            raise RuntimeError("rack contour lacks measured side coverage")
        selected = np.concatenate([selected[segment] for segment in valid_segments])
        vx, vy, x, y = cv2.fitLine(
            selected, cv2.DIST_HUBER, 0, .01, .01,
        ).ravel()
        line = np.array([-vy, vx, vy * x - vx * y], float)
        residual = np.abs(selected @ line[:2] + line[2])
        if np.quantile(residual, .90) > .18 * pitch:
            raise RuntimeError("rack contour side is not a straight boundary")
        lines.append(line)
    corners = []
    for index in range(4):
        first, second = lines[index - 1], lines[index]
        intersection = np.cross(first, second)
        if abs(intersection[2]) < .5:
            raise RuntimeError("rack contour sides do not form four corners")
        corners.append(intersection[:2] / intersection[2])
    result = _ordered_quad(corners)
    if np.max(np.linalg.norm(result - seed, axis=1)) > .50 * pitch:
        raise RuntimeError("rack contour fit changed boundary identity")
    # Explicitly retain the geometric checks that make a four-side fit safe:
    # non-zero closed area and consistent winding of all four edges.
    edge_cross = np.cross(
        result - np.roll(result, 1, axis=0),
        np.roll(result, -1, axis=0) - result,
    )
    if abs(cv2.contourArea(result.reshape(-1, 1, 2))) < 4.0 * pitch * pitch:
        raise RuntimeError("rack contour sides do not enclose a tray")
    if np.any(edge_cross * np.median(edge_cross) <= 0):
        raise RuntimeError("rack contour sides have inconsistent winding")
    return result


def _yellow_frame_mask(image, config):
    """Keep the existing colour thresholds and small-gap closing operation."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = np.zeros(image.shape[:2], np.uint8)
    for lower, upper in config.get("rack_frame_hue_ranges", ((15, 45),)):
        yellow[(hsv[..., 0] >= lower) & (hsv[..., 0] <= upper)
               & (hsv[..., 1] >= config.get("rack_frame_min_saturation", 80))
               & (hsv[..., 2] >= config.get("rack_frame_min_value", 70))] = 255
    # Close tiny breaks without moving the aperture by a thick-wall width.
    yellow = cv2.morphologyEx(
        yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
    )
    return yellow


def _yellow_boundary_support(yellow, quad):
    """Measure real colour support for every side of a proposed aperture."""
    nearby = cv2.dilate(yellow, np.ones((7, 7), np.uint8))
    support = []
    for first, second in zip(quad, np.roll(quad, -1, axis=0)):
        points = np.rint(np.linspace(first, second, 81)).astype(int)
        if (np.any(points < 0) or np.any(points[:, 0] >= yellow.shape[1])
                or np.any(points[:, 1] >= yellow.shape[0])):
            raise RuntimeError("yellow rack inner boundary is outside the image")
        support.append(float(np.mean(nearby[points[:, 1], points[:, 0]] > 0)))
    if min(support) < .70:
        raise RuntimeError("yellow rack inner boundary lacks four-side support")
    return support


def detect_yellow_inner_boundary(image, config):
    """Find a closed aperture inside the current right-hand yellow frame."""
    yellow = _yellow_frame_mask(image, config)
    contours, hierarchy = cv2.findContours(
        yellow, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE,
    )
    candidates = []
    if hierarchy is not None:
        for index, contour in enumerate(contours):
            if hierarchy[0, index, 3] < 0:
                continue
            area = abs(cv2.contourArea(contour))
            if not .025 <= area / np.prod(image.shape[:2]) <= .40:
                continue
            polygon = cv2.approxPolyDP(
                contour, .025 * cv2.arcLength(contour, True), True,
            )
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            quad = _ordered_quad(polygon[:, 0])
            if quad.mean(axis=0)[0] <= .5 * image.shape[1]:
                continue
            candidates.append((area, quad, contour))
    if not candidates:
        raise RuntimeError("yellow rack has no closed current inner boundary")
    _, seed, contour = max(candidates, key=lambda item: item[0])
    quad = fit_contour_sides(contour, seed)
    # Require yellow support around every side, not just a plausible rectangle.
    support = _yellow_boundary_support(yellow, quad)
    return quad, support


def _fuse_yellow_boundary(image, config):
    """Fuse at least five independently validated, stationary boundaries.

    A failed single-frame contour fit does not invalidate the other frames.
    Successfully measured boundaries must still agree within the original
    0.15-pitch motion gate; actual movement is not discarded as a bad frame.
    """
    batch = config.get("_yellow_grid_frames", ())
    if not batch:
        quad, support = detect_yellow_inner_boundary(image, config)
        return quad, support, [], {}
    if not 5 <= len(batch) <= 7:
        raise RuntimeError("yellow grid requires 5..7 fresh frames")
    accepted = []
    rejected = []
    supports = []
    for index, sample in enumerate(batch):
        if sample.shape != image.shape:
            raise RuntimeError("yellow boundary fusion frame dimensions changed")
        try:
            quad, support = detect_yellow_inner_boundary(sample, config)
        except RuntimeError as error:
            rejected.append({"frame": index + 1, "reason": str(error)})
            continue
        accepted.append((index + 1, sample, quad))
        supports.append(support)
    if len(accepted) < 5:
        raise RuntimeError(
            f"yellow boundary fusion obtained {len(accepted)}/{len(batch)} "
            f"valid frames; required at least 5; rejected={rejected}"
        )
    quads = np.asarray([sample[2] for sample in accepted], dtype=np.float32)
    fused = _ordered_quad(np.median(quads, axis=0))
    pitch = float(np.median(np.linalg.norm(
        np.roll(fused, -1, axis=0) - fused, axis=1,
    )) / 10)
    spread = float(np.max(np.linalg.norm(quads - fused, axis=2)))
    if spread > .15 * pitch:
        raise RuntimeError(
            "yellow rack moved during grid fusion: "
            f"boundary_spread={spread:.3f}px limit={.15 * pitch:.3f}px"
        )
    # Every contributing frame already passed the unchanged line, closed
    # aperture and four-side colour checks. Keep the weakest measured support
    # for each fused side instead of inflating it by averaging good frames.
    fused_supports = [
        _yellow_boundary_support(_yellow_frame_mask(sample, config), fused)
        for _, sample, _ in accepted
    ]
    support = np.min(np.asarray(supports + fused_supports), axis=0).tolist()
    evidence = {
        "temporal_boundary_input_count": len(batch),
        "temporal_boundary_valid_count": len(accepted),
        "temporal_boundary_accepted_frames": [sample[0] for sample in accepted],
        "temporal_boundary_rejected_frames": rejected,
        "temporal_boundary_spread_px": spread,
        "temporal_boundary_limit_px": .15 * pitch,
        "boundary_method": "current_yellow_contour_segment_fusion",
    }
    return fused, support, accepted, evidence


def validate_yellow_grid(image, quad, config):
    """Check supplied grid geometry against freshly measured boundaries."""
    return _validate_yellow_grid(
        image, quad, config, _fuse_yellow_boundary(image, config),
    )


def _validate_yellow_grid(image, quad, config, boundary):
    """Verify eleven distinct dividers per axis against a current aperture.

    The aperture fixes the outer indices 0 and 10. Interior walls may have
    two illuminated edges, so search within less than half a cell without
    changing the whole-row/column phase or replacing the current boundary.
    """
    current_quad, boundary_support, accepted_frames, boundary_evidence = boundary
    image_pitch = float(np.median(np.linalg.norm(
        np.roll(current_quad, -1, axis=0) - current_quad, axis=1,
    )) / 10)
    boundary_error = (
        np.linalg.norm(np.asarray(quad) - current_quad, axis=1) / image_pitch
    )
    if np.max(boundary_error) > .40:
        raise RuntimeError(
            "yellow grid phase disagrees with current inner boundary"
        )
    pitch = 24.
    padding = 20
    destination = np.float32([[20, 20], [260, 20], [260, 260], [20, 260]])
    transform = cv2.getPerspectiveTransform(np.float32(quad), destination)
    warped = cv2.warpPerspective(image, transform, (281, 281))
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    achromatic = hsv[..., 1] < 90
    temporal_warps = []
    for _, sample, sample_quad in accepted_frames:
        # Only independently accepted frames supply divider votes. Each
        # frame is rectified by its own measured aperture, never a saved quad.
        matrix = cv2.getPerspectiveTransform(np.float32(sample_quad), destination)
        temporal_warps.append(cv2.warpPerspective(sample, matrix, (281, 281)))
    diagnostics = dict(boundary_evidence, temporal_frame_count=len(temporal_warps))
    all_support = []
    for axis, name in enumerate(("vertical", "horizontal")):
        raw_gradient = np.abs(
            cv2.Sobel(gray, cv2.CV_32F, 1 - axis, axis, ksize=3)
        )
        gradient = raw_gradient.copy()
        gradient[~achromatic] = 0
        values = gradient[27:254, :] if axis == 0 else gradient[:, 27:254].T
        visible = (
            achromatic[27:254, :] if axis == 0 else achromatic[:, 27:254].T
        )
        profile = (
            np.sum(values, axis=0) / np.maximum(np.sum(visible, axis=0), 1)
        )
        positions, supports = [], []
        radius_fraction = float(config.get("yellow_grid_search_radius_pitch", .45))
        if not .30 <= radius_fraction < .50:
            raise ValueError("yellow grid search radius must remain below half a cell")
        radius = min(11, int(round(radius_fraction * pitch)))
        temporal_profiles = []
        for sample in temporal_warps:
            sample_hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
            sample_gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY).astype(np.float32)
            sample_gradient = np.abs(cv2.Sobel(sample_gray, cv2.CV_32F, 1-axis, axis, ksize=3))
            sample_visible = sample_hsv[..., 1] < 90
            sample_gradient[~sample_visible] = 0
            vv = sample_gradient[27:254, :] if axis == 0 else sample_gradient[:, 27:254].T
            vis = sample_visible[27:254, :] if axis == 0 else sample_visible[:, 27:254].T
            temporal_profiles.append((vv, vis))
        votes_per_line = []
        for index in range(11):
            expected = padding + int(index * pitch)
            if index in (0, 10):
                # Outer indices come from four measured coloured sides.
                # Pale internal-wall gradients are a separate evidence type.
                side = ((3, 1) if axis == 0 else (0, 2))[index == 10]
                positions.append(float(expected))
                supports.append(boundary_support[side])
                continue
            lo, hi = expected - radius, expected + radius + 1
            line_values, line_visible, line_profile = values, visible, profile
            measured = lo + int(np.argmax(line_profile[lo:hi]))
            visible_count = np.count_nonzero(line_visible[:, measured])
            support = float(
                np.count_nonzero(line_values[:, measured] >= 35)
                / max(visible_count, 1)
            )
            if temporal_profiles:
                candidates = []
                for vv, vis in temporal_profiles:
                    # Measure a three-pixel strip to tolerate the slanted/two-sided
                    # plastic edge; perpendicular crossings still lack row support.
                    strength = np.max(np.stack([vv[:, lo-1:hi-1], vv[:, lo:hi], vv[:, lo+1:hi+1]]), axis=0)
                    visibility = vis[:, lo:hi]
                    counts = visibility.sum(axis=0)
                    scores = strength.sum(axis=0) / np.maximum(counts, 1)
                    strip_supports = (strength >= 35).sum(axis=0) / np.maximum(counts, 1)
                    valid = (scores >= 20) & (strip_supports >= .15) & (counts >= 60)
                    valid &= ~((strip_supports < .25) & (scores >= 45))
                    if np.any(valid):
                        choice = int(np.argmax(np.where(valid, scores * strip_supports, -1)))
                        candidates.append((lo + choice, scores[choice], strip_supports[choice], counts[choice]))
                required = len(temporal_profiles) // 2 + 1
                if len(candidates) >= required:
                    candidates = np.asarray(candidates)
                    # Find the strongest consistent position cluster, not a
                    # median between two competing physical edges.
                    clusters = [candidates[np.abs(candidates[:, 0] - c[0]) <= 2]
                                for c in candidates]
                    cluster = max(clusters, key=lambda c: (len(c), np.sum(c[:, 1]*c[:, 2])))
                    if len(cluster) >= required:
                        order = np.argsort(cluster[:, 0]); weights = cluster[order, 1]*cluster[order, 2]
                        measured = int(cluster[order[np.searchsorted(np.cumsum(weights), weights.sum()/2)], 0])
                        support = float(np.median(cluster[:, 2]))
                        visible_count = int(np.min(cluster[:, 3]))
                        line_profile = profile.copy()
                        line_profile[measured] = float(np.median(cluster[:, 1]))
                        votes_per_line.append(int(len(cluster)))
                    else:
                        raise RuntimeError(f"yellow {name} divider {index} has inconsistent frame positions")
                else:
                    raise RuntimeError(f"yellow {name} divider {index} lacks temporal evidence: {len(candidates)}/{required}")
            # Reject fragments produced only by perpendicular crossings.
            # A held tube and specular white divider glare can hide a local
            # section of one wall.  Keep the independent gradient and visible
            # row-count gates, but accept a divider when at least 15% of its
            # visible rows still carry a strong edge.  A fully missing wall
            # remains rejected by the profile and row-count checks below.
            minimum_support = .15
            weak_support_false_edge = support < .25 and line_profile[measured] >= 45
            if (line_profile[measured] < 20 or support < minimum_support
                    or visible_count < 60 or weak_support_false_edge):
                raise RuntimeError(
                    f"yellow rack 11x11 grid lacks {name} divider {index} "
                    f"(profile={line_profile[measured]:.2f}, "
                    f"support={support:.3f}, visible={visible_count})"
                )
            # Outer wall indices stay tied to the measured yellow aperture.
            positions.append(float(expected if index in (0, 10) else measured))
            supports.append(support)
        gaps = np.diff(positions) / pitch
        if np.any(gaps < .55) or np.any(gaps > 1.45):
            raise RuntimeError(
                f"yellow rack {name} divider pitch is inconsistent"
            )
        diagnostics[name] = {
            "temporal_votes": votes_per_line,
            "positions_cells": [
                (value - padding) / pitch for value in positions
            ],
            "support": supports,
            "pitch_ratios": gaps.tolist(),
        }
        all_support.extend(supports)
    diagnostics["inner_quad"] = np.asarray(quad).tolist()
    diagnostics["boundary_error_cells"] = boundary_error.tolist()
    diagnostics["phase_source"] = "current_yellow_inner_boundary"
    diagnostics["divider_count"] = [11, 11]
    diagnostics["outer_boundary_evidence"] = "yellow_contour_fitted_sides"
    diagnostics["internal_divider_count"] = [9, 9]
    diagnostics["confidence"] = float(.75 + .20 * np.mean(all_support))
    corner_mask = np.zeros(gray.shape, np.uint8)
    corner_mask[20:261, 20:261] = np.uint8(achromatic[20:261, 20:261])*255
    corners = cv2.goodFeaturesToTrack(
        np.uint8(gray), 400, .03, 5, mask=corner_mask, blockSize=5,
    )
    points = np.empty((0, 2)) if corners is None else corners.reshape(-1, 2)
    vertical = (
        np.asarray(diagnostics["vertical"]["positions_cells"])
        * pitch + padding
    )
    horizontal = (
        np.asarray(diagnostics["horizontal"]["positions_cells"])
        * pitch + padding
    )
    nodes = np.asarray([(x, y) for y in horizontal for x in vertical])
    support_count = (0 if not len(points) else int(np.count_nonzero(
        np.min(
            np.linalg.norm(nodes[:, None] - points[None, :], axis=2), axis=1,
        ) < .35 * pitch
    )))
    diagnostics["corner_count"] = len(points)
    diagnostics["junction_support_count"] = support_count
    return diagnostics


def fit_yellow_grid(image, config):
    """Return a current inner boundary only after all grid checks succeed."""
    boundary = _fuse_yellow_boundary(image, config)
    quad, sides = boundary[:2]
    evidence = _validate_yellow_grid(image, quad, config, boundary)
    evidence["boundary_support"] = sides
    return quad, evidence


def extract_sparse_mouths(image, quad, spacing, config):
    """Extract independent cap/mouth proposals before looking at slot names.

    Filling red annulus holes retains the outer tube silhouette. Distance
    maxima separate touching mouths while rejecting narrow stems. Elongated
    peak plateaus cannot be accepted as a circular tube mouth.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = np.zeros(image.shape[:2], np.uint8)
    for lower, upper in config["tube_hue_ranges"]:
        red[(hsv[..., 0] >= lower) & (hsv[..., 0] <= upper)
            & (hsv[..., 1] >= int(config["tube_min_saturation"]))] = 255
    region = np.zeros_like(red)
    cv2.fillConvexPoly(region, np.rint(quad).astype(int), 255)
    # Oblique edge mouths can project over the coloured rim. Preserve their
    # complete silhouette while the subsequent slot gate bounds their identity.
    margin = max(1, int(round(.30 * spacing)))
    region = cv2.dilate(
        region, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8),
    )
    red[region == 0] = 0
    contours, _ = cv2.findContours(
        red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    filled = np.zeros_like(red)
    contours = [item for item in contours if cv2.contourArea(item) >= 20]
    cv2.drawContours(filled, contours, -1, 255, -1)
    distance = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    window = max(3, int(round(.45 * spacing)) | 1)
    local_maximum = cv2.dilate(
        distance, np.ones((window, window), np.uint8),
    )
    peaks = ((distance >= local_maximum - .01)
             & (distance >= max(3., .25 * spacing)))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        np.uint8(peaks)
    )
    proposals = []
    for index in range(1, count):
        x, y, width, height, _ = stats[index]
        if max(width, height) > .60 * spacing:
            continue
        cx, cy = centers[index]
        radius = float(np.max(distance[labels == index]))
        if radius > .70 * spacing:
            continue
        half = int(np.ceil(radius))
        x0, x1 = max(0, int(cx)-half), min(image.shape[1], int(cx)+half+2)
        y0, y1 = max(0, int(cy)-half), min(image.shape[0], int(cy)+half+2)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        radii = np.hypot(xx - cx, yy - cy)
        annulus = (radii >= .55 * radius) & (radii <= radius)
        fraction = float(np.mean(red[y0:y1, x0:x1][annulus] > 0))
        if fraction < .55:
            continue
        proposals.append({
            "center": (float(cx), float(cy)),
            "radius_px": radius, "red_support": fraction,
        })
    selected = []
    for item in sorted(
        proposals, key=lambda value: value["radius_px"], reverse=True,
    ):
        if any(np.linalg.norm(np.subtract(item["center"], other["center"]))
               < .60 * spacing for other in selected):
            continue
        selected.append(item)
    count, component_labels, component_stats, _ = (
        cv2.connectedComponentsWithStats(filled)
    )
    represented = {
        int(component_labels[int(round(item["center"][1])),
                             int(round(item["center"][0]))])
        for item in selected
    }
    if any(component_stats[index, cv2.CC_STAT_AREA] >= .20 * spacing**2
           and index not in represented for index in range(1, count)):
        raise RuntimeError(
            "red tube region has no independently verified mouth"
        )
    return selected


def assign_sparse_mouths(projected, mouths, spacing, config):
    """Find a global one-to-one assignment; reject unmatched or tied mouths."""
    if not mouths:
        return {}, {
            "mouth_count": 0, "assignments": [], "method": "global_one_to_one",
        }
    names = list(projected)
    expected = np.asarray([projected[name] for name in names], float)
    measured = np.asarray([mouth["center"] for mouth in mouths], float)
    distances = np.linalg.norm(measured[:, None] - expected[None, :], axis=2)
    gate = .65 * spacing
    margin = .10 * spacing
    ordered = np.sort(distances, axis=1)
    if (distances.shape[1] > 1
            and np.any(ordered[:, 1] - ordered[:, 0] < margin)):
        raise RuntimeError("sparse tube mouth has ambiguous slot identity")
    cost = np.where(distances <= gate, distances, 1e6)
    cost = np.column_stack((
        cost, np.full((len(mouths), len(mouths)), gate + 1),
    ))
    rows, columns = linear_sum_assignment(cost)
    centers, assignments = {}, []
    for row, column in zip(rows, columns):
        if column >= len(names) or distances[row, column] > gate:
            raise RuntimeError(
                "independent tube mouth cannot match a unique rack slot"
            )
        # A collision must not force a mouth into a different nearest cell.
        if column != int(np.argmin(distances[row])):
            raise RuntimeError(
                "multiple tube mouths compete for the same rack slot"
            )
        centers[names[column]] = tuple(measured[row])
        assignments.append({
            "slot": names[column], "center": measured[row].tolist(),
            "distance_px": float(distances[row, column]),
            "radius_px": mouths[row]["radius_px"],
        })
    return centers, {
        "mouth_count": len(mouths), "assignments": assignments,
        "method": "global_one_to_one",
    }
