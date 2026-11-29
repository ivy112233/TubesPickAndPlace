"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

import cv2

import numpy as np

from .sparse_rack import fit_contour_sides

UNIT_QUAD = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def _detect_source_boundary_single(image, config, image_side):
    """Measure the four red tray sides without a saved coordinate anchor."""
    from .perception import _current_red_rack_roi

    roi = _current_red_rack_roi(
        image, config, image_side, min(image.shape[:2]) / 30.,
    )
    if roi is None:
        raise RuntimeError("source frame has no current red tray region")
    x0, y0, x1, y1, red = roi
    pitch = np.median([x1 - x0, y1 - y0]) / 10
    # Crop only to initialize a four-side partition, excluding the upright
    # lid. Actual fitted points below come from the uncut contour.
    side_mask = red.copy()
    if image_side == "left":
        side_mask[:, image.shape[1] // 2:] = 0
    else:
        side_mask[:, :image.shape[1] // 2] = 0
    contours, _ = cv2.findContours(
        side_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        raise RuntimeError("source frame has no measured red contour")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < .02 * np.prod(image.shape[:2]):
        raise RuntimeError("source red contour is too small for a full tray")
    crop = side_mask.copy()
    crop[:max(0, y0 - 3)] = 0
    crop[min(image.shape[0], y1 + int(round(pitch))):] = 0
    crop[:, :max(0, x0 - int(round(.4 * pitch)))] = 0
    crop[:, min(image.shape[1], x1 + int(round(.4 * pitch))):] = 0
    cropped, _ = cv2.findContours(
        crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
    )
    hull = cv2.convexHull(max(cropped, key=cv2.contourArea))
    polygon = cv2.approxPolyDP(hull, .025*cv2.arcLength(hull, True), True)
    if len(polygon) != 4:
        raise RuntimeError("source current contour has no four-side tray")
    outer = fit_contour_sides(contour, polygon[:, 0])
    nearby = cv2.dilate(side_mask, np.ones((5, 5), np.uint8))
    support = []
    for first, second in zip(outer, np.roll(outer, -1, axis=0)):
        points = np.rint(np.linspace(first, second, 101)).astype(int)
        if (np.any(points < 0) or np.any(points[:, 0] >= image.shape[1])
                or np.any(points[:, 1] >= image.shape[0])):
            raise RuntimeError(
                "source measured frame extends outside the image"
            )
        support.append(float(np.mean(nearby[points[:, 1], points[:, 0]] > 0)))
    if min(support) < .80:
        raise RuntimeError("source measured frame lacks four-side red support")
    transform = cv2.getPerspectiveTransform(UNIT_QUAD, outer)
    # A small rim inset supplies initial scale/phase, then measured mouths
    # refine it with a tightly bounded homography. It cannot move a full cell.
    inset = np.float32([[.02, .02], [.98, .02], [.98, .98], [.02, .98]])
    inner = cv2.perspectiveTransform(inset[None], transform)[0]
    return inner, {
        "outer_quad": outer.tolist(), "boundary_support": support,
        "boundary_method": "current_red_contour_fitted_sides",
        "current_rack_roi": [x0, y0, x1, y1],
    }


def detect_source_boundary(image, config, image_side):
    """Fit the current red tray from a fresh frame batch when available.

    Each frame gets an independent four-side fit first.  The returned inner
    quad is the component-wise median of the accepted fits, so a partial rim
    or transient highlight cannot move one side by itself.  The caller still
    performs mouth and slot assignment against this current fused geometry.
    """
    frames = config.get("_source_boundary_frames", ())
    if not frames:
        return _detect_source_boundary_single(image, config, image_side)
    if not 5 <= len(frames) <= 7:
        raise RuntimeError("source boundary fusion requires 5..7 fresh frames")
    fits = []
    errors = []
    for sample in frames:
        try:
            fits.append(_detect_source_boundary_single(sample, config, image_side))
        except RuntimeError as error:
            errors.append(str(error))
    minimum = int(config.get("source_boundary_min_success", 5))
    if len(fits) < minimum:
        detail = errors[-1] if errors else "no valid frame fit"
        raise RuntimeError(
            f"source boundary fusion obtained {len(fits)}/{len(frames)} "
            f"valid frames; last_error={detail}"
        )
    quads = np.float32([item[0] for item in fits])
    pitch = np.median(np.linalg.norm(
        np.roll(quads[0], -1, axis=0) - quads[0], axis=1,
    )) / 10.0
    spread = np.max(np.linalg.norm(quads - np.median(quads, axis=0), axis=2))
    if spread > float(config.get("source_boundary_max_frame_spread_px", .22 * pitch)):
        raise RuntimeError("source tray boundary moved during frame fusion")
    fused = np.median(quads, axis=0).astype(np.float32)
    evidence = dict(fits[len(fits) // 2][1])
    evidence.update(
        temporal_frame_count=len(frames),
        temporal_success_count=len(fits),
        temporal_boundary_spread_px=float(spread),
        boundary_method="current_red_contour_segment_fusion",
    )
    return fused, evidence


def extract_source_mouths(rectified, config, threshold):
    """Detect isolated dark mouths with local contrast and red ring evidence.

    A black-hat filter measures each hole against its surrounding rim rather
    than an absolute dark value. Components are extracted globally before any
    grid labels exist; elongated shadows and non-red openings are rejected.
    """
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(rectified, cv2.COLOR_BGR2HSV)
    red = np.zeros(gray.shape, bool)
    for lower, upper in config["tube_hue_ranges"]:
        red |= ((hsv[..., 0] >= lower) & (hsv[..., 0] <= upper)
                & (hsv[..., 1] >= config["tube_min_saturation"]))
    contrast = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        np.uint8(contrast >= threshold),
    )
    yy, xx = np.mgrid[:gray.shape[0], :gray.shape[1]]
    proposals = []
    for index in range(1, count):
        _, _, width, height, area = stats[index]
        if (area < 8 or max(width, height) > 18 or min(width, height) < 3
                or max(width, height) > 2 * min(width, height)):
            continue
        x, y = centers[index]
        if not 4 < x < 236 or not 4 < y < 236:
            continue
        radius = max(width, height) / 2 + 2
        distance = np.hypot(xx - x, yy - y)
        ring = ((distance >= max(5, .75 * radius))
                & (distance <= min(13, 1.25 * radius)))
        if not np.any(ring):
            continue
        red_support = float(np.mean(red[ring]))
        if red_support < .65:
            continue
        proposals.append({
            "center": (float(x), float(y)), "red_support": red_support,
            "contrast": float(np.mean(contrast[labels == index])),
            "radius_px": float(radius),
        })
    # Different components of a single broken hole must not become two tubes.
    independent = []
    for proposal in sorted(proposals, key=lambda value: value["red_support"],
                           reverse=True):
        if any(np.linalg.norm(np.subtract(proposal["center"], item["center"]))
               < 14.4 for item in independent):
            continue
        independent.append(proposal)
    return independent


def _fit_mouth_grid(mouths, boundary, inverse_warp, config):
    """Assign independent mouths, then fit and validate the bounded grid."""
    if len(mouths) < int(config.get("dense_grid_min_unique_pairs", 75)):
        return None
    points = np.float32([mouth["center"] for mouth in mouths])
    coordinates = points / 24 - .5
    cells = np.rint(coordinates).astype(int)
    residual = np.linalg.norm(coordinates - cells, axis=1)
    valid = ((residual < .45) & np.all((cells >= 0) & (cells < 10), axis=1))
    cells, points = cells[valid], points[valid]
    if len(set(map(tuple, cells))) != len(cells):
        return None  # Never let duplicate claims improve the fit score.
    if len(cells) < int(config.get("dense_grid_min_unique_pairs", 75)):
        return None
    measured = cv2.perspectiveTransform(points[:, None], inverse_warp)[:, 0]
    radii = np.float32([mouth["radius_px"] for mouth in mouths])[valid]
    offsets = points + np.column_stack((radii, np.zeros_like(radii)))
    radial_points = cv2.perspectiveTransform(
        offsets[:, None], inverse_warp,
    )[:, 0]
    image_radii = np.linalg.norm(radial_points - measured, axis=1)
    pitch = np.median(np.linalg.norm(
        np.roll(boundary, -1, axis=0) - boundary, axis=1,
    )) / 10
    homography, mask = cv2.findHomography(
        np.float32((cells + .5) / 10), measured, cv2.RANSAC, .18 * pitch,
    )
    if homography is None or mask is None:
        return None
    inliers = mask.ravel().astype(bool)
    count = int(np.count_nonzero(inliers))
    if (count < int(config.get("dense_grid_min_ransac_inliers", 45))
            or count < .85 * len(cells)):
        return None
    minimum_support = int(config.get(
        "dense_grid_min_axis_assignment_support", 5,
    ))
    minimum_axes = int(config.get("dense_grid_min_observed_axes", 8))
    for axis in range(2):
        support = np.bincount(cells[inliers, axis], minlength=10)
        if (np.count_nonzero(support >= minimum_support) < minimum_axes
                or np.count_nonzero(support) < 9):
            return None
    fitted = cv2.perspectiveTransform(UNIT_QUAD[None], homography)[0]
    corner_shift = np.linalg.norm(fitted - boundary, axis=1) / pitch
    if np.max(corner_shift) > .40:
        return None
    prediction = cv2.perspectiveTransform(
        np.float32((cells + .5) / 10)[:, None], homography,
    )[:, 0]
    errors = np.linalg.norm(prediction - measured, axis=1)
    return fitted, {
        "mouth_count": len(mouths), "unique_pairs": len(cells),
        "inlier_count": count, "inlier_fraction": count / len(cells),
        "corner_shift_cells": corner_shift.tolist(),
        "median_error_px": float(np.median(errors[inliers])),
        "independent_centers": measured.tolist(),
        "independent_radius_px": image_radii.tolist(),
        "cell_indices": cells.tolist(),
    }


def merge_source_mouths(populations):
    """Merge repeated physical holes across independent contrast masks.

    At least two masks must verify a mouth. No slot coordinates participate
    in merging, so a split hole cannot improve grid support by claiming twice.
    """
    groups, centers = [], []
    for threshold, mouths in populations:
        for mouth in mouths:
            point = np.asarray(mouth["center"], float)
            distances = (
                np.linalg.norm(np.asarray(centers) - point, axis=1)
                if centers else np.empty(0)
            )
            if len(distances) and np.min(distances) < 6:
                index = int(np.argmin(distances))
                groups[index].append(dict(mouth, threshold=threshold))
                centers[index] += (point - centers[index]) / len(groups[index])
            else:
                groups.append([dict(mouth, threshold=threshold)])
                centers.append(point.copy())
    merged = []
    for group in groups:
        if len({mouth["threshold"] for mouth in group}) < 2:
            continue
        merged.append(dict(
            group[0], center=np.median([m["center"] for m in group], axis=0),
            radius_px=float(np.median([m["radius_px"] for m in group])),
            contrast_mask_support=len(group),
        ))
    return merged


def fit_source_grid(image, config, image_side, diagnostics=None):
    """Fit independent mouths under a measured current-frame boundary."""
    boundary, evidence = detect_source_boundary(image, config, image_side)
    warp = cv2.getPerspectiveTransform(boundary, 240 * UNIT_QUAD)
    rectified = cv2.warpPerspective(image, warp, (241, 241))
    inverse = np.linalg.inv(warp)
    best = None
    candidate_counts = {}
    populations = []
    for threshold in (16, 20, 24, 28, 32, 36, 40):
        mouths = extract_source_mouths(rectified, config, threshold)
        populations.append((threshold, mouths))
        candidate_counts[f"local_contrast_{threshold}"] = len(mouths)
        fitted = _fit_mouth_grid(mouths, boundary, inverse, config)
        if fitted is None:
            continue
        quad, fitting = fitted
        score = (fitting["inlier_count"], fitting["inlier_fraction"],
                 -fitting["median_error_px"])
        if best is None or score > best[0]:
            best = score, quad, dict(fitting, contrast_threshold=threshold)
    merged = merge_source_mouths(populations)
    consensus = _fit_mouth_grid(merged, boundary, inverse, config)
    if consensus is not None:
        quad, fitting = consensus
        best = None, quad, dict(
            fitting, contrast_threshold="multi_mask_consensus",
        )
    candidate_counts["multi_mask_consensus"] = len(merged)
    if diagnostics is not None:
        diagnostics.update(candidate_counts=candidate_counts,
                           current_rack_roi=evidence["current_rack_roi"])
    if best is None:
        raise RuntimeError(
            "independent source mouths cannot fit a boundary-constrained "
            "grid; "
            f"counts={candidate_counts}"
        )
    _, quad, fitting = best
    evidence.update(fitting)
    evidence["initial_inner_quad"] = boundary.tolist()
    if diagnostics is not None:
        diagnostics.update(
            selected_strategy="independent-mouths-boundary",
            selected_lattice_size=10, opening_support=fitting["inlier_count"],
            source_instance_grid=evidence, inliers=fitting["inlier_count"],
            fitted_quad=quad.copy(),
            candidate_sets=[("independent_mouths", np.float32(
                fitting["independent_centers"],
            ))],
        )
    return quad, fitting["inlier_count"]


