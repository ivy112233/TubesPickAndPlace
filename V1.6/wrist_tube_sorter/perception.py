"""D435 rack, tube-center, and markerless gripper-center perception."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence
import warnings

import cv2
import numpy as np

from .models import (
    DestinationSlotObservation,
    GridObservation,
    LocalTubeObservation,
    PlacementServoObservation,
    SceneObservation,
    SlotObservation,
    ToolObservation,
    WristFrame,
)
from .adaptive_learning import SlotOccupancyLearner


ROW_LABELS = "ABCDEFGHJK"


def detect_current_rack_quadrilateral(
    image: np.ndarray,
    *,
    image_side: str,
    config: Mapping[str, Any],
) -> np.ndarray | None:
    """Find a current rack boundary from its colored plastic frame.

    The saved observation quad is only a search hint.  The yellow destination
    rack is especially useful when it contains only a few tubes: red-tube
    lattice fitting has too few points, while the rack frame remains visible.
    This helper returns the outer colored frame and leaves the inner divider
    lattice to :func:`detect_square_rack_destination`.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("rack boundary image must be BGR")
    if image_side not in {"left", "right"}:
        raise ValueError(f"invalid rack image side: {image_side}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = image.shape[:2]
    hue_ranges = config.get("rack_frame_hue_ranges", ((15, 45),))
    minimum_saturation = int(config.get("rack_frame_min_saturation", 80))
    minimum_value = int(config.get("rack_frame_min_value", 70))
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    hue = hsv[..., 0]
    saturation = hsv[..., 1]
    value = hsv[..., 2]
    for lower, upper in hue_ranges:
        mask[
            (hue >= int(lower))
            & (hue <= int(upper))
            & (saturation >= minimum_saturation)
            & (value >= minimum_value)
        ] = 255
    close_size = int(config.get("rack_frame_morphology_px", 7))
    close_size = max(3, close_size | 1)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((close_size, close_size), np.uint8),
        iterations=2,
    )
    contours, _ = cv2.findContours(
        mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    image_area = float(height * width)
    minimum_area = float(config.get("rack_frame_min_area_fraction", 0.04))
    maximum_area = float(config.get("rack_frame_max_area_fraction", 0.35))
    side_limit = 0.5 * width
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = abs(float(cv2.contourArea(contour)))
        fraction = area / max(image_area, 1.0)
        if not minimum_area <= fraction <= maximum_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 1.0:
            continue
        polygon = cv2.approxPolyDP(
            contour,
            float(config.get("rack_frame_polygon_epsilon", 0.025))
            * perimeter,
            True,
        )
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        quad = order_quadrilateral(polygon.reshape(4, 2))
        center = quad.mean(axis=0)
        if image_side == "right" and center[0] <= side_limit:
            continue
        if image_side == "left" and center[0] >= side_limit:
            continue
        width_px = min(
            float(np.linalg.norm(quad[1] - quad[0])),
            float(np.linalg.norm(quad[2] - quad[3])),
        )
        height_px = min(
            float(np.linalg.norm(quad[3] - quad[0])),
            float(np.linalg.norm(quad[2] - quad[1])),
        )
        if width_px < 8.0 or height_px < 8.0:
            continue
        # Prefer the largest plausible colored frame.  A separate wall or
        # background contour can be yellow too, but it is normally non-convex
        # or outside the configured rack side.
        candidates.append((area, quad))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def median_observation(frames: Sequence[WristFrame]) -> WristFrame:
    """Build one temporal-median color/depth observation."""
    if len(frames) < 3:
        raise ValueError("at least three frames are required")
    cached_color = getattr(frames[-1], "batch_median_color", None)
    cached_count = getattr(frames[-1], "batch_frame_count", None)
    if (
        cached_color is not None
        and cached_count == len(frames)
        and isinstance(cached_color, np.ndarray)
        and cached_color.shape == frames[-1].color.shape
    ):
        color = np.asarray(cached_color, dtype=np.uint8)
    else:
        color = np.median(
            np.stack([frame.color for frame in frames]), axis=0
        ).astype(np.uint8)
    depth_stack = np.stack([frame.depth_m for frame in frames])
    depth_stack = np.where(depth_stack > 0.0, depth_stack, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        depth = np.nanmedian(depth_stack, axis=0).astype(np.float32)
    depth = np.nan_to_num(depth, nan=0.0)
    return WristFrame(
        color=color,
        depth_m=depth,
        timestamp=frames[-1].timestamp,
        source_frame_number=getattr(frames[-1], "source_frame_number", None),
        source_timestamp_ms=getattr(frames[-1], "source_timestamp_ms", None),
    )


def order_quadrilateral(points: np.ndarray) -> np.ndarray:
    """Order four image points TL, TR, BR, BL."""
    raw = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = raw.mean(axis=0)
    angles = np.arctan2(raw[:, 1] - center[1], raw[:, 0] - center[0])
    cyclic = raw[np.argsort(angles)]
    start = int(np.argmin(cyclic[:, 0] + cyclic[:, 1]))
    cyclic = np.roll(cyclic, -start, axis=0)
    if cyclic[1, 0] < cyclic[-1, 0]:
        cyclic = cyclic[[0, 3, 2, 1]]
    return cyclic.astype(np.float32)


def _slot_uv(slot: str, topology: Mapping[str, Any]) -> tuple[float, float]:
    row = ROW_LABELS.index(slot[0])
    column = int(slot[1:]) - 1
    u = (column + 0.5) / 10.0
    v = (row + 0.5) / 10.0
    if topology["columns_increase_toward"] == "left":
        u = 1.0 - u
    if topology["rows_increase_toward"] == "top":
        v = 1.0 - v
    return u, v


def project_grid_centers(
    quadrilateral: np.ndarray,
    topology: Mapping[str, Any],
) -> dict[str, tuple[float, float]]:
    """Project all 100 logical slot centers into one current image quad."""
    quad = order_quadrilateral(quadrilateral)
    transform = cv2.getPerspectiveTransform(
        np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32),
        quad,
    )
    names = [f"{row}{column}" for row in ROW_LABELS for column in range(1, 11)]
    normalized = np.asarray(
        [_slot_uv(name, topology) for name in names], dtype=np.float32
    ).reshape(-1, 1, 2)
    points = cv2.perspectiveTransform(normalized, transform).reshape(-1, 2)
    return {
        name: (float(point[0]), float(point[1]))
        for name, point in zip(names, points)
    }


def _regularize_projective_tube_centers(
    centers: Mapping[str, tuple[float, float]],
    confidences: Mapping[str, float],
    topology: Mapping[str, Any],
    pitch_px: float,
    config: Mapping[str, Any],
) -> tuple[dict[str, tuple[float, float]], dict[str, float | int]]:
    """Stabilize full-rack centers with one robust projective lattice model.

    Local rim fits remain the primary measurements. A border wall or glare can
    nevertheless pull one corner fit by almost half a cell. RANSAC fits the
    shared planar 10x10 lattice from all confident tubes, rejects those local
    outliers, and supplies their geometrically predicted centers.
    """
    names = [
        f"{row}{column}"
        for row in ROW_LABELS
        for column in range(1, 11)
        if f"{row}{column}" in centers
        and float(confidences.get(f"{row}{column}", 0.0))
        >= float(config.get("dense_grid_center_min_confidence", 0.35))
    ]
    minimum_points = int(
        config.get("dense_grid_center_model_min_points", 60)
    )
    empty_diagnostics = {
        "model_points": len(names),
        "model_inliers": 0,
        "corrected_outliers": 0,
        "maximum_residual_px": 0.0,
    }
    if len(names) < minimum_points:
        return dict(centers), empty_diagnostics
    source = np.asarray(
        [_slot_uv(name, topology) for name in names], dtype=np.float32
    )
    destination = np.asarray([centers[name] for name in names], np.float32)
    ransac_threshold = max(
        1.0,
        float(config.get("dense_grid_center_model_ransac_pitch_fraction", 0.14))
        * float(pitch_px),
    )
    homography, mask = cv2.findHomography(
        source,
        destination,
        cv2.RANSAC,
        ransac_threshold,
    )
    if homography is None or mask is None:
        return dict(centers), empty_diagnostics
    inliers = mask.reshape(-1).astype(bool)
    minimum_inliers = int(
        config.get("dense_grid_center_model_min_inliers", 60)
    )
    inlier_count = int(np.count_nonzero(inliers))
    minimum_axes = int(
        config.get("dense_grid_center_model_min_observed_axes", 8)
    )
    inlier_names = [name for name, accepted in zip(names, inliers) if accepted]
    observed_rows = len({name[0] for name in inlier_names})
    observed_columns = len({int(name[1:]) for name in inlier_names})
    if (
        inlier_count < minimum_inliers
        or observed_rows < minimum_axes
        or observed_columns < minimum_axes
    ):
        diagnostics = dict(empty_diagnostics)
        diagnostics["model_inliers"] = inlier_count
        return dict(centers), diagnostics
    # Refit on only the accepted population for a stable sub-pixel estimate,
    # especially at the four extrapolated rack corners.
    refined_homography, _ = cv2.findHomography(
        source[inliers], destination[inliers], method=0
    )
    if refined_homography is not None:
        homography = refined_homography
    all_names = [name for name in centers if name[0] in ROW_LABELS]
    all_source = np.asarray(
        [_slot_uv(name, topology) for name in all_names], dtype=np.float32
    )
    predicted = cv2.perspectiveTransform(
        all_source.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    outlier_threshold = max(
        ransac_threshold,
        float(config.get("dense_grid_center_outlier_pitch_fraction", 0.18))
        * float(pitch_px),
    )
    model_weight = float(
        np.clip(
            float(config.get("dense_grid_center_model_blend", 0.35)),
            0.0,
            1.0,
        )
    )
    regularized = dict(centers)
    corrected_outliers = 0
    maximum_residual = 0.0
    for name, model_center in zip(all_names, predicted):
        measured = np.asarray(centers[name], dtype=np.float64)
        residual = float(np.linalg.norm(measured - model_center))
        maximum_residual = max(maximum_residual, residual)
        if residual > outlier_threshold:
            value = model_center
            corrected_outliers += 1
        else:
            value = (
                (1.0 - model_weight) * measured
                + model_weight * model_center
            )
        regularized[name] = (float(value[0]), float(value[1]))
    return regularized, {
        "model_points": len(names),
        "model_inliers": inlier_count,
        "corrected_outliers": corrected_outliers,
        "maximum_residual_px": maximum_residual,
    }


def _tube_template_class(name: str) -> str:
    """Return the rack-region class used by the unlabeled appearance model."""
    row = ROW_LABELS.index(name[0])
    column = int(name[1:]) - 1
    if row in (0, 9) and column in (0, 9):
        return "corner"
    if row == 0:
        return "top"
    if row == 9:
        return "bottom"
    if column == 0:
        return "left"
    if column == 9:
        return "right"
    return "interior"


def _subpixel_correlation_peak(
    response: np.ndarray,
    x: int,
    y: int,
) -> tuple[float, float]:
    """Refine one integer template-correlation maximum parabolically."""

    def offset(before: float, peak: float, after: float) -> float:
        denominator = before - 2.0 * peak + after
        if abs(denominator) < 1e-7:
            return 0.0
        value = 0.5 * (before - after) / denominator
        return float(np.clip(value, -0.75, 0.75))

    dx = 0.0
    dy = 0.0
    if 0 < x < response.shape[1] - 1:
        dx = offset(
            float(response[y, x - 1]),
            float(response[y, x]),
            float(response[y, x + 1]),
        )
    if 0 < y < response.shape[0] - 1:
        dy = offset(
            float(response[y - 1, x]),
            float(response[y, x]),
            float(response[y + 1, x]),
        )
    return dx, dy


def _refine_centers_with_self_supervised_template(
    image: np.ndarray,
    centers: Mapping[str, tuple[float, float]],
    confidences: Mapping[str, float],
    pitch_px: float,
    config: Mapping[str, Any],
) -> tuple[dict[str, tuple[float, float]], dict[str, float | int]]:
    """Learn tube appearance from the current rack and refine local centers.

    The 100 repeated tube mouths provide their own unlabeled training set.
    Separate templates are learned for the interior and each rack edge so a
    nearby red wall is not mistaken for a displaced tube rim. Correlation is
    searched only within a small fraction of one semantic cell, and uncertain
    or excessive corrections leave the projective center unchanged. Corners
    intentionally stay on the robust projective estimate because each corner
    class has only one sample and cannot train an independent appearance model.
    """
    diagnostics: dict[str, float | int] = {
        "training_points": 0,
        "template_count": 0,
        "accepted_corrections": 0,
        "rejected_low_score": 0,
        "rejected_large_shift": 0,
        "median_shift_px": 0.0,
        "maximum_shift_px": 0.0,
    }
    if not bool(
        config.get("dense_grid_self_supervised_center_refinement", False)
    ):
        return dict(centers), diagnostics
    if image.ndim != 3 or image.shape[2] != 3:
        return dict(centers), diagnostics
    pitch = float(pitch_px)
    if not np.isfinite(pitch) or pitch < 6.0:
        return dict(centers), diagnostics

    minimum_confidence = float(
        config.get("dense_grid_appearance_min_source_confidence", 0.35)
    )
    names = [
        name
        for name in centers
        if name[0] in ROW_LABELS
        and float(confidences.get(name, 0.0)) >= minimum_confidence
    ]
    minimum_points = int(
        config.get("dense_grid_appearance_min_training_points", 60)
    )
    diagnostics["training_points"] = len(names)
    if len(names) < minimum_points:
        return dict(centers), diagnostics

    span_fraction = float(
        config.get("dense_grid_appearance_template_span_pitch_fraction", 0.62)
    )
    side = max(7, int(round(span_fraction * pitch)))
    if side % 2 == 0:
        side += 1
    search_radius = max(
        1,
        int(
            round(
                float(
                    config.get(
                        "dense_grid_appearance_search_pitch_fraction", 0.14
                    )
                )
                * pitch
            )
        ),
    )
    maximum_shift = max(
        0.5,
        float(
            config.get(
                "dense_grid_appearance_max_shift_pitch_fraction", 0.12
            )
        )
        * pitch,
    )
    minimum_class_points = int(
        config.get("dense_grid_appearance_min_class_points", 6)
    )
    minimum_correlation = float(
        config.get("dense_grid_appearance_min_correlation", 0.55)
    )
    minimum_improvement = float(
        config.get("dense_grid_appearance_min_improvement", 0.04)
    )
    blend = float(
        np.clip(
            float(config.get("dense_grid_appearance_blend", 0.65)),
            0.0,
            1.0,
        )
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    grouped_patches: dict[str, list[np.ndarray]] = {}
    height, width = gray.shape
    half_search_patch = 0.5 * (side + 2 * search_radius)
    usable_names = []
    for name in names:
        center = np.asarray(centers[name], dtype=np.float64)
        if (
            center[0] < half_search_patch
            or center[0] >= width - half_search_patch
            or center[1] < half_search_patch
            or center[1] >= height - half_search_patch
        ):
            continue
        kind = _tube_template_class(name)
        if kind == "corner":
            continue
        patch = cv2.getRectSubPix(gray, (side, side), tuple(center))
        grouped_patches.setdefault(kind, []).append(patch.astype(np.float32))
        usable_names.append(name)

    templates: dict[str, np.ndarray] = {}
    for kind, patches in grouped_patches.items():
        if len(patches) < minimum_class_points:
            continue
        template = np.median(np.stack(patches), axis=0).astype(np.float32)
        if kind == "interior":
            # The tube mouth is centrally symmetric. Enforcing that prior
            # removes residual bias in the automatically supplied centers.
            template = 0.5 * (template + np.flip(template, axis=(0, 1)))
        if float(np.std(template)) < 2.0:
            continue
        templates[kind] = np.ascontiguousarray(template)
    diagnostics["template_count"] = len(templates)
    if not templates:
        return dict(centers), diagnostics

    refined = dict(centers)
    accepted_shifts: list[float] = []
    for name in usable_names:
        kind = _tube_template_class(name)
        template = templates.get(kind)
        if template is None:
            continue
        center = np.asarray(centers[name], dtype=np.float64)
        search = cv2.getRectSubPix(
            gray,
            (side + 2 * search_radius, side + 2 * search_radius),
            tuple(center),
        ).astype(np.float32)
        response = cv2.matchTemplate(
            search,
            template,
            cv2.TM_CCOEFF_NORMED,
        )
        _, peak, _, peak_location = cv2.minMaxLoc(response)
        zero_score = float(response[search_radius, search_radius])
        if (
            not np.isfinite(peak)
            or float(peak) < minimum_correlation
            or float(peak) - zero_score < minimum_improvement
        ):
            diagnostics["rejected_low_score"] += 1
            continue
        peak_x, peak_y = peak_location
        subpixel_x, subpixel_y = _subpixel_correlation_peak(
            response, peak_x, peak_y
        )
        delta = np.asarray(
            [
                float(peak_x - search_radius) + subpixel_x,
                float(peak_y - search_radius) + subpixel_y,
            ],
            dtype=np.float64,
        )
        shift = float(np.linalg.norm(delta))
        if not np.isfinite(shift) or shift > maximum_shift:
            diagnostics["rejected_large_shift"] += 1
            continue
        value = center + blend * delta
        refined[name] = (float(value[0]), float(value[1]))
        accepted_shifts.append(float(blend * shift))

    diagnostics["accepted_corrections"] = len(accepted_shifts)
    if accepted_shifts:
        diagnostics["median_shift_px"] = float(np.median(accepted_shifts))
        diagnostics["maximum_shift_px"] = float(np.max(accepted_shifts))
    return refined, diagnostics


def _project_normalized_points(
    quadrilateral: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Project normalized rack coordinates through one perspective quad."""
    transform = cv2.getPerspectiveTransform(
        np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32),
        order_quadrilateral(quadrilateral),
    )
    values = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(values, transform).reshape(-1, 2)


def _best_ten_point_row(
    points: np.ndarray,
    expected_spacing: float,
) -> np.ndarray | None:
    """Select the ten points that most closely form one projected rack row."""
    ordered = np.asarray(points, dtype=np.float32)
    ordered = ordered[np.argsort(ordered[:, 0])]
    if len(ordered) < 10:
        return None
    best = None
    grid_indices = np.arange(10, dtype=np.float64)
    # Reflections and broken red annuli can produce several components per
    # physical tube.  Fit a ten-position row model and assign the closest
    # unique candidate instead of rejecting rows containing more than 14
    # components or enumerating an exponential number of combinations.
    for first_index in range(len(ordered) - 1):
        for last_index in range(first_index + 1, len(ordered)):
            spacing = float(
                (ordered[last_index, 0] - ordered[first_index, 0]) / 9.0
            )
            if not 0.55 * expected_spacing <= spacing <= 1.55 * expected_spacing:
                continue
            predicted_x = ordered[first_index, 0] + grid_indices * spacing
            distances = np.abs(predicted_x[:, None] - ordered[None, :, 0])
            selected_indices = []
            used = set()
            for grid_index in range(10):
                available = np.argsort(distances[grid_index])
                point_index = next(
                    (int(value) for value in available if int(value) not in used),
                    None,
                )
                if point_index is None or (
                    distances[grid_index, point_index] > 0.38 * spacing
                ):
                    break
                used.add(point_index)
                selected_indices.append(point_index)
            if len(selected_indices) != 10:
                continue
            selected = ordered[selected_indices]
            x_fit = np.polyfit(grid_indices, selected[:, 0], 1)
            y_fit = np.polyfit(grid_indices, selected[:, 1], 1)
            residual = np.column_stack(
                (
                    selected[:, 0] - np.polyval(x_fit, grid_indices),
                    selected[:, 1] - np.polyval(y_fit, grid_indices),
                )
            )
            rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
            score = (rms, abs(float(x_fit[0]) - expected_spacing))
            if best is None or score < best[0]:
                best = (score, selected)
    return None if best is None else best[1]


def _largest_true_run(values: np.ndarray) -> tuple[int, int] | None:
    """Return the half-open bounds of the longest contiguous true run."""
    best = None
    start = None
    for index, value in enumerate(np.append(values.astype(bool), False)):
        if value and start is None:
            start = index
        elif not value and start is not None:
            candidate = (start, index)
            if best is None or candidate[1] - candidate[0] > best[1] - best[0]:
                best = candidate
            start = None
    return best


def _current_red_rack_roi(
    image: np.ndarray,
    config: Mapping[str, Any],
    image_side: str,
    expected_spacing: float,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Find the current red source-rack tray from image evidence only."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0]
    saturation = hsv[..., 1]
    red = np.zeros(hue.shape, dtype=np.uint8)
    for lower, upper in config["tube_hue_ranges"]:
        red[
            (hue >= int(lower))
            & (hue <= int(upper))
            & (
                saturation
                >= max(60, int(round(0.75 * config["tube_min_saturation"])))
            )
        ] = 255
    height, width = red.shape
    if image_side == "left":
        side_x0, side_x1 = 0, int(round(0.58 * width))
    elif image_side == "right":
        side_x0, side_x1 = int(round(0.42 * width)), width
    else:
        raise ValueError(f"invalid rack image side: {image_side}")
    side_mask = red[:, side_x0:side_x1] > 0
    row_threshold = max(30, int(round(0.08 * side_mask.shape[1])))
    row_active = side_mask.sum(axis=1) >= row_threshold
    row_active = cv2.morphologyEx(
        row_active.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((7, 1), np.uint8),
    ).reshape(-1).astype(bool)
    y_bounds = _largest_true_run(row_active)
    if y_bounds is None or y_bounds[1] - y_bounds[0] < 6.0 * expected_spacing:
        return None
    y0, y1 = y_bounds
    tray_mask = side_mask[y0:y1]
    column_threshold = max(10, int(round(0.08 * tray_mask.shape[0])))
    column_active = tray_mask.sum(axis=0) >= column_threshold
    column_active = cv2.morphologyEx(
        column_active.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((1, 7), np.uint8),
    ).reshape(-1).astype(bool)
    x_bounds = _largest_true_run(column_active)
    if x_bounds is None or x_bounds[1] - x_bounds[0] < 6.0 * expected_spacing:
        return None
    x0, x1 = side_x0 + x_bounds[0], side_x0 + x_bounds[1]
    side_margin = max(2, int(round(0.15 * expected_spacing)))
    top_margin = side_margin
    # The tray's solid red front wall lies below the tenth tube row and creates
    # convincing false circles/components.  Exclude one full pitch there.
    detected_height = y1 - y0
    bottom_margin_fraction = (
        0.90 if detected_height > 9.8 * expected_spacing else 0.20
    )
    bottom_margin = max(3, int(round(bottom_margin_fraction * expected_spacing)))
    return (
        x0 + side_margin,
        y0 + top_margin,
        x1 - side_margin,
        y1 - bottom_margin,
        red,
    )


def _dense_grid_candidate_sets(
    image: np.ndarray,
    configured_quad: np.ndarray,
    config: Mapping[str, Any],
    image_side: str | None = None,
) -> tuple[
    list[tuple[str, np.ndarray]],
    np.ndarray,
    float,
    tuple[int, int, int, int] | None,
]:
    """Return independent tube-opening candidates and a diagnostic red mask."""
    quad = order_quadrilateral(configured_quad)
    height, width = image.shape[:2]
    if image_side is None:
        image_side = (
            "left" if float(quad[:, 0].mean()) < 0.5 * width else "right"
        )
    # Bootstrap only from the current image dimensions and the fixed 10x10
    # rack topology. Required-box registration does not obtain scale or slot
    # coordinates from the saved quadrilateral.
    expected_spacing = min(height, width) / 30.0
    detected_roi = _current_red_rack_roi(
        image, config, image_side, expected_spacing
    )
    if detected_roi is None:
        x_min, y_min = np.min(quad, axis=0)
        x_max, y_max = np.max(quad, axis=0)
        margin = float(config.get("dense_grid_search_margin_fraction", 0.55))
        x_margin = margin * max(x_max - x_min, expected_spacing * 10.0)
        y_margin = margin * max(y_max - y_min, expected_spacing * 10.0)
        x0 = max(0.0, x_min - x_margin)
        x1 = min(float(width - 1), x_max + x_margin)
        y0 = max(0.0, y_min - y_margin)
        y1 = min(float(height - 1), y_max + y_margin)
        current_roi = None
    else:
        x0, y0, x1, y1, _ = detected_roi
        current_roi = (int(x0), int(y0), int(x1), int(y1))
        expected_spacing = float(
            np.median(
                [
                    (x1 - x0) / 10.5,
                    (y1 - y0) / 10.5,
                ]
            )
        )

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0]
    saturation = hsv[..., 1]
    value = hsv[..., 2]
    red_hue = np.zeros(hue.shape, dtype=bool)
    for lower, upper in config["tube_hue_ranges"]:
        red_hue |= (hue >= int(lower)) & (hue <= int(upper))
    red_hue &= saturation >= int(config["tube_min_saturation"])
    red_mask = np.zeros(hue.shape, dtype=np.uint8)
    red_mask[red_hue] = 255

    maximum_span = max(8, int(round(1.45 * expected_spacing)))
    maximum_area = max(40, int(round(0.75 * expected_spacing**2)))
    candidate_sets: list[tuple[str, np.ndarray]] = []
    value_limits = list(config.get("dense_grid_dark_value_limits", (70, 80, 90)))
    # The unrestricted red mask handles bright, evenly illuminated rings.
    # Dark-value masks remain independent so merged bright regions cannot
    # hide the small inner annuli used by the original detector.
    masks = [(f"red_value_le_{limit}", red_hue & (value <= int(limit)))
             for limit in value_limits]
    masks.append(("all_saturated_red", red_hue))
    for name, selected_mask in masks:
        mask = np.zeros(hue.shape, dtype=np.uint8)
        mask[selected_mask] = 255
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        points = []
        for index in range(1, count):
            component_x, component_y, component_w, component_h, area = stats[index]
            center_x, center_y = centroids[index]
            if not (x0 <= center_x <= x1 and y0 <= center_y <= y1):
                continue
            if not 3 <= area <= maximum_area:
                continue
            if component_w > maximum_span or component_h > maximum_span:
                continue
            points.append((float(center_x), float(center_y)))
        candidate_sets.append(
            (name, np.asarray(points, dtype=np.float32).reshape(-1, 2))
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=max(4.0, 0.52 * expected_spacing),
        # Full-rack observation has a much stronger illumination gradient
        # than close-view tube detection. Keep an independent edge threshold
        # so dark rows remain visible without weakening grasp detection.
        param1=float(
            config.get(
                "dense_grid_hough_param1",
                config.get("tube_hough_param1", 70),
            )
        ),
        param2=float(config.get("dense_grid_hough_param2", 7)),
        minRadius=max(2, int(round(0.16 * expected_spacing))),
        maxRadius=max(4, int(round(0.62 * expected_spacing))),
    )
    hough_points = []
    if circles is not None:
        yy, xx = np.ogrid[:height, :width]
        minimum_red_fraction = float(
            config.get("dense_grid_hough_red_annulus_min_fraction", 0.35)
        )
        for center_x, center_y, radius in circles[0]:
            radial = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)
            annulus = (
                (radial >= max(2.0, 0.55 * radius))
                & (radial <= max(4.0, 1.25 * radius))
            )
            red_fraction = float(np.mean(red_mask[annulus] > 0))
            if (
                x0 <= center_x <= x1
                and y0 <= center_y <= y1
                and red_fraction >= minimum_red_fraction
            ):
                hough_points.append((float(center_x), float(center_y)))
    candidate_sets.append(
        (
            "red_annulus_hough",
            np.asarray(hough_points, dtype=np.float32).reshape(-1, 2),
        )
    )
    return candidate_sets, red_mask, expected_spacing, current_roi


def _fit_grid_candidate_points(
    points: np.ndarray,
    expected_spacing: float,
    minimum_components: int,
    minimum_inliers: int,
) -> tuple[np.ndarray, int, int, float] | None:
    """Fit one 10x10 perspective rack to a single candidate population."""
    if len(points) < minimum_components:
        return None
    row_model = None
    pitch_values = np.linspace(0.62 * expected_spacing, 1.45 * expected_spacing, 96)
    for row_pitch in pitch_values:
        for point_y in points[:, 1]:
            for row_index in range(10):
                first_y = float(point_y) - row_index * row_pitch
                assigned = np.rint((points[:, 1] - first_y) / row_pitch).astype(int)
                residual = np.abs(points[:, 1] - (first_y + assigned * row_pitch))
                valid = (
                    (assigned >= 0)
                    & (assigned < 10)
                    & (residual < 0.38 * row_pitch)
                )
                if not np.any(valid):
                    continue
                row_counts = np.bincount(assigned[valid], minlength=10)
                score = (
                    int(np.count_nonzero(row_counts)),
                    int(sum(min(int(value), 16) for value in row_counts)),
                    -abs(float(row_pitch) - expected_spacing),
                    -float(np.mean(residual[valid])),
                )
                if row_model is None or score > row_model[0]:
                    row_model = (score, first_y, float(row_pitch))
    if row_model is None or row_model[0][0] < 10:
        return None
    _, first_y, row_pitch = row_model
    anchor_tolerance = 0.66 * row_pitch
    top_points = points[np.abs(points[:, 1] - first_y) < anchor_tolerance]
    bottom_points = points[
        np.abs(points[:, 1] - (first_y + 9.0 * row_pitch)) < anchor_tolerance
    ]
    top_row = _best_ten_point_row(top_points, expected_spacing)
    bottom_row = _best_ten_point_row(bottom_points, expected_spacing)
    if top_row is None or bottom_row is None:
        return None
    expected = np.asarray(
        [
            (1.0 - row / 9.0) * top_row[column]
            + (row / 9.0) * bottom_row[column]
            for row in range(10)
            for column in range(10)
        ],
        dtype=np.float32,
    )
    distances = np.linalg.norm(expected[:, None, :] - points[None, :, :], axis=2)
    assigned_expected = set()
    assigned_points = set()
    pairs = []
    for flat_index in np.argsort(distances, axis=None):
        expected_index, point_index = np.unravel_index(flat_index, distances.shape)
        if distances[expected_index, point_index] > 0.55 * row_pitch:
            break
        if expected_index in assigned_expected or point_index in assigned_points:
            continue
        assigned_expected.add(int(expected_index))
        assigned_points.add(int(point_index))
        pairs.append((int(expected_index), int(point_index)))
    if len(pairs) < minimum_inliers:
        return None
    source = np.asarray(
        [
            [
                (expected_index % 10 + 0.5) / 10.0,
                (expected_index // 10 + 0.5) / 10.0,
            ]
            for expected_index, _ in pairs
        ],
        dtype=np.float32,
    )
    destination = np.asarray(
        [points[point_index] for _, point_index in pairs], dtype=np.float32
    )
    homography, inliers = cv2.findHomography(
        source,
        destination,
        cv2.RANSAC,
        max(1.5, 0.16 * row_pitch),
    )
    if homography is None or inliers is None:
        return None
    inlier_count = int(inliers.sum())
    if inlier_count < minimum_inliers:
        return None
    fitted_quad = cv2.perspectiveTransform(
        np.asarray([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], np.float32),
        homography,
    )[0]
    reprojection = cv2.perspectiveTransform(
        source.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    median_error = float(np.median(np.linalg.norm(reprojection - destination, axis=1)))
    return order_quadrilateral(fitted_quad), inlier_count, len(pairs), median_error


def _fit_current_perspective_grid(
    points: np.ndarray,
    expected_spacing: float,
    config: Mapping[str, Any],
    lattice_size: int = 10,
) -> tuple[np.ndarray, int, int, float] | None:
    """Recover a rack homography from tube centres or interstitial junctions.

    ``lattice_size=10`` means the candidates are physical tube centres.
    ``lattice_size=11`` means they are the eleven-by-eleven junctions around
    the ten-by-ten tubes; in that case the returned quadrilateral is fitted to
    junction coordinates 0..1 and its cell centres are the tube centres.
    """
    if lattice_size not in (10, 11):
        raise ValueError("dense rack lattice size must be 10 or 11")
    minimum_components = int(config.get("dense_grid_min_components", 60))
    if len(points) < minimum_components:
        return None
    # Estimate the two local lattice directions from neighbouring candidates.
    # Doing this in 2-D is important: in the real D435 view a row is slanted,
    # so grouping candidates only by image Y moves the left-most opening into
    # the following row.  That was the source of the half-cell registrations
    # visible in the old diagnostic image.
    deltas = (points[None, :, :] - points[:, None, :]).reshape(-1, 2)
    lengths = np.linalg.norm(deltas, axis=1)
    neighbours = deltas[
        (lengths >= 0.70 * expected_spacing)
        & (lengths <= 1.32 * expected_spacing)
    ]
    horizontal = neighbours[
        (neighbours[:, 0] > 0.0)
        & (np.abs(neighbours[:, 1]) < 0.42 * neighbours[:, 0])
    ]
    vertical = neighbours[
        (neighbours[:, 1] > 0.0)
        & (np.abs(neighbours[:, 0]) < 0.62 * neighbours[:, 1])
    ]
    if len(horizontal) < 12 or len(vertical) < 12:
        return None

    horizontal_step = np.median(horizontal, axis=0)
    vertical_step = np.median(vertical, axis=0)
    horizontal = horizontal[
        np.linalg.norm(horizontal - horizontal_step, axis=1)
        <= 0.28 * expected_spacing
    ]
    vertical = vertical[
        np.linalg.norm(vertical - vertical_step, axis=1)
        <= 0.28 * expected_spacing
    ]
    if len(horizontal) < 10 or len(vertical) < 10:
        return None
    horizontal_step = np.median(horizontal, axis=0)
    vertical_step = np.median(vertical, axis=0)
    basis = np.column_stack((horizontal_step, vertical_step))
    if abs(float(np.linalg.det(basis))) < 0.25 * expected_spacing**2:
        return None

    lattice_coordinates = np.linalg.solve(basis, points.T).T
    phase_samples = int(config.get("dense_grid_phase_samples", 201))
    phase_tolerance = float(
        config.get("dense_grid_phase_tolerance", 0.16)
    )
    for axis in range(2):
        phases = np.linspace(0.0, 1.0, phase_samples, endpoint=False)
        values = lattice_coordinates[:, axis]
        phase_scores = []
        for phase in phases:
            phase_residual = np.abs(
                values - phase - np.rint(values - phase)
            )
            phase_scores.append(
                float(np.sum(np.exp(-((phase_residual / phase_tolerance) ** 2))))
            )
        lattice_coordinates[:, axis] -= phases[int(np.argmax(phase_scores))]

    integer_coordinates = np.rint(lattice_coordinates).astype(int)
    image_residuals = np.linalg.norm(
        (lattice_coordinates - integer_coordinates) @ basis.T,
        axis=1,
    )
    phase_valid = image_residuals <= float(
        config.get("dense_grid_lattice_residual_pitch_fraction", 0.36)
    ) * expected_spacing
    if int(np.count_nonzero(phase_valid)) < minimum_components:
        return None

    valid_integer = integer_coordinates[phase_valid]
    best_window = None
    for first_column in range(
        int(np.min(valid_integer[:, 0])) - 1,
        int(np.max(valid_integer[:, 0])) + 1,
    ):
        for first_row in range(
            int(np.min(valid_integer[:, 1])) - 1,
            int(np.max(valid_integer[:, 1])) + 1,
        ):
            in_window = (
                phase_valid
                & (integer_coordinates[:, 0] >= first_column)
                & (integer_coordinates[:, 0] < first_column + lattice_size)
                & (integer_coordinates[:, 1] >= first_row)
                & (integer_coordinates[:, 1] < first_row + lattice_size)
            )
            occupied_cells = {
                (int(column - first_column), int(row - first_row))
                for column, row in integer_coordinates[in_window]
            }
            score = (len(occupied_cells), int(np.count_nonzero(in_window)))
            if best_window is None or score > best_window[0]:
                best_window = (score, first_column, first_row, in_window)
    if best_window is None:
        return None

    _, first_column, first_row, in_window = best_window
    # Keep only the candidate with the smallest lattice residual in each cell.
    cell_candidates: dict[tuple[int, int], tuple[float, int]] = {}
    for point_index in np.flatnonzero(in_window):
        column = int(integer_coordinates[point_index, 0] - first_column)
        row = int(integer_coordinates[point_index, 1] - first_row)
        key = (column, row)
        candidate = (float(image_residuals[point_index]), int(point_index))
        if key not in cell_candidates or candidate < cell_candidates[key]:
            cell_candidates[key] = candidate
    pairs = [
        (row * lattice_size + column, point_index)
        for (column, row), (_, point_index) in cell_candidates.items()
    ]
    minimum_pairs = int(config.get("dense_grid_min_unique_pairs", 75))
    if len(pairs) < minimum_pairs:
        return None
    if lattice_size == 10:
        normalized_points = np.asarray(
            [
                [(column + 0.5) / 10.0, (row + 0.5) / 10.0]
                for row in range(10)
                for column in range(10)
            ],
            dtype=np.float32,
        )
    else:
        normalized_points = np.asarray(
            [
                [column / 10.0, row / 10.0]
                for row in range(11)
                for column in range(11)
            ],
            dtype=np.float32,
        )
    source = np.asarray(
        [normalized_points[index] for index, _ in pairs],
        dtype=np.float32,
    )
    destination = np.asarray(
        [points[index] for _, index in pairs],
        dtype=np.float32,
    )
    homography, inliers = cv2.findHomography(
        source,
        destination,
        cv2.RANSAC,
        max(1.5, 0.18 * expected_spacing),
    )
    if homography is None or inliers is None:
        return None
    inlier_count = int(inliers.sum())
    minimum_ransac_inliers = int(
        config.get("dense_grid_min_ransac_inliers", 45)
    )
    if inlier_count < minimum_ransac_inliers:
        return None
    expected_indices = np.asarray([index for index, _ in pairs], dtype=int)
    row_support = np.bincount(
        expected_indices // lattice_size, minlength=lattice_size
    )
    column_support = np.bincount(
        expected_indices % lattice_size, minlength=lattice_size
    )
    minimum_axis_support = int(config.get("dense_grid_min_axis_assignment_support", 5))
    minimum_observed_axes = int(config.get("dense_grid_min_observed_axes", 8))
    if (
        int(np.count_nonzero(row_support >= minimum_axis_support))
        < minimum_observed_axes
        or int(np.count_nonzero(column_support >= minimum_axis_support))
        < minimum_observed_axes
        or int(np.count_nonzero(row_support)) < lattice_size - 1
        or int(np.count_nonzero(column_support)) < lattice_size - 1
    ):
        return None
    fitted_quad = cv2.perspectiveTransform(
        np.asarray(
            [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]],
            dtype=np.float32,
        ),
        homography,
    )[0]
    reprojection = cv2.perspectiveTransform(
        source.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    median_error = float(
        np.median(np.linalg.norm(reprojection - destination, axis=1))
    )
    return order_quadrilateral(fitted_quad), inlier_count, len(pairs), median_error


def _fit_dense_red_tube_grid(
    image: np.ndarray,
    configured_quad: np.ndarray,
    config: Mapping[str, Any],
    diagnostics: dict[str, Any] | None = None,
    image_side: str | None = None,
    require_current_roi: bool = False,
) -> tuple[np.ndarray, int] | None:
    """Recover the current 10x10 rack quad from its dark red tube openings.

    A configured pixel quad is only an approximate search region.  The actual
    rack can move in the D435 image when the camera mount or observation pose
    changes, so it must not define semantic slot coordinates by itself.
    """
    if (config.get("source_instance_grid_enabled", False)
            and image_side == config.get("box_1_image_side", "left")):
        from .source_rack import fit_source_grid

        try:
            return fit_source_grid(image, config, image_side, diagnostics)
        except RuntimeError as error:
            if diagnostics is not None:
                diagnostics["source_instance_error"] = str(error)
            return None
    candidate_sets, red_mask, expected_spacing, current_roi = (
        _dense_grid_candidate_sets(
            image,
            configured_quad,
            config,
            image_side=image_side,
        )
    )
    if require_current_roi and current_roi is None:
        if diagnostics is not None:
            diagnostics.update(
                {
                    "candidate_counts": {},
                    "red_mask": red_mask,
                    "candidate_sets": candidate_sets,
                    "selected_strategy": None,
                    "current_rack_roi": None,
                }
            )
        return None
    best = None
    counts = {}
    candidate_lookup = dict(candidate_sets)
    opening_evidence = (
        candidate_lookup.get("red_value_le_90", np.empty((0, 2), np.float32)),
        candidate_lookup.get("red_annulus_hough", np.empty((0, 2), np.float32)),
    )
    hypotheses = []
    for name, points in candidate_sets:
        counts[name] = int(len(points))
        for lattice_size in (10, 11):
            fitted = _fit_current_perspective_grid(
                points,
                expected_spacing,
                config,
                lattice_size=lattice_size,
            )
            if fitted is None:
                continue
            fitted_quad, inlier_count, pair_count, median_error = fitted
            projected = np.asarray(
                list(
                    project_grid_centers(
                        fitted_quad,
                        {
                            "rows_increase_toward": "bottom",
                            "columns_increase_toward": "right",
                        },
                    ).values()
                ),
                dtype=np.float32,
            )
            opening_support = max(
                (
                    len(
                        _assign_nearest_unique(
                            projected,
                            evidence,
                            maximum_distance=distance_fraction
                            * expected_spacing,
                        )
                    )
                    for evidence, distance_fraction in zip(
                        opening_evidence, (0.34, 0.38)
                    )
                ),
                default=0,
            )
            hypotheses.append(
                (
                    opening_support,
                    lattice_size,
                    pair_count,
                    inlier_count,
                    median_error,
                    fitted_quad,
                    name,
                )
            )
    minimum_opening_support = int(
        config.get("dense_grid_min_opening_support", 75)
    )
    supported_ten = [
        value
        for value in hypotheses
        if value[0] >= minimum_opening_support and value[1] == 10
    ]
    supported = supported_ten or [
        value for value in hypotheses if value[0] >= minimum_opening_support
    ]
    if supported:
        selected = max(
            supported,
            key=lambda value: (
                value[0],
                value[3],
                value[2],
                -value[4],
            ),
        )
        opening_support, lattice_size, _, inlier_count, _, fitted_quad, name = (
            selected
        )
        best = (
            (opening_support, inlier_count),
            fitted_quad,
            inlier_count,
            name,
            lattice_size,
        )
    if diagnostics is not None:
        diagnostics.update(
            {
                "candidate_counts": counts,
                "red_mask": red_mask,
                "candidate_sets": candidate_sets,
                "selected_strategy": None if best is None else best[3],
                "opening_support": None if best is None else best[0][0],
                "selected_lattice_size": None if best is None else best[4],
                "current_rack_roi": current_roi,
            }
        )
    if best is None:
        return None
    return best[1], best[2]


def detect_fixed_grid_destination(
    image: np.ndarray,
    calibrated_quad: np.ndarray,
    config: Mapping[str, Any],
    slot: str,
    *,
    image_side: str,
) -> DestinationSlotObservation:
    """Project one slot from a calibrated 10x10 outer quadrilateral.

    The four points are the outer corners of the 10x10 cell area in TL, TR,
    BR, BL order. No current-frame line, junction, or individual-cell
    detection is performed. Vision is retained only for the independent red
    tube occupancy gate at the projected destination.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("destination image must be one BGR frame")
    if image_side not in ("left", "right"):
        raise ValueError(f"invalid destination rack image side: {image_side}")
    name = str(slot).upper()
    if len(name) < 2 or name[0] not in ROW_LABELS:
        raise ValueError(f"invalid destination slot: {slot}")
    try:
        column = int(name[1:])
    except ValueError as error:
        raise ValueError(f"invalid destination slot: {slot}") from error
    if not 1 <= column <= 10:
        raise ValueError(f"invalid destination slot: {slot}")

    raw_quad = np.asarray(calibrated_quad, dtype=np.float32)
    if raw_quad.shape != (4, 2) or not np.isfinite(raw_quad).all():
        raise RuntimeError(
            "fixed destination grid requires four finite image corners"
        )
    quad = order_quadrilateral(raw_quad)
    height, width = image.shape[:2]
    if (
        np.any(quad[:, 0] < 0)
        or np.any(quad[:, 0] >= width)
        or np.any(quad[:, 1] < 0)
        or np.any(quad[:, 1] >= height)
    ):
        raise RuntimeError("fixed destination grid corners leave the image")
    area = abs(float(cv2.contourArea(quad)))
    if area < 0.01 * float(width * height):
        raise RuntimeError("fixed destination grid quadrilateral is too small")

    topology = {
        "rows_increase_toward": str(config["rows_increase_toward"]),
        "columns_increase_toward": str(config["columns_increase_toward"]),
    }
    centers = project_grid_centers(quad, topology)
    center = np.asarray(centers[name], dtype=np.float64)
    pitch = semantic_slot_pitch_px(centers, name)
    if not np.isfinite(pitch) or pitch <= 4.0:
        raise RuntimeError("fixed destination grid projected pitch is invalid")
    u, v = _slot_uv(name, topology)
    cell_quad = _project_normalized_points(
        quad,
        np.asarray(
            [
                [u - 0.05, v - 0.05],
                [u + 0.05, v - 0.05],
                [u + 0.05, v + 0.05],
                [u - 0.05, v + 0.05],
            ],
            dtype=np.float32,
        ),
    )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    tube_fraction = _tube_color_fraction(
        hsv,
        (float(center[0]), float(center[1])),
        max(2, int(round(0.38 * pitch))),
        config["tube_hue_ranges"],
        int(config["tube_min_saturation"]),
    )
    # A neighbouring red tube can intrude into the annular sample even when
    # the requested cell is empty.  Require independent red evidence at the
    # projected cell centre so diagonal/adjacent tubes cannot occupy a slot
    # by spill-over alone.
    center_fraction = _tube_center_color_fraction(
        hsv,
        (float(center[0]), float(center[1])),
        max(2, int(round(0.18 * pitch))),
        config["tube_hue_ranges"],
        int(config["tube_min_saturation"]),
    )
    occupied = (
        tube_fraction >= float(
            config.get("destination_tube_ring_min_fraction", 0.35)
        )
        and center_fraction >= float(
            config.get("destination_tube_center_min_fraction", 0.65)
        )
    )
    return DestinationSlotObservation(
        center=(float(center[0]), float(center[1])),
        cell_quadrilateral=cell_quad.astype(np.float32),
        rack_quadrilateral=quad.astype(np.float32),
        occupied=bool(occupied),
        tube_color_fraction=float(tube_fraction),
        pitch_px=float(pitch),
        confidence=1.0,
        corner_count=4,
        inlier_count=4,
    )


def detect_square_rack_destination(
    image: np.ndarray,
    configured_quad: np.ndarray,
    config: Mapping[str, Any],
    slot: str,
    *,
    image_side: str,
) -> DestinationSlotObservation:
    """Locate one destination cell from the empty rack's 11x11 junction grid.

    Tube centres are unavailable in an empty destination rack. This detector
    finds the corners made by the pale square dividers, fits the full
    perspective 11x11 junction lattice, and projects the requested 10x10 cell
    centre. Red tube colour is measured independently at that centre so an
    occupied destination is rejected before placement motion.
    """
    if image_side not in ("left", "right"):
        raise ValueError(f"invalid destination rack image side: {image_side}")
    name = str(slot).upper()
    if len(name) < 2 or name[0] not in ROW_LABELS:
        raise ValueError(f"invalid destination slot: {slot}")
    try:
        column = int(name[1:])
    except ValueError as error:
        raise ValueError(f"invalid destination slot: {slot}") from error
    if not 1 <= column <= 10:
        raise ValueError(f"invalid destination slot: {slot}")

    if (image_side == "right"
            and config.get("destination_yellow_grid_enabled", False)):
        from .sparse_rack import fit_yellow_grid

        current_quad, evidence = fit_yellow_grid(image, config)
        diagnostics = config.get("_destination_grid_diagnostics")
        if diagnostics is not None:
            diagnostics["yellow_grid"] = evidence
        # Reuse only the projection/colour math after validating fresh image
        # evidence. No saved calibration supplies this quadrilateral.
        observation = detect_fixed_grid_destination(
            image, current_quad, config, slot, image_side=image_side,
        )
        return replace(
            observation, confidence=evidence["confidence"],
            corner_count=evidence["corner_count"],
            inlier_count=evidence["junction_support_count"],
        )

    quad = order_quadrilateral(np.asarray(configured_quad, np.float32))
    edge_lengths = [
        float(np.linalg.norm(quad[(index + 1) % 4] - quad[index]))
        for index in range(4)
    ]
    expected_spacing = float(np.median(edge_lengths) / 10.0)
    if not np.isfinite(expected_spacing) or expected_spacing <= 4.0:
        raise RuntimeError("configured destination rack scale is invalid")

    height, width = image.shape[:2]
    x_min, y_min = np.min(quad, axis=0)
    x_max, y_max = np.max(quad, axis=0)
    margin = float(config.get("destination_grid_search_margin_pitch", 3.5))
    x0 = max(0, int(np.floor(x_min - margin * expected_spacing)))
    x1 = min(width, int(np.ceil(x_max + margin * expected_spacing)))
    y0 = max(0, int(np.floor(y_min - margin * expected_spacing)))
    y1 = min(height, int(np.ceil(y_max + margin * expected_spacing)))
    if image_side == "left":
        x1 = min(x1, int(round(0.62 * width)))
    else:
        x0 = max(x0, int(round(0.38 * width)))
    if x1 - x0 < 8.0 * expected_spacing or y1 - y0 < 8.0 * expected_spacing:
        raise RuntimeError(
            "destination square-grid search region is too small"
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=int(config.get("destination_grid_max_corners", 400)),
        qualityLevel=float(
            config.get("destination_grid_corner_quality", 0.03)
        ),
        minDistance=max(
            3.0,
            float(
                config.get(
                    "destination_grid_corner_min_pitch_fraction",
                    0.28,
                )
            )
            * expected_spacing,
        ),
        mask=mask,
        blockSize=int(config.get("destination_grid_corner_block_size", 5)),
        useHarrisDetector=False,
    )
    points = (
        np.empty((0, 2), dtype=np.float32)
        if corners is None
        else corners.reshape(-1, 2).astype(np.float32)
    )
    fit_config = dict(config)
    fit_config.update(
        {
            "dense_grid_min_components": int(
                config.get("destination_grid_min_corners", 55)
            ),
            "dense_grid_min_unique_pairs": int(
                config.get("destination_grid_min_unique_pairs", 65)
            ),
            "dense_grid_min_ransac_inliers": int(
                config.get("destination_grid_min_ransac_inliers", 40)
            ),
            "dense_grid_min_axis_assignment_support": int(
                config.get("destination_grid_min_axis_support", 4)
            ),
            "dense_grid_min_observed_axes": int(
                config.get("destination_grid_min_observed_axes", 8)
            ),
        }
    )
    fitted = _fit_current_perspective_grid(
        points,
        expected_spacing,
        fit_config,
        lattice_size=11,
    )
    if fitted is None:
        raise RuntimeError(
            "current-view destination 10x10 square-grid registration failed: "
            f"corners={len(points)}"
        )
    fitted_quad, inlier_count, pair_count, median_error = fitted
    fitted_quad = _anchor_destination_grid_phase(
        image,
        fitted_quad,
        points,
        expected_spacing,
        image_side,
        config,
    )
    configured_center = np.mean(quad, axis=0)
    fitted_center = np.mean(fitted_quad, axis=0)
    center_shift = float(np.linalg.norm(fitted_center - configured_center))
    maximum_shift = float(
        config.get("destination_grid_center_shift_max_pitch", 4.5)
    ) * expected_spacing
    if center_shift > maximum_shift:
        raise RuntimeError(
            "destination square grid is too far from its configured image "
            f"side: shift={center_shift:.2f}px > {maximum_shift:.2f}px"
        )
    configured_area = abs(float(cv2.contourArea(quad)))
    fitted_area = abs(float(cv2.contourArea(fitted_quad)))
    area_ratio = fitted_area / max(configured_area, 1.0)
    if not 0.45 <= area_ratio <= 2.20:
        raise RuntimeError(
            f"destination square-grid area ratio is invalid: {area_ratio:.3f}"
        )

    topology = {
        "rows_increase_toward": str(config["rows_increase_toward"]),
        "columns_increase_toward": str(config["columns_increase_toward"]),
    }
    centers = project_grid_centers(fitted_quad, topology)
    center = np.asarray(centers[name], dtype=np.float64)
    pitch = semantic_slot_pitch_px(centers, name)
    u, v = _slot_uv(name, topology)
    cell_quad = _project_normalized_points(
        fitted_quad,
        np.asarray(
            [
                [u - 0.05, v - 0.05],
                [u + 0.05, v - 0.05],
                [u + 0.05, v + 0.05],
                [u - 0.05, v + 0.05],
            ],
            dtype=np.float32,
        ),
    )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    tube_fraction = _tube_color_fraction(
        hsv,
        (float(center[0]), float(center[1])),
        max(2, int(round(0.38 * pitch))),
        config["tube_hue_ranges"],
        int(config["tube_min_saturation"]),
    )
    center_fraction = _tube_center_color_fraction(
        hsv,
        (float(center[0]), float(center[1])),
        max(2, int(round(0.18 * pitch))),
        config["tube_hue_ranges"],
        int(config["tube_min_saturation"]),
    )
    occupied = (
        tube_fraction >= float(
            config.get("destination_tube_ring_min_fraction", 0.35)
        )
        and center_fraction >= float(
            config.get("destination_tube_center_min_fraction", 0.65)
        )
    )
    support_score = min(
        inlier_count
        / max(
            float(config.get("destination_grid_min_ransac_inliers", 40)),
            1.0,
        ),
        1.0,
    )
    pair_score = min(pair_count / 90.0, 1.0)
    error_score = float(np.exp(-median_error / max(0.20 * pitch, 1.0)))
    confidence = float(
        np.clip(
            0.45 * support_score + 0.30 * pair_score + 0.25 * error_score,
            0,
            1,
        )
    )
    minimum_confidence = float(
        config.get("destination_grid_min_confidence", 0.65)
    )
    if confidence < minimum_confidence:
        raise RuntimeError(
            "destination square-grid confidence is too low: "
            f"{confidence:.3f} < {minimum_confidence:.3f}"
        )
    return DestinationSlotObservation(
        center=(float(center[0]), float(center[1])),
        cell_quadrilateral=cell_quad.astype(np.float32),
        rack_quadrilateral=fitted_quad.astype(np.float32),
        occupied=bool(occupied),
        tube_color_fraction=float(tube_fraction),
        pitch_px=float(pitch),
        confidence=confidence,
        corner_count=int(len(points)),
        inlier_count=int(inlier_count),
    )


def _anchor_destination_grid_phase(
    image: np.ndarray,
    fitted_quad: np.ndarray,
    detected_junctions: np.ndarray,
    expected_spacing: float,
    image_side: str,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Resolve whole-cell phase using achromatic grid evidence.

    The perspective fit can slip by one complete row or column when an outer
    divider is weak.  Test nearby integer phases against all 121 detected
    junctions and the image support along all 22 divider lines.  This uses
    luminance geometry only and makes no assumption about rack-frame colour.
    """
    del image_side
    fitted = order_quadrilateral(np.asarray(fitted_quad, dtype=np.float32))
    junctions = np.asarray(detected_junctions, dtype=np.float32).reshape(-1, 2)
    if len(junctions) == 0:
        return fitted

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(
        gray,
        int(config.get("destination_phase_canny_low", 30)),
        int(config.get("destination_phase_canny_high", 100)),
    )
    edge_distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    height, width = gray.shape
    horizontal_step = 0.05 * (
        (fitted[1] - fitted[0]) + (fitted[2] - fitted[3])
    )
    vertical_step = 0.05 * (
        (fitted[3] - fitted[0]) + (fitted[2] - fitted[1])
    )

    nodes_normalized = np.asarray(
        [
            [column / 10.0, row / 10.0]
            for row in range(11)
            for column in range(11)
        ],
        dtype=np.float32,
    )
    line_sample_count = int(
        config.get("destination_phase_line_samples", 81)
    )
    line_axis = np.linspace(0.0, 1.0, line_sample_count)
    line_samples = []
    for index in range(11):
        coordinate = index / 10.0
        line_samples.extend(
            np.column_stack(
                (line_axis, np.full(line_sample_count, coordinate))
            )
        )
        line_samples.extend(
            np.column_stack(
                (np.full(line_sample_count, coordinate), line_axis)
            )
        )
    line_samples_normalized = np.asarray(line_samples, dtype=np.float32)

    match_radius = float(
        config.get("destination_phase_junction_match_pitch_fraction", 0.36)
    ) * expected_spacing
    edge_scale = max(
        1.0,
        float(
            config.get("destination_phase_edge_distance_pitch_fraction", 0.18)
        )
        * expected_spacing,
    )
    edge_weight = float(config.get("destination_phase_edge_weight", 50.0))
    shift_penalty = float(
        config.get("destination_phase_shift_penalty", 0.20)
    )
    maximum_shift = int(config.get("destination_phase_max_shift_cells", 2))
    maximum_column_shift = int(
        config.get("destination_phase_max_column_shift_cells", maximum_shift)
    )
    maximum_row_shift = int(
        config.get("destination_phase_max_row_shift_cells", maximum_shift)
    )
    if maximum_column_shift < 0 or maximum_row_shift < 0:
        raise ValueError("destination phase shift limits must be non-negative")

    candidates = []
    for column_shift in range(
        -maximum_column_shift, maximum_column_shift + 1
    ):
        for row_shift in range(-maximum_row_shift, maximum_row_shift + 1):
            candidate = (
                fitted
                + column_shift * horizontal_step
                + row_shift * vertical_step
            )
            nodes = _project_normalized_points(candidate, nodes_normalized)
            distances = np.linalg.norm(
                nodes[:, None, :] - junctions[None, :, :],
                axis=2,
            )
            junction_score = float(
                np.count_nonzero(np.min(distances, axis=1) <= match_radius)
            )

            samples = _project_normalized_points(
                candidate,
                line_samples_normalized,
            )
            sample_x = np.rint(samples[:, 0]).astype(int)
            sample_y = np.rint(samples[:, 1]).astype(int)
            valid = (
                (sample_x >= 0)
                & (sample_x < width)
                & (sample_y >= 0)
                & (sample_y < height)
            )
            if np.any(valid):
                line_score = float(
                    np.mean(
                        np.exp(
                            -edge_distance[sample_y[valid], sample_x[valid]]
                            / edge_scale
                        )
                    )
                )
            else:
                line_score = 0.0
            score = junction_score + edge_weight * line_score - shift_penalty * (
                abs(column_shift) + abs(row_shift)
            )
            candidates.append((score, column_shift, row_shift, candidate))
    _, _, _, anchored = max(candidates, key=lambda item: item[0])
    return order_quadrilateral(anchored.astype(np.float32))


def _cluster_weighted_axis_positions(
    values: Sequence[tuple[float, float]],
    tolerance_px: float,
) -> list[tuple[float, float, int]]:
    """Cluster duplicate Hough edges into physical divider positions."""
    clusters: list[list[float]] = []
    for position, weight in sorted(values):
        if not clusters or position - clusters[-1][0] > float(tolerance_px):
            clusters.append([float(position), float(weight), 1.0])
            continue
        center, total_weight, count = clusters[-1]
        combined = total_weight + float(weight)
        clusters[-1] = [
            (center * total_weight + float(position) * float(weight))
            / combined,
            combined,
            count + 1.0,
        ]
    return [
        (float(center), float(weight), int(count))
        for center, weight, count in clusters
    ]


def _estimate_repeated_grid_pitch(
    clusters: Sequence[tuple[float, float, int]],
    minimum_pitch: float,
    maximum_pitch: float,
    residual_fraction: float = 0.16,
) -> float | None:
    """Fit one repeated divider pitch despite missing and duplicate edges.

    Adjacent Hough clusters are not reliable near the held tube: a thick wall
    can contribute two close edges and an occluded wall can create a gap of
    two or more cells.  This small one-dimensional RANSAC scores pitch
    hypotheses from all pairwise separations and therefore uses the visible
    neighbouring lattice instead of depending on the two local walls.
    """
    raw_positions = sorted(float(value[0]) for value in clusters)
    # Hough commonly returns the two illuminated edges of one thick plastic
    # divider.  Collapse only gaps much smaller than a legal cell so those
    # duplicate edges cannot masquerade as a slightly larger lattice pitch.
    collapsed: list[list[float]] = []
    duplicate_gap = 0.5 * float(minimum_pitch)
    for position in raw_positions:
        if (
            not collapsed
            or position - float(np.mean(collapsed[-1])) > duplicate_gap
        ):
            collapsed.append([position])
        else:
            collapsed[-1].append(position)
    positions = np.asarray(
        [float(np.mean(group)) for group in collapsed],
        dtype=np.float64,
    )
    if positions.size < 3:
        return None
    adjacent = [
        float(value)
        for value in np.diff(positions)
        if minimum_pitch < float(value) < maximum_pitch
    ]
    adjacent_groups: list[list[float]] = []
    for value in sorted(adjacent):
        matching = next(
            (
                group
                for group in adjacent_groups
                if abs(value - float(np.median(group)))
                <= 0.20 * max(value, float(np.median(group)))
            ),
            None,
        )
        if matching is None:
            adjacent_groups.append([value])
        else:
            matching.append(value)
    repeated_adjacent = [
        group for group in adjacent_groups if len(group) >= 2
    ]
    if repeated_adjacent:
        strongest = max(
            repeated_adjacent,
            key=lambda group: (len(group), float(np.median(group))),
        )
        return float(np.median(strongest))
    candidates: list[float] = []
    for first_index in range(positions.size - 1):
        for second_index in range(first_index + 1, positions.size):
            separation = float(
                positions[second_index] - positions[first_index]
            )
            if separation <= 0.0:
                continue
            maximum_multiple = max(
                1,
                int(np.floor(separation / minimum_pitch)),
            )
            for multiple in range(1, maximum_multiple + 1):
                candidate = separation / multiple
                if minimum_pitch < candidate < maximum_pitch:
                    candidates.append(candidate)
    if not candidates:
        return None

    best: tuple[int, float, float] | None = None
    for candidate in candidates:
        tolerance = max(3.0, float(residual_fraction) * candidate)
        for anchor in positions:
            multiples = np.rint((positions - anchor) / candidate)
            residuals = np.abs(positions - (anchor + multiples * candidate))
            separated = np.abs(multiples) >= 1.0
            inliers = (residuals <= tolerance) & (
                separated | (np.abs(positions - anchor) <= tolerance)
            )
            count = int(np.count_nonzero(inliers))
            if count < 3:
                continue
            mean_residual = float(np.mean(residuals[inliers]))
            score = (count, -mean_residual, candidate)
            if best is None or score > best:
                best = score
    if best is None:
        return None
    return float(best[2])


@dataclass(frozen=True)
class _PlacementGridEvidence:
    """Tube axis and weighted divider evidence from one stopped frame."""

    tube_axis: tuple[float, float]
    vertical: tuple[tuple[float, float], ...]
    horizontal: tuple[tuple[float, float], ...]
    line_count: int
    width: int
    height: int


@dataclass(frozen=True)
class _PeriodicAxisFit:
    """One robust one-dimensional periodic divider lattice."""

    offset_px: float
    pitch_px: float
    residual_px: float
    inlier_count: int
    divider_positions: tuple[float, ...]


def _extract_placement_grid_evidence(
    image: np.ndarray,
    config: Mapping[str, Any],
) -> _PlacementGridEvidence:
    """Extract tube-relative Hough line evidence without choosing a cell."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("placement-servo image must be one BGR frame")
    height, width = image.shape[:2]
    scale = float(min(height, width))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = np.zeros((height, width), dtype=np.uint8)
    for lower, upper in config["tube_hue_ranges"]:
        red[
            (hsv[..., 0] >= int(lower))
            & (hsv[..., 0] <= int(upper))
            & (hsv[..., 1] >= int(config["tube_min_saturation"]))
        ] = 255
    red = cv2.morphologyEx(
        red,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), np.uint8),
        iterations=1,
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(red)
    minimum_tube_area = max(
        20,
        int(
            float(config.get("placement_tube_area_min_fraction", 0.002))
            * height
            * width
        ),
    )
    maximum_tube_area = int(
        float(config.get("placement_tube_area_max_fraction", 0.12))
        * height
        * width
    )
    minimum_tube_x = float(
        config.get("placement_tube_center_min_x_fraction", 0.30)
    ) * width
    maximum_tube_x = float(
        config.get("placement_tube_center_max_x_fraction", 0.70)
    ) * width
    minimum_tube_y = float(
        config.get("placement_tube_center_min_y_fraction", 0.35)
    ) * height
    expected_tube_center = np.asarray(
        [
            float(config.get("placement_tube_expected_x_fraction", 0.50))
            * width,
            float(config.get("placement_tube_expected_y_fraction", 0.72))
            * height,
        ],
        dtype=np.float64,
    )
    candidates = [
        index
        for index in range(1, count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= minimum_tube_area
        and int(stats[index, cv2.CC_STAT_AREA]) <= maximum_tube_area
        and minimum_tube_x <= float(centroids[index, 0]) <= maximum_tube_x
        and float(centroids[index, 1]) >= minimum_tube_y
    ]
    if not candidates:
        raise RuntimeError(
            "held red tube axis was not found in the close view"
        )
    tube_label = min(
        candidates,
        key=lambda index: float(
            np.linalg.norm(
                (
                    np.asarray(centroids[index], dtype=np.float64)
                    - expected_tube_center
                )
                / np.asarray([width, height], dtype=np.float64)
            )
        ),
    )
    tube_axis = np.asarray(centroids[tube_label], dtype=np.float64)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (5, 5), 1.0),
        int(config.get("placement_grid_canny_low", 30)),
        int(config.get("placement_grid_canny_high", 100)),
    )
    occlusion = cv2.dilate(
        np.where(labels == tube_label, 255, 0).astype(np.uint8),
        np.ones((21, 21), np.uint8),
        iterations=1,
    )
    edges[occlusion > 0] = 0
    lines = cv2.HoughLinesP(
        edges,
        1.0,
        np.pi / 360.0,
        threshold=max(
            20,
            int(
                float(config.get("placement_grid_hough_threshold", 0.04))
                * scale
            ),
        ),
        minLineLength=max(
            24,
            int(
                float(config.get("placement_grid_min_line_fraction", 0.055))
                * scale
            ),
        ),
        maxLineGap=max(
            10,
            int(
                float(config.get("placement_grid_max_gap_fraction", 0.025))
                * scale
            ),
        ),
    )
    if lines is None:
        raise RuntimeError(
            "close-view placement grid produced no line segments"
        )

    vertical: list[tuple[float, float]] = []
    horizontal: list[tuple[float, float]] = []
    slope_ratio = float(config.get("placement_grid_axis_slope_ratio", 2.2))
    for x1, y1, x2, y2 in lines[:, 0]:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        samples = np.linspace(0.1, 0.9, 20)
        sample_x = np.clip(
            np.rint(x1 + samples * dx).astype(int),
            0,
            width - 1,
        )
        sample_y = np.clip(
            np.rint(y1 + samples * dy).astype(int),
            0,
            height - 1,
        )
        if float(np.median(gray[sample_y, sample_x])) < float(
            config.get("placement_grid_line_minimum_value", 82)
        ):
            continue
        if float(np.median(hsv[sample_y, sample_x, 1])) > float(
            config.get("placement_grid_line_maximum_saturation", 100)
        ):
            continue
        if abs(dy) >= slope_ratio * max(abs(dx), 1.0):
            projected_x = float(x1 + (tube_axis[1] - y1) * dx / dy)
            distance = (
                0.0
                if min(y1, y2) <= tube_axis[1] <= max(y1, y2)
                else min(abs(tube_axis[1] - y1), abs(tube_axis[1] - y2))
            )
            if distance <= 0.38 * height:
                vertical.append(
                    (projected_x, length / (1.0 + 0.01 * distance))
                )
        if abs(dx) >= slope_ratio * max(abs(dy), 1.0):
            projected_y = float(y1 + (tube_axis[0] - x1) * dy / dx)
            distance = (
                0.0
                if min(x1, x2) <= tube_axis[0] <= max(x1, x2)
                else min(abs(tube_axis[0] - x1), abs(tube_axis[0] - x2))
            )
            if distance <= 0.48 * width:
                horizontal.append(
                    (projected_y, length / (1.0 + 0.01 * distance))
                )
    if not vertical or not horizontal:
        raise RuntimeError(
            "close-view placement grid did not retain both line families"
        )
    return _PlacementGridEvidence(
        tube_axis=(float(tube_axis[0]), float(tube_axis[1])),
        vertical=tuple(vertical),
        horizontal=tuple(horizontal),
        line_count=int(len(lines)),
        width=int(width),
        height=int(height),
    )


def _collapse_axis_clusters(
    clusters: Sequence[tuple[float, float, int]],
    duplicate_gap_px: float,
) -> list[tuple[float, float, int]]:
    """Merge the two illuminated edges belonging to one plastic divider."""
    collapsed: list[list[float]] = []
    for position, weight, count in sorted(clusters):
        if (
            not collapsed
            or position - collapsed[-1][0] > float(duplicate_gap_px)
        ):
            collapsed.append([float(position), float(weight), float(count)])
            continue
        center, total_weight, total_count = collapsed[-1]
        combined = total_weight + float(weight)
        collapsed[-1] = [
            (center * total_weight + float(position) * float(weight))
            / combined,
            combined,
            total_count + float(count),
        ]
    return [
        (float(position), float(weight), int(round(count)))
        for position, weight, count in collapsed
    ]


def _fit_periodic_grid_axis(
    clusters: Sequence[tuple[float, float, int]],
    minimum_pitch: float,
    maximum_pitch: float,
    expected_pitch: float | None,
    pitch_tolerance: float,
    residual_fraction: float,
    minimum_dividers: int,
    anchor_px: float | None = None,
) -> _PeriodicAxisFit:
    """Robustly fit divider position = offset + integer * pitch."""
    if expected_pitch is not None:
        expected_pitch = float(expected_pitch)
        minimum_pitch = max(
            minimum_pitch,
            expected_pitch * (1.0 - float(pitch_tolerance)),
        )
        maximum_pitch = min(
            maximum_pitch,
            expected_pitch * (1.0 + float(pitch_tolerance)),
        )
    if not 0.0 < minimum_pitch < maximum_pitch:
        raise RuntimeError("configured placement grid pitch interval is empty")
    duplicate_gap = float(
        min(
            0.40 * minimum_pitch,
            0.32 * (expected_pitch or maximum_pitch),
        )
    )
    compact = _collapse_axis_clusters(clusters, duplicate_gap)
    if len(compact) < int(minimum_dividers):
        raise RuntimeError(
            "periodic placement grid retained too few unique dividers: "
            f"{len(compact)} < {int(minimum_dividers)}"
        )
    positions = np.asarray([value[0] for value in compact], dtype=np.float64)
    weights = np.asarray([value[1] for value in compact], dtype=np.float64)
    weights = np.maximum(weights, np.finfo(np.float64).eps)
    candidates: list[float] = []
    if expected_pitch is not None:
        candidates.append(expected_pitch)
    estimated = _estimate_repeated_grid_pitch(
        compact,
        minimum_pitch,
        maximum_pitch,
        residual_fraction,
    )
    if estimated is not None:
        candidates.append(float(estimated))
    for first_index in range(len(positions) - 1):
        for second_index in range(first_index + 1, len(positions)):
            separation = float(
                positions[second_index] - positions[first_index]
            )
            if separation <= 0.0:
                continue
            for multiple in range(1, 11):
                candidate = separation / float(multiple)
                if minimum_pitch <= candidate <= maximum_pitch:
                    candidates.append(candidate)
    if not candidates:
        raise RuntimeError(
            "periodic placement grid produced no pitch hypothesis"
        )

    pitch_prior = expected_pitch
    if pitch_prior is None and estimated is not None:
        pitch_prior = float(estimated)
    best = None
    for candidate in candidates:
        tolerance = max(2.5, float(residual_fraction) * candidate)
        for anchor in positions:
            indices = np.rint((positions - anchor) / candidate)
            predicted = anchor + indices * candidate
            residuals = np.abs(positions - predicted)
            inliers = residuals <= tolerance
            if len(np.unique(indices[inliers])) < int(minimum_dividers):
                continue
            matrix = np.column_stack(
                [indices[inliers], np.ones(int(np.count_nonzero(inliers)))]
            )
            root_weight = np.sqrt(weights[inliers])
            solution, *_ = np.linalg.lstsq(
                matrix * root_weight[:, None],
                positions[inliers] * root_weight,
                rcond=None,
            )
            pitch = float(solution[0])
            offset = float(solution[1])
            if not minimum_pitch <= pitch <= maximum_pitch:
                continue
            indices = np.rint((positions - offset) / pitch)
            residuals = np.abs(positions - (offset + indices * pitch))
            inliers = residuals <= max(2.5, residual_fraction * pitch)
            unique_count = len(np.unique(indices[inliers]))
            if unique_count < int(minimum_dividers):
                continue
            residual = float(
                np.sqrt(
                    np.average(
                        np.square(residuals[inliers]),
                        weights=weights[inliers],
                    )
                )
            )
            index_span = float(np.ptp(indices[inliers]))
            prior_error = (
                0.0
                if pitch_prior is None
                else abs(pitch - pitch_prior) / pitch_prior
            )
            anchor_error = 0.0
            if anchor_px is not None:
                _, upper = _periodic_cell_bounds(
                    _PeriodicAxisFit(
                        offset_px=offset,
                        pitch_px=pitch,
                        residual_px=residual,
                        inlier_count=int(np.count_nonzero(inliers)),
                        divider_positions=(),
                    ),
                    anchor_px,
                )
                cell_center = upper - 0.5 * pitch
                anchor_error = abs(cell_center - anchor_px) / pitch
            prior_weight = 2.0 if expected_pitch is not None else 1.0
            anchor_prior_cost = anchor_error + prior_weight * prior_error
            score = (
                -anchor_prior_cost,
                unique_count,
                -residual,
                index_span,
            )
            if best is None or score > best[0]:
                best = (
                    score,
                    offset,
                    pitch,
                    residual,
                    inliers.copy(),
                )
    if best is None:
        raise RuntimeError(
            "periodic placement grid fit found no valid lattice"
        )
    _, offset, pitch, residual, inliers = best
    return _PeriodicAxisFit(
        offset_px=float(offset),
        pitch_px=float(pitch),
        residual_px=float(residual),
        inlier_count=int(np.count_nonzero(inliers)),
        divider_positions=tuple(float(value) for value in positions[inliers]),
    )


def _periodic_cell_bounds(
    model: _PeriodicAxisFit,
    anchor_px: float,
) -> tuple[float, float]:
    """Return the fixed lattice cell whose center is nearest the anchor."""
    index = int(
        np.rint(
            (float(anchor_px) - model.offset_px) / model.pitch_px - 0.5
        )
    )
    lower = model.offset_px + index * model.pitch_px
    return float(lower), float(lower + model.pitch_px)


def _axis_frame_support(
    model: _PeriodicAxisFit,
    evidence: Sequence[_PlacementGridEvidence],
    attribute: str,
    minimum_lines: int,
    residual_fraction: float,
) -> int:
    """Count frames independently supporting one already-fitted lattice."""
    tolerance = max(3.0, residual_fraction * model.pitch_px)
    supported = 0
    for item in evidence:
        positions = np.asarray(
            [value[0] for value in getattr(item, attribute)],
            dtype=np.float64,
        )
        indices = np.rint((positions - model.offset_px) / model.pitch_px)
        residuals = np.abs(
            positions - (model.offset_px + indices * model.pitch_px)
        )
        if len(np.unique(indices[residuals <= tolerance])) >= minimum_lines:
            supported += 1
    return supported


def _fit_partial_destination_slot(
    evidence: Sequence[_PlacementGridEvidence],
    config: Mapping[str, Any],
    reference_observation: PlacementServoObservation | None = None,
    minimum_frame_support: int = 1,
    target_anchor_px: Sequence[float] | None = None,
) -> PlacementServoObservation:
    """Fuse line evidence and fit one identity-locked periodic grid cell."""
    if not evidence:
        raise RuntimeError("placement grid received no valid frame evidence")
    width = evidence[0].width
    height = evidence[0].height
    if any(item.width != width or item.height != height for item in evidence):
        raise RuntimeError(
            "placement grid evidence has inconsistent image sizes"
        )
    tube_axis = np.median(
        np.asarray([item.tube_axis for item in evidence], dtype=np.float64),
        axis=0,
    )
    configured_offset = config.get("placement_grid_expected_slot_offset_px")
    if target_anchor_px is not None:
        target_anchor = np.asarray(target_anchor_px, dtype=np.float64)
        if target_anchor.shape != (2,) or not np.isfinite(target_anchor).all():
            raise RuntimeError(
                "placement target anchor must contain two finite values"
            )
    elif reference_observation is not None:
        target_anchor = np.asarray(
            reference_observation.slot_center,
            dtype=np.float64,
        )
    elif configured_offset is not None:
        configured_offset = np.asarray(configured_offset, dtype=np.float64)
        if configured_offset.shape != (2,) or not np.isfinite(
            configured_offset
        ).all():
            raise RuntimeError(
                "placement_grid_expected_slot_offset_px must contain "
                "two finite values"
            )
        target_anchor = tube_axis + configured_offset
    else:
        target_anchor = None

    def fused_values(attribute: str) -> list[tuple[float, float]]:
        result = []
        for item in evidence:
            values = getattr(item, attribute)
            total = max(sum(value[1] for value in values), 1.0)
            result.extend(
                (float(position), float(weight) / total)
                for position, weight in values
            )
        return result

    scale = float(min(height, width))
    cluster_tolerance = max(
        4.0,
        float(config.get("placement_grid_cluster_fraction", 0.018)) * scale,
    )
    vertical_clusters = _cluster_weighted_axis_positions(
        fused_values("vertical"),
        cluster_tolerance,
    )
    horizontal_clusters = _cluster_weighted_axis_positions(
        fused_values("horizontal"),
        cluster_tolerance,
    )
    pitch_tolerance = float(
        config.get("placement_grid_expected_pitch_relative_tolerance", 0.20)
    )
    residual_fraction = float(
        config.get("placement_grid_lattice_residual_fraction", 0.16)
    )
    horizontal_model = _fit_periodic_grid_axis(
        vertical_clusters,
        float(config.get("placement_grid_cell_pitch_min_width_fraction", 0.04))
        * width,
        float(config.get("placement_grid_cell_pitch_max_width_fraction", 0.42))
        * width,
        config.get("placement_grid_expected_horizontal_pitch_px"),
        pitch_tolerance,
        residual_fraction,
        int(config.get("placement_grid_minimum_vertical_dividers", 3)),
        None if target_anchor is None else float(target_anchor[0]),
    )
    vertical_model = _fit_periodic_grid_axis(
        horizontal_clusters,
        float(
            config.get(
                "placement_grid_cell_pitch_min_height_fraction",
                0.04,
            )
        )
        * height,
        float(
            config.get(
                "placement_grid_cell_pitch_max_height_fraction",
                0.30,
            )
        )
        * height,
        config.get("placement_grid_expected_vertical_pitch_px"),
        pitch_tolerance,
        residual_fraction,
        int(config.get("placement_grid_minimum_horizontal_dividers", 3)),
        None if target_anchor is None else float(target_anchor[1]),
    )
    required = int(minimum_frame_support)
    vertical_support = _axis_frame_support(
        horizontal_model,
        evidence,
        "vertical",
        2,
        residual_fraction,
    )
    horizontal_support = _axis_frame_support(
        vertical_model,
        evidence,
        "horizontal",
        2,
        residual_fraction,
    )
    if vertical_support < required or horizontal_support < required:
        raise RuntimeError(
            "multi-frame periodic grid support is insufficient: "
            f"vertical={vertical_support} horizontal={horizontal_support} "
            f"required={required}"
        )

    if reference_observation is not None:
        anchor = target_anchor
        left, right = _periodic_cell_bounds(horizontal_model, anchor[0])
        top, bottom = _periodic_cell_bounds(vertical_model, anchor[1])
    elif configured_offset is not None:
        anchor = target_anchor
        left, right = _periodic_cell_bounds(horizontal_model, anchor[0])
        top, bottom = _periodic_cell_bounds(vertical_model, anchor[1])
    else:
        left, right = _periodic_cell_bounds(horizontal_model, tube_axis[0])
        minimum_top_distance = float(
            config.get("placement_grid_top_min_distance_fraction", 0.02)
        ) * height
        top_index = int(
            np.floor(
                (
                    tube_axis[1]
                    - minimum_top_distance
                    - vertical_model.offset_px
                )
                / vertical_model.pitch_px
            )
        )
        top = float(
            vertical_model.offset_px + top_index * vertical_model.pitch_px
        )
        bottom = float(top + vertical_model.pitch_px)
    slot_center = np.asarray(
        [0.5 * (left + right), 0.5 * (top + bottom)],
        dtype=np.float64,
    )
    minimum_pitch = min(
        horizontal_model.pitch_px,
        vertical_model.pitch_px,
    )
    center_error_fraction = float(
        np.linalg.norm(slot_center - tube_axis) / max(minimum_pitch, 1.0)
    )
    maximum_fraction = float(
        config.get("placement_grid_center_error_max_pitch_fraction", 0.65)
    )
    if center_error_fraction > maximum_fraction:
        raise RuntimeError(
            "periodic destination cell is outside the identity-safe gate: "
            f"error_fraction={center_error_fraction:.3f} > "
            f"{maximum_fraction:.3f}"
        )
    inference_tolerance = max(
        3.0,
        residual_fraction * horizontal_model.pitch_px,
    )

    def directly_visible(boundary: float) -> bool:
        return any(
            abs(position - boundary) <= inference_tolerance
            for position in horizontal_model.divider_positions
        )

    support_score = min(
        vertical_support / max(required, 1),
        horizontal_support / max(required, 1),
        1.0,
    )
    residual_score = max(
        0.0,
        1.0
        - max(horizontal_model.residual_px, vertical_model.residual_px)
        / max(0.20 * minimum_pitch, 1.0),
    )
    geometry_score = max(0.0, 1.0 - center_error_fraction / maximum_fraction)
    confidence = float(
        np.clip(
            0.40 * support_score
            + 0.35 * residual_score
            + 0.25 * geometry_score,
            0.0,
            1.0,
        )
    )
    minimum_confidence = float(
        config.get("placement_grid_min_confidence", 0.35)
    )
    if confidence < minimum_confidence:
        raise RuntimeError(
            "periodic placement grid confidence is too low: "
            f"{confidence:.3f} < {minimum_confidence:.3f}"
        )
    return PlacementServoObservation(
        slot_center=(float(slot_center[0]), float(slot_center[1])),
        tube_axis_center=(float(tube_axis[0]), float(tube_axis[1])),
        left_boundary_x=left,
        right_boundary_x=right,
        top_boundary_y=top,
        inferred_bottom_y=bottom,
        horizontal_pitch_px=horizontal_model.pitch_px,
        vertical_pitch_px=vertical_model.pitch_px,
        confidence=confidence,
        line_count=int(
            round(np.median([item.line_count for item in evidence]))
        ),
        left_boundary_inferred=not directly_visible(left),
        right_boundary_inferred=not directly_visible(right),
    )


def detect_partial_destination_slot_multiframe(
    images: Sequence[np.ndarray],
    config: Mapping[str, Any],
    reference_observation: PlacementServoObservation | None = None,
    minimum_valid_frames: int = 3,
    target_anchor_px: Sequence[float] | None = None,
) -> PlacementServoObservation:
    """Fuse Hough evidence across frames before selecting a locked cell."""
    required = max(1, int(minimum_valid_frames))
    evidence = []
    errors = []
    for image in images:
        try:
            evidence.append(_extract_placement_grid_evidence(image, config))
        except Exception as error:
            errors.append(str(error))
    if len(evidence) < required:
        detail = errors[-1] if errors else "no valid frame evidence"
        raise RuntimeError(
            "multi-frame placement evidence is insufficient: "
            f"valid={len(evidence)} required={required}; {detail}"
        )
    return _fit_partial_destination_slot(
        evidence,
        config,
        reference_observation,
        required,
        target_anchor_px,
    )


def detect_partial_destination_slot(
    image: np.ndarray,
    config: Mapping[str, Any],
) -> PlacementServoObservation:
    """Fit one frame through the same global periodic-grid implementation."""
    evidence = _extract_placement_grid_evidence(image, config)
    return _fit_partial_destination_slot([evidence], config)


def _quad_overlap(first: np.ndarray, second: np.ndarray) -> float:
    area_first = abs(float(cv2.contourArea(first)))
    area_second = abs(float(cv2.contourArea(second)))
    intersection, _ = cv2.intersectConvexConvex(first, second)
    return float(intersection) / max(min(area_first, area_second), 1.0)


def find_box_quadrilaterals(
    image: np.ndarray,
    min_area_fraction: float,
    max_area_fraction: float,
) -> list[np.ndarray]:
    """Find the best similarly sized, horizontally separated rack pair."""
    height, width = image.shape[:2]
    image_area = float(height * width)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (7, 7), 0), 35, 110)
    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), np.uint8),
        iterations=2,
    )
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = abs(float(cv2.contourArea(contour)))
        fraction = area / image_area
        if not min_area_fraction <= fraction <= max_area_fraction:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        quad = order_quadrilateral(polygon.reshape(4, 2))
        rectangularity = area / max(float(cv2.contourArea(cv2.convexHull(contour))), 1.0)
        candidates.append((area * rectangularity, quad))
    candidates.sort(key=lambda item: item[0], reverse=True)
    best = None
    for index, (first_score, first) in enumerate(candidates[:30]):
        first_area = abs(float(cv2.contourArea(first)))
        first_center = first.mean(axis=0)
        first_width = np.linalg.norm(first[1] - first[0])
        first_height = np.linalg.norm(first[3] - first[0])
        for second_score, second in candidates[index + 1:30]:
            if _quad_overlap(first, second) > 0.20:
                continue
            second_area = abs(float(cv2.contourArea(second)))
            area_ratio = min(first_area, second_area) / max(first_area, second_area)
            if area_ratio < 0.40:
                continue
            second_center = second.mean(axis=0)
            second_width = np.linalg.norm(second[1] - second[0])
            second_height = np.linalg.norm(second[3] - second[0])
            mean_width = 0.5 * (first_width + second_width)
            mean_height = 0.5 * (first_height + second_height)
            if abs(float(first_center[0] - second_center[0])) < 0.55 * mean_width:
                continue
            if abs(float(first_center[1] - second_center[1])) > 0.80 * mean_height:
                continue
            score = (first_score + second_score) * (0.5 + area_ratio)
            if best is None or score > best[0]:
                best = (score, first, second)
    if best is None:
        raise RuntimeError(
            f"expected two rack quadrilaterals, found {len(candidates)} candidates"
        )
    return [best[1], best[2]]


def _median_neighbour_spacing(centers: Mapping[str, tuple[float, float]]) -> float:
    distances = []
    for row in ROW_LABELS:
        for column in range(1, 10):
            first = np.asarray(centers[f"{row}{column}"])
            second = np.asarray(centers[f"{row}{column + 1}"])
            distances.append(float(np.linalg.norm(second - first)))
    for row_index in range(9):
        for column in range(1, 11):
            first = np.asarray(centers[f"{ROW_LABELS[row_index]}{column}"])
            second = np.asarray(centers[f"{ROW_LABELS[row_index + 1]}{column}"])
            distances.append(float(np.linalg.norm(second - first)))
    return float(np.median(distances))


def semantic_slot_pitch_px(
    centers: Mapping[str, tuple[float, float] | np.ndarray],
    slot: str,
) -> float:
    """Return the local image pitch around one semantic rack slot."""
    if slot not in centers or slot[0] not in ROW_LABELS:
        raise ValueError(f"invalid semantic slot {slot}")
    row_index = ROW_LABELS.index(slot[0])
    column = int(slot[1:])
    neighbours = []
    if column > 1:
        neighbours.append(f"{slot[0]}{column - 1}")
    if column < 10:
        neighbours.append(f"{slot[0]}{column + 1}")
    if row_index > 0:
        neighbours.append(f"{ROW_LABELS[row_index - 1]}{column}")
    if row_index < len(ROW_LABELS) - 1:
        neighbours.append(f"{ROW_LABELS[row_index + 1]}{column}")
    origin = np.asarray(centers[slot], dtype=np.float64)
    distances = [
        float(np.linalg.norm(np.asarray(centers[name], dtype=np.float64) - origin))
        for name in neighbours
        if name in centers
    ]
    if not distances:
        raise RuntimeError(f"semantic slot {slot} has no lattice neighbours")
    pitch = float(np.median(distances))
    if not np.isfinite(pitch) or pitch <= 1.0:
        raise RuntimeError(f"invalid local pitch for semantic slot {slot}: {pitch}")
    return pitch


def validate_semantic_slot_identity(
    projected: Mapping[str, tuple[float, float] | np.ndarray],
    registered: Mapping[str, tuple[float, float] | np.ndarray],
    confidence: Mapping[str, float],
    required_slot: str,
    maximum_shift_pitch_fraction: float,
    minimum_margin_pitch_fraction: float,
    minimum_confidence: float,
) -> tuple[float, float, float]:
    """Verify that one refined rim still belongs to its semantic rack slot.

    Tube appearance alone cannot distinguish adjacent slots. The registered
    centre therefore has to remain inside the Voronoi region of the requested
    projected slot, with an explicit margin from every other semantic slot.
    This turns an E2/E3 midpoint into a rejected ambiguity instead of silently
    selecting whichever rim has the stronger local contrast.

    Returns the lattice pitch, target shift, and nearest-slot margin in pixels.
    """
    if required_slot not in projected or required_slot not in registered:
        raise RuntimeError(
            f"requested slot {required_slot} is absent from the rack lattice"
        )
    target_confidence = float(confidence.get(required_slot, 0.0))
    if target_confidence < float(minimum_confidence):
        raise RuntimeError(
            f"semantic slot {required_slot} has insufficient registration "
            f"confidence: {target_confidence:.3f} < {minimum_confidence:.3f}"
        )
    normalized_projected = {
        name: np.asarray(center, dtype=np.float64)
        for name, center in projected.items()
    }
    pitch = _median_neighbour_spacing(
        {
            name: (float(center[0]), float(center[1]))
            for name, center in normalized_projected.items()
        }
    )
    if not np.isfinite(pitch) or pitch <= 1.0:
        raise RuntimeError(f"invalid rack lattice pitch: {pitch}")
    target = np.asarray(registered[required_slot], dtype=np.float64)
    expected = normalized_projected[required_slot]
    target_shift = float(np.linalg.norm(target - expected))
    maximum_shift = float(maximum_shift_pitch_fraction) * pitch
    if target_shift > maximum_shift:
        raise RuntimeError(
            f"semantic slot {required_slot} shifted {target_shift:.2f} px "
            f"({target_shift / pitch:.3f} pitch); maximum is "
            f"{maximum_shift_pitch_fraction:.3f} pitch"
        )
    competing_distances = [
        float(np.linalg.norm(target - center))
        for name, center in normalized_projected.items()
        if name != required_slot
    ]
    if not competing_distances:
        raise RuntimeError("rack lattice has no competing semantic slots")
    nearest_competing_distance = min(competing_distances)
    identity_margin = nearest_competing_distance - target_shift
    required_margin = float(minimum_margin_pitch_fraction) * pitch
    if identity_margin < required_margin:
        raise RuntimeError(
            f"semantic slot {required_slot} is ambiguous with a neighbour: "
            f"own_distance={target_shift:.2f} px, "
            f"neighbour_distance={nearest_competing_distance:.2f} px, "
            f"margin={identity_margin:.2f} px < {required_margin:.2f} px"
        )
    return pitch, target_shift, identity_margin


def _refine_local_center(
    gray: np.ndarray,
    expected: tuple[float, float],
    radius: int,
) -> tuple[tuple[float, float], float]:
    x, y = int(round(expected[0])), int(round(expected[1]))
    y0, y1 = max(0, y - radius), min(gray.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(gray.shape[1], x + radius + 1)
    patch = gray[y0:y1, x0:x1]
    if min(patch.shape, default=0) < 7:
        return expected, 0.0
    edges = cv2.Canny(cv2.GaussianBlur(patch, (3, 3), 0), 35, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    expected_local = np.asarray([expected[0] - x0, expected[1] - y0])
    best = None
    for contour in contours:
        if len(contour) < 8:
            continue
        area = abs(float(cv2.contourArea(contour)))
        if not 4.0 <= area <= np.pi * radius * radius:
            continue
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            center = np.asarray(ellipse[0], dtype=np.float64)
            axes = np.asarray(ellipse[1], dtype=np.float64)
        else:
            (cx, cy), circle_radius = cv2.minEnclosingCircle(contour)
            center = np.asarray([cx, cy], dtype=np.float64)
            axes = np.asarray([2.0 * circle_radius] * 2)
        if min(axes) < 2.0 or max(axes) > 2.2 * radius:
            continue
        circularity = float(min(axes) / max(axes))
        distance = float(np.linalg.norm(center - expected_local))
        if distance > 0.85 * radius:
            continue
        score = circularity - 0.45 * distance / max(radius, 1)
        if best is None or score > best[0]:
            best = (score, center)
    if best is None:
        return expected, 0.0
    center = best[1] + np.asarray([x0, y0])
    return (float(center[0]), float(center[1])), float(np.clip(best[0], 0.0, 1.0))


def _refine_dark_hole_center(
    gray: np.ndarray,
    expected: tuple[float, float],
    radius: int,
    maximum_shift_px: float,
) -> tuple[tuple[float, float], float]:
    """Refine one red tube center from its dark inner opening."""
    x, y = int(round(expected[0])), int(round(expected[1]))
    y0, y1 = max(0, y - radius), min(gray.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(gray.shape[1], x + radius + 1)
    # A projected neighbouring cell may leave the frame after refinement.
    # Reject its empty intersection before Python's negative slice bounds
    # can wrap into unrelated pixels or produce negative np.mgrid sizes.
    if x1 <= x0 or y1 <= y0:
        return expected, 0.0
    patch = gray[y0:y1, x0:x1].astype(np.float64)
    if min(patch.shape, default=0) < 5:
        return expected, 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    circular_roi = (
        (xx - float(expected[0])) ** 2 + (yy - float(expected[1])) ** 2
        <= radius**2
    )
    values = patch[circular_roi]
    if values.size < 12:
        return expected, 0.0
    baseline = float(np.percentile(values, 65))
    darkness = np.maximum(baseline - patch, 0.0) ** 2
    weights = darkness * circular_roi
    total = float(weights.sum())
    contrast = float(np.percentile(values, 75) - np.percentile(values, 15))
    if total <= 1e-9 or contrast < 3.0:
        return expected, 0.0
    refined = np.asarray(
        [float((weights * xx).sum() / total), float((weights * yy).sum() / total)]
    )
    origin = np.asarray(expected, dtype=np.float64)
    delta = refined - origin
    distance = float(np.linalg.norm(delta))
    if distance > maximum_shift_px:
        refined = origin + delta * (maximum_shift_px / distance)
    confidence = float(np.clip(contrast / 80.0, 0.0, 1.0))
    return (float(refined[0]), float(refined[1])), confidence


def _refine_dark_opening_ellipse_center(
    gray: np.ndarray,
    expected: tuple[float, float],
    pitch_px: float,
    maximum_shift_px: float,
) -> tuple[tuple[float, float], float]:
    """Fit one tube's dark inner opening inside its own lattice cell.

    The red outer walls of adjacent tubes touch in the image, so an ellipse
    fitted to a red connected component is not a measurement of one opening.
    This routine instead thresholds only a sub-half-pitch cell, fits the dark
    opening over several intensity levels, and scores the actual dark-to-rim
    contrast.  The crop and shift gates make a midpoint between neighbouring
    tubes geometrically unreachable.
    """
    pitch = float(pitch_px)
    if not np.isfinite(pitch) or pitch <= 4.0:
        return expected, 0.0
    height, width = gray.shape[:2]
    x, y = np.round(expected).astype(int)
    search = max(6, int(np.ceil(0.47 * pitch)))
    x0, x1 = max(0, x - search), min(width, x + search + 1)
    y0, y1 = max(0, y - search), min(height, y + search + 1)
    patch = gray[y0:y1, x0:x1].astype(np.float64)
    if min(patch.shape, default=0) < 11:
        return expected, 0.0
    yy, xx = np.mgrid[: patch.shape[0], : patch.shape[1]]
    expected_local = np.asarray([expected[0] - x0, expected[1] - y0])
    cell_roi = (
        (xx - expected_local[0]) ** 2 + (yy - expected_local[1]) ** 2
        <= (0.46 * pitch) ** 2
    )
    values = patch[cell_roi]
    if values.size < 30:
        return expected, 0.0

    best = None
    kernel = np.ones((3, 3), np.uint8)
    for percentile in np.linspace(12.0, 58.0, 24):
        threshold = float(np.percentile(values, percentile))
        dark = np.zeros(patch.shape, dtype=np.uint8)
        dark[(patch <= threshold) & cell_roi] = 255
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(
            dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        for contour in contours:
            if len(contour) < 8:
                continue
            area = abs(float(cv2.contourArea(contour)))
            if not 0.025 * pitch**2 <= area <= 0.32 * pitch**2:
                continue
            ellipse = cv2.fitEllipseAMS(contour)
            center = np.asarray(ellipse[0], dtype=np.float64)
            semi_axes = 0.5 * np.asarray(ellipse[1], dtype=np.float64)
            semi_minor = float(np.min(semi_axes))
            semi_major = float(np.max(semi_axes))
            if not (
                0.09 * pitch <= semi_minor <= 0.34 * pitch
                and 0.14 * pitch <= semi_major <= 0.42 * pitch
                and semi_minor / max(semi_major, 1e-6) >= 0.45
            ):
                continue
            shift = float(np.linalg.norm(center - expected_local))
            if shift > float(maximum_shift_px):
                continue

            angle = np.deg2rad(float(ellipse[2]))
            cosine, sine = np.cos(angle), np.sin(angle)
            delta_x = xx - center[0]
            delta_y = yy - center[1]
            local_x = cosine * delta_x + sine * delta_y
            local_y = -sine * delta_x + cosine * delta_y
            ellipse_radius = np.sqrt(
                (local_x / max(semi_axes[0], 1e-6)) ** 2
                + (local_y / max(semi_axes[1], 1e-6)) ** 2
            )
            inside = patch[ellipse_radius <= 0.70]
            outside = patch[
                (ellipse_radius >= 1.10) & (ellipse_radius <= 1.55)
            ]
            if inside.size < 4 or outside.size < 10:
                continue
            contrast = float(np.mean(outside) - np.mean(inside))
            if contrast < 3.0:
                continue
            axis_ratio = semi_minor / max(semi_major, 1e-6)
            mean_radius = 0.5 * (semi_minor + semi_major)
            score = (
                contrast
                + 7.0 * axis_ratio
                - 0.70 * shift
                - abs(mean_radius - 0.24 * pitch)
            )
            if best is None or score > best[0]:
                best = (score, center, contrast, axis_ratio, shift)
    if best is None:
        return expected, 0.0
    center = best[1] + np.asarray([x0, y0], dtype=np.float64)
    confidence = float(
        np.clip(
            0.55 * best[2] / 25.0
            + 0.30 * best[3]
            + 0.15 * (1.0 - best[4] / max(maximum_shift_px, 1e-6)),
            0.0,
            1.0,
        )
    )
    return (float(center[0]), float(center[1])), confidence


def _refine_outer_ring_center(
    image: np.ndarray,
    expected: tuple[float, float],
    radius: int,
    hue_ranges: Sequence[Sequence[int]],
    minimum_saturation: int,
    maximum_shift_px: float,
) -> tuple[tuple[float, float], float]:
    """Estimate a tube axis from the outer red-ring ellipse center.

    The dark inner opening can be asymmetric under glare and oblique viewing.
    The outer colored wall is a better geometric cue: its projected boundary is
    an ellipse, whose fitted center is used here instead of a dark-pixel
    centroid.
    """
    image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = image.shape[:2]
    x, y = np.round(expected).astype(int)
    search = max(5, int(round(1.7 * radius)))
    x0, x1 = max(0, x - search), min(width, x + search + 1)
    y0, y1 = max(0, y - search), min(height, y + search + 1)
    patch = image_hsv[y0:y1, x0:x1]
    hue = patch[..., 0]
    saturation = patch[..., 1]
    red = np.zeros(hue.shape, dtype=np.uint8)
    for lower, upper in hue_ranges:
        red[
            (hue >= int(lower))
            & (hue <= int(upper))
            & (saturation >= int(minimum_saturation))
        ] = 255
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(
        red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    expected_local = np.asarray([expected[0] - x0, expected[1] - y0])
    best = None
    for contour in contours:
        if len(contour) < 5:
            continue
        contour_x, contour_y, contour_w, contour_h = cv2.boundingRect(contour)
        # A single annulus fits inside this 3.4-radius crop. Rack walls and
        # components merged across adjacent tubes reach a crop edge; fitting
        # such a clipped region can return the expected point with a false
        # confidence of 1.0.
        if (
            contour_x <= 1
            or contour_y <= 1
            or contour_x + contour_w >= patch.shape[1] - 1
            or contour_y + contour_h >= patch.shape[0] - 1
        ):
            continue
        area = abs(float(cv2.contourArea(contour)))
        if area < 0.20 * np.pi * radius * radius:
            continue
        ellipse = cv2.fitEllipse(contour)
        center = np.asarray(ellipse[0], dtype=np.float64)
        major, minor = sorted(ellipse[1], reverse=True)
        semi_major, semi_minor = 0.5 * major, 0.5 * minor
        if (
            semi_minor < 0.55 * radius
            or semi_major > 1.55 * radius
            or area > 1.8 * np.pi * radius * radius
        ):
            continue
        distance = float(np.linalg.norm(center - expected_local))
        if distance > float(maximum_shift_px):
            continue
        circularity = semi_minor / max(semi_major, 1e-6)
        score = (
            0.60 * circularity
            + 0.40 * min(area / (np.pi * radius * radius), 1.0)
            - 0.55 * distance / max(radius, 1)
        )
        if best is None or score > best[0]:
            best = (score, center)
    if best is None:
        return expected, 0.0
    center = best[1] + np.asarray([x0, y0], dtype=np.float64)
    confidence = float(np.clip(best[0], 0.0, 1.0))
    return (float(center[0]), float(center[1])), confidence


def _refine_bright_rim_ellipse_center(
    image: np.ndarray,
    expected: tuple[float, float],
    radius: int,
    maximum_shift_px: float,
) -> tuple[tuple[float, float], float]:
    """Fit the pale tube-mouth rim and return its projected ellipse centre.

    The cap opening and star insert are not rotationally symmetric and their
    intensity centroid moves with glare.  The pale outer mouth rim represents
    a physical circle around the tube axis; under an oblique camera it becomes
    an ellipse whose centre remains the correct projected tube axis.
    """
    height, width = image.shape[:2]
    x, y = np.round(expected).astype(int)
    search = max(9, int(round(1.9 * radius)))
    x0, x1 = max(0, x - search), min(width, x + search + 1)
    y0, y1 = max(0, y - search), min(height, y + search + 1)
    patch = image[y0:y1, x0:x1]
    if min(patch.shape[:2], default=0) < 12:
        return expected, 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    saturation = hsv[..., 1]
    value = hsv[..., 2]
    value_floor = max(55.0, float(np.percentile(value, 48)))
    saturation_ceiling = min(
        190.0,
        max(45.0, float(np.percentile(saturation, 45)) + 25.0),
    )
    pale = np.zeros(value.shape, dtype=np.uint8)
    pale[(value >= value_floor) & (saturation <= saturation_ceiling)] = 255
    pale = cv2.morphologyEx(
        pale, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2
    )
    pale = cv2.morphologyEx(
        pale, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1
    )
    contours, _ = cv2.findContours(
        pale, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    expected_local = np.asarray([expected[0] - x0, expected[1] - y0])
    best = None
    for contour in contours:
        if len(contour) < 12:
            continue
        ellipse = cv2.fitEllipse(contour)
        center = np.asarray(ellipse[0], dtype=np.float64)
        first_axis, second_axis = ellipse[1]
        if first_axis >= second_axis:
            major, minor = first_axis, second_axis
            angle = np.deg2rad(float(ellipse[2]))
        else:
            major, minor = second_axis, first_axis
            angle = np.deg2rad(float(ellipse[2]) + 90.0)
        semi_major, semi_minor = 0.5 * major, 0.5 * minor
        if not (
            0.55 * radius <= semi_minor <= 1.55 * radius
            and 0.70 * radius <= semi_major <= 1.80 * radius
        ):
            continue
        distance = float(np.linalg.norm(center - expected_local))
        if distance > float(maximum_shift_px):
            continue
        cosine, sine = np.cos(angle), np.sin(angle)
        points = contour.reshape(-1, 2).astype(np.float64) - center
        rotated_x = cosine * points[:, 0] + sine * points[:, 1]
        rotated_y = -sine * points[:, 0] + cosine * points[:, 1]
        normalized_radius = np.sqrt(
            (rotated_x / max(semi_major, 1e-6)) ** 2
            + (rotated_y / max(semi_minor, 1e-6)) ** 2
        )
        residual = float(np.median(np.abs(normalized_radius - 1.0)))
        point_angles = np.arctan2(rotated_y, rotated_x)
        occupied_bins = np.unique(
            np.floor((point_angles + np.pi) * 24.0 / (2.0 * np.pi)).astype(int)
            % 24
        ).size
        coverage = float(occupied_bins) / 24.0
        if residual > 0.32 or coverage < 0.42:
            continue
        aspect = semi_minor / max(semi_major, 1e-6)
        score = (
            0.40 * coverage
            + 0.30 * aspect
            + 0.30 * np.exp(-4.0 * residual)
            - 0.25 * distance / max(radius, 1)
        )
        if best is None or score > best[0]:
            best = (score, center, coverage, residual)
    if best is None:
        return expected, 0.0
    center = best[1] + np.asarray([x0, y0], dtype=np.float64)
    confidence = float(np.clip(best[0], 0.0, 1.0))
    return (float(center[0]), float(center[1])), confidence


def _assign_nearest_unique(
    expected: np.ndarray,
    candidates: np.ndarray,
    maximum_distance: float,
) -> list[tuple[int, int]]:
    """Greedily build a one-to-one nearest assignment under one distance cap."""
    if expected.size == 0 or candidates.size == 0:
        return []
    distances = np.linalg.norm(
        expected[:, None, :] - candidates[None, :, :], axis=2
    )
    assigned_expected: set[int] = set()
    assigned_candidates: set[int] = set()
    pairs = []
    for flat_index in np.argsort(distances, axis=None):
        expected_index, candidate_index = np.unravel_index(
            flat_index, distances.shape
        )
        if distances[expected_index, candidate_index] > maximum_distance:
            break
        if (
            expected_index in assigned_expected
            or candidate_index in assigned_candidates
        ):
            continue
        assigned_expected.add(int(expected_index))
        assigned_candidates.add(int(candidate_index))
        pairs.append((int(expected_index), int(candidate_index)))
    return pairs


def _refine_circular_lattice(
    gray: np.ndarray,
    projected: Mapping[str, tuple[float, float]],
    quadrilateral: np.ndarray,
    config: Mapping[str, Any],
    visible_shape: tuple[int, int] | None = None,
    minimum_candidates: int | None = None,
    minimum_inliers: int | None = None,
    maximum_shift_fraction: float | None = None,
    failure_reasons: list[str] | None = None,
    anchor_slot: str | None = None,
    anchor_assignment_fraction: float = 0.30,
    diagnostics: dict | None = None,
) -> tuple[dict[str, tuple[float, float]], dict[str, float]] | None:
    """Fit a 10 by 10 homography to real Hough tube-opening centers."""
    def reject(reason: str):
        if failure_reasons is not None:
            failure_reasons.append(reason)
        return None

    names = list(projected)
    original = np.asarray([projected[name] for name in names], dtype=np.float32)
    spacing = _median_neighbour_spacing(projected)
    fitting_indices = np.arange(len(names))
    if visible_shape is not None:
        height, width = visible_shape
        margin = float(config.get("current_lattice_image_margin_px", 2.0))
        visible = (
            (original[:, 0] >= margin)
            & (original[:, 0] < width - margin)
            & (original[:, 1] >= margin)
            & (original[:, 1] < height - margin)
        )
        fitting_indices = np.flatnonzero(visible)
    fitting_original = original[fitting_indices]
    required_candidates = int(
        config["tube_lattice_min_candidates"]
        if minimum_candidates is None
        else minimum_candidates
    )
    required_inliers = int(
        config["tube_lattice_min_inliers"]
        if minimum_inliers is None
        else minimum_inliers
    )
    if len(fitting_original) < required_candidates:
        return reject(
            f"only {len(fitting_original)} projected slots are visible; "
            f"need {required_candidates}"
        )
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=max(6.0, spacing * 0.55),
        param1=float(config["tube_hough_param1"]),
        param2=float(config["tube_hough_param2"]),
        minRadius=max(2, int(round(spacing * 0.20))),
        maxRadius=max(4, int(round(spacing * 0.55))),
    )
    if circles is None:
        return reject("Hough detection found no tube rims")
    quad = order_quadrilateral(quadrilateral)
    candidates = np.asarray(
        [
            circle[:2]
            for circle in circles[0]
            if cv2.pointPolygonTest(
                quad, (float(circle[0]), float(circle[1])), False
            )
            >= 0
        ],
        dtype=np.float32,
    )
    if len(candidates) < required_candidates:
        return reject(
            f"only {len(candidates)} tube rims are inside the tracked rack; "
            f"need {required_candidates}"
        )
    if anchor_slot is not None:
        if anchor_slot not in names:
            return reject(f"anchor slot {anchor_slot} is absent from the lattice")
        pairs = _assign_nearest_unique(
            fitting_original,
            candidates,
            spacing * float(anchor_assignment_fraction),
        )
        if len(pairs) < required_candidates:
            return reject(
                f"identity-anchored matching retained only {len(pairs)} "
                f"slot/rim pairs inside {anchor_assignment_fraction:.3f} "
                f"pitch; need {required_candidates}"
            )
        refined = original.copy()
        confidence = {name: 0.0 for name in names}
        direct_indices = set()
        for fitting_index, candidate_index in pairs:
            original_index = int(fitting_indices[fitting_index])
            refined[original_index] = candidates[candidate_index]
            direct_indices.add(original_index)
            confidence[names[original_index]] = 1.0
        anchor_index = names.index(anchor_slot)
        if anchor_index not in direct_indices:
            return reject(
                f"tracked semantic anchor {anchor_slot} has no unique rim "
                f"inside {anchor_assignment_fraction:.3f} pitch"
            )
        centers = {
            name: (float(point[0]), float(point[1]))
            for name, point in zip(names, refined)
        }
        return centers, confidence
    predicted = fitting_original.copy()
    homography = None
    for tolerance_fraction in (0.65, 0.50, 0.42):
        pairs = _assign_nearest_unique(
            predicted, candidates, spacing * tolerance_fraction
        )
        if len(pairs) < required_candidates:
            return reject(
                f"only {len(pairs)} unique lattice/rim pairs at "
                f"{tolerance_fraction:.2f} pitch; need {required_candidates}"
            )
        source = np.asarray(
            [fitting_original[index] for index, _ in pairs], np.float32
        )
        model_pairs = pairs
        destination = np.asarray(
            [candidates[index] for _, index in pairs], np.float32
        )
        homography, inliers = cv2.findHomography(
            source,
            destination,
            cv2.RANSAC,
            max(1.0, spacing * 0.18),
        )
        if homography is None or inliers is None:
            return reject("local rack homography estimation failed")
        if int(inliers.sum()) < required_inliers:
            return reject(
                f"local rack homography retained {int(inliers.sum())} "
                f"inliers; need {required_inliers}"
            )
        predicted = cv2.perspectiveTransform(
            fitting_original.reshape(-1, 1, 2), homography
        ).reshape(-1, 2)
    transformed_all = cv2.perspectiveTransform(
        original.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    pairs = _assign_nearest_unique(predicted, candidates, spacing * 0.30)
    refined = transformed_all.copy()
    direct_indices = set()
    for fitting_index, candidate_index in pairs:
        original_index = int(fitting_indices[fitting_index])
        refined[original_index] = candidates[candidate_index]
        direct_indices.add(original_index)
    confidence = {name: 0.0 for name in names}
    dark_radius = max(3, int(round(spacing * 0.38)))
    for index in fitting_indices:
        index = int(index)
        name = names[index]
        if index in direct_indices:
            confidence[name] = 1.0
            continue
        dark_center, dark_confidence = _refine_dark_hole_center(
            gray,
            (float(refined[index, 0]), float(refined[index, 1])),
            dark_radius,
            spacing * 0.16,
        )
        if dark_confidence > 0.0:
            refined[index] = np.asarray(dark_center, dtype=np.float32)
            confidence[name] = 0.80
        else:
            confidence[name] = 0.65
    shift_fraction = (
        float(config["tube_lattice_shift_max_pitch_fraction"])
        if maximum_shift_fraction is None
        else float(maximum_shift_fraction)
    )
    maximum_shift = spacing * shift_fraction
    model_shifts = np.linalg.norm(
        transformed_all[fitting_indices] - original[fitting_indices], axis=1
    )
    robust_shift = float(np.percentile(model_shifts, 90))
    if robust_shift > maximum_shift:
        return reject(
            f"90th-percentile grid correction is {robust_shift:.2f} px "
            f"({robust_shift / spacing:.3f} pitch); maximum is "
            f"{shift_fraction:.3f} pitch"
        )
    centers = {
        name: (float(point[0]), float(point[1]))
        for name, point in zip(names, refined)
    }
    if diagnostics is not None:
        diagnostics.update(
            homography=homography.tolist(),
            candidate_count=len(candidates),
            inlier_count=int(inliers.sum()),
            inlier_slots=[
                names[int(fitting_indices[index])]
                for (index, _), keep in zip(model_pairs, inliers.ravel())
                if keep
            ],
            model_centers={
                name: point.tolist()
                for name, point in zip(names, transformed_all)
            },
            direct_slots=[names[index] for index in sorted(direct_indices)],
        )
    return centers, confidence


def register_projected_tube_lattice(
    image: np.ndarray,
    projected: Mapping[str, tuple[float, float] | np.ndarray],
    quadrilateral: np.ndarray,
    config: Mapping[str, Any],
    required_slot: str,
) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """Register a visible identity-preserving grid subset to tube openings."""
    normalized = {
        name: (float(center[0]), float(center[1]))
        for name, center in projected.items()
    }
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    failure_reasons: list[str] = []
    result = _refine_circular_lattice(
        gray,
        normalized,
        quadrilateral,
        config,
        visible_shape=image.shape[:2],
        minimum_candidates=int(config["current_lattice_min_candidates"]),
        minimum_inliers=int(config["current_lattice_min_inliers"]),
        maximum_shift_fraction=float(
            config["current_lattice_shift_max_pitch_fraction"]
        ),
        failure_reasons=failure_reasons,
        anchor_slot=required_slot,
        anchor_assignment_fraction=float(
            config.get("current_identity_max_shift_pitch_fraction", 0.30)
        ),
    )
    if result is None:
        raise RuntimeError(
            "current-view semantic rack registration failed: "
            f"{failure_reasons[-1] if failure_reasons else 'unknown reason'}; "
            "refusing to use an ambiguous accumulated optical-flow position"
        )
    centers, confidence = result
    if required_slot not in centers or confidence[required_slot] <= 0.0:
        raise RuntimeError(
            f"requested slot {required_slot} is not visible in the current "
            "D435 partial rack view"
        )
    validate_semantic_slot_identity(
        normalized,
        centers,
        confidence,
        required_slot,
        maximum_shift_pitch_fraction=float(
            config.get("current_identity_max_shift_pitch_fraction", 0.30)
        ),
        minimum_margin_pitch_fraction=float(
            config.get("current_identity_min_margin_pitch_fraction", 0.15)
        ),
        minimum_confidence=float(
            config.get("current_identity_min_confidence", 0.80)
        ),
    )
    return centers, confidence


def _depth_at(depth_m: np.ndarray, center: tuple[float, float], radius: int = 3):
    x, y = int(round(center[0])), int(round(center[1]))
    patch = depth_m[
        max(0, y - radius):min(depth_m.shape[0], y + radius + 1),
        max(0, x - radius):min(depth_m.shape[1], x + radius + 1),
    ]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    return None if valid.size < 3 else float(np.median(valid))


def _tube_color_fraction(
    hsv: np.ndarray,
    center: tuple[float, float],
    radius: int,
    hue_ranges: Sequence[Sequence[int]],
    minimum_saturation: int,
) -> float:
    """Measure the configured tube-color fraction in a ring around one center."""
    x, y = int(round(center[0])), int(round(center[1]))
    y0, y1 = max(0, y - radius), min(hsv.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(hsv.shape[1], x + radius + 1)
    patch = hsv[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    yy, xx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
    distance_squared = xx * xx + yy * yy
    ring = (
        (distance_squared >= (0.35 * radius) ** 2)
        & (distance_squared <= radius**2)
    )
    hue = patch[..., 0]
    saturation = patch[..., 1]
    hue_match = np.zeros(hue.shape, dtype=bool)
    for lower, upper in hue_ranges:
        hue_match |= (hue >= int(lower)) & (hue <= int(upper))
    selected = ring & (saturation >= int(minimum_saturation))
    if not np.any(ring):
        return 0.0
    return float(np.mean(hue_match[ring] & selected[ring]))


def _tube_center_color_fraction(
    hsv: np.ndarray,
    center: tuple[float, float],
    radius: int,
    hue_ranges: Sequence[Sequence[int]],
    minimum_saturation: int,
) -> float:
    """Measure tube-color evidence in the center of one projected cell.

    Destination occupancy also uses an annular color score for compatibility
    with the original detector.  This small central disk is deliberately
    separate: color from a neighbouring tube may reach the annulus, but it
    should not reach the center of an actually empty cell.
    """
    x, y = int(round(center[0])), int(round(center[1]))
    y0, y1 = max(0, y - radius), min(hsv.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(hsv.shape[1], x + radius + 1)
    patch = hsv[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    yy, xx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
    disk = xx * xx + yy * yy <= radius**2
    hue = patch[..., 0]
    saturation = patch[..., 1]
    hue_match = np.zeros(hue.shape, dtype=bool)
    for lower, upper in hue_ranges:
        hue_match |= (hue >= int(lower)) & (hue <= int(upper))
    selected = disk & (saturation >= int(minimum_saturation))
    if not np.any(disk):
        return 0.0
    return float(np.mean(hue_match[disk] & selected[disk]))


def detect_local_tube_center(
    image: np.ndarray,
    expected_center: tuple[float, float],
    search_radius_px: int,
    hue_ranges: Sequence[Sequence[int]],
    minimum_saturation: int,
    hough_param1: float,
    hough_param2: float,
    minimum_radius_px: int,
    maximum_radius_px: int,
    *,
    identity_radius_px: float | None = None,
    use_bright_rim: bool = True,
) -> LocalTubeObservation:
    """Reacquire the tube opening nearest one identity-tracked projection.

    The observation stage must already have assigned the requested semantic
    slot. This routine deliberately searches only a small window around that
    tracked target; it never chooses a tube from its distance to the gripper.
    """
    height, width = image.shape[:2]
    expected = np.asarray(expected_center, dtype=np.float64)
    if expected.shape != (2,) or not np.isfinite(expected).all():
        raise ValueError("expected center must contain two finite values")
    radius = int(search_radius_px)
    if radius < 5:
        raise ValueError("local tube search radius must be at least 5 px")
    identity_radius = (
        float(radius)
        if identity_radius_px is None
        else float(identity_radius_px)
    )
    if not 0.0 < identity_radius <= float(radius):
        raise ValueError(
            "local tube identity radius must be positive and fit inside the ROI"
        )
    x, y = np.round(expected).astype(int)
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    patch = image[y0:y1, x0:x1]
    if min(patch.shape[:2], default=0) < 12:
        raise RuntimeError("local tube search window is outside the D435 image")
    gray_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray_patch, (5, 5), 1.0)
    candidates: list[tuple[float, float, float]] = []
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=max(4.0, 1.6 * minimum_radius_px),
        param1=float(hough_param1),
        param2=float(hough_param2),
        minRadius=int(minimum_radius_px),
        maxRadius=int(maximum_radius_px),
    )
    if circles is not None:
        candidates.extend(
            (float(circle[0] + x0), float(circle[1] + y0), float(circle[2]))
            for circle in circles[0]
        )
    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue = hsv_patch[..., 0]
    saturation = hsv_patch[..., 1]
    red = np.zeros(hue.shape, dtype=np.uint8)
    for lower, upper in hue_ranges:
        red[
            (hue >= int(lower))
            & (hue <= int(upper))
            & (saturation >= int(minimum_saturation))
        ] = 255
    red = cv2.morphologyEx(
        red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
    )
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = abs(float(cv2.contourArea(contour)))
        if area < np.pi * minimum_radius_px**2 * 0.25:
            continue
        (cx, cy), candidate_radius = cv2.minEnclosingCircle(contour)
        if not 0.7 * minimum_radius_px <= candidate_radius <= 1.8 * maximum_radius_px:
            continue
        candidates.append((float(cx + x0), float(cy + y0), float(candidate_radius)))
    unique: list[tuple[float, float, float]] = []
    for candidate in sorted(
        candidates,
        key=lambda value: float(
            np.linalg.norm(np.asarray(value[:2], dtype=np.float64) - expected)
        ),
    ):
        center = np.asarray(candidate[:2], dtype=np.float64)
        if float(np.linalg.norm(center - expected)) > identity_radius:
            continue
        if any(
            float(np.linalg.norm(center - np.asarray(value[:2]))) < 2.0
            for value in unique
        ):
            continue
        unique.append(candidate)
    if not unique:
        raise RuntimeError("no red tube opening found in the local D435 window")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    scored = []
    for cx, cy, candidate_radius in unique:
        ring_radius = max(
            int(minimum_radius_px),
            min(int(maximum_radius_px), int(round(candidate_radius))),
        )
        red_fraction = _tube_color_fraction(
            hsv,
            (cx, cy),
            ring_radius,
            hue_ranges,
            minimum_saturation,
        )
        outer_center, outer_confidence = _refine_outer_ring_center(
            image,
            (cx, cy),
            max(4, ring_radius),
            hue_ranges,
            minimum_saturation,
            maximum_shift_px=max(2.0, 0.65 * ring_radius),
        )
        if use_bright_rim:
            rim_center, rim_confidence = _refine_bright_rim_ellipse_center(
                image,
                (cx, cy),
                max(4, ring_radius),
                maximum_shift_px=max(2.0, 0.65 * ring_radius),
            )
        else:
            rim_center, rim_confidence = (cx, cy), 0.0
        dark_center, darkness_confidence = _refine_dark_hole_center(
            gray,
            (cx, cy),
            max(4, ring_radius),
            maximum_shift_px=max(1.5, 0.55 * ring_radius),
        )
        # The red outer wall is easily merged with a neighbouring tube in a
        # crowded, oblique view.  Use it only when it agrees with the dark
        # opening; otherwise prefer the opening and the independent Hough
        # circle centre.  This prevents a bright/merged outer contour from
        # pulling the grasp point away from the actual tube axis.
        hough_center = np.asarray([cx, cy], dtype=np.float64)
        outer_value = np.asarray(outer_center, dtype=np.float64)
        rim_value = np.asarray(rim_center, dtype=np.float64)
        dark_value = np.asarray(dark_center, dtype=np.float64)
        outer_dark_distance = float(np.linalg.norm(outer_value - dark_value))
        agreement_limit = max(2.0, 0.55 * float(ring_radius))
        if rim_confidence > 0.0:
            # The fitted pale mouth rim is the primary geometric axis cue.
            # Hough and the dark opening provide only weak stabilization.
            weights = np.asarray(
                [0.15, 0.70 * rim_confidence, 0.15 * darkness_confidence],
                dtype=np.float64,
            )
            refined = (
                weights[0] * hough_center
                + weights[1] * rim_value
                + weights[2] * dark_value
            ) / float(weights.sum())
            center_confidence = float(
                np.clip(0.80 * rim_confidence + 0.20 * darkness_confidence, 0.0, 1.0)
            )
        elif (
            outer_confidence > 0.0
            and darkness_confidence > 0.0
            and outer_dark_distance <= agreement_limit
        ):
            weights = np.asarray(
                [0.30, 0.25 * outer_confidence, 0.45 * darkness_confidence],
                dtype=np.float64,
            )
            refined = (
                weights[0] * hough_center
                + weights[1] * outer_value
                + weights[2] * dark_value
            ) / float(weights.sum())
            center_confidence = float(
                np.clip(
                    0.35 * outer_confidence + 0.65 * darkness_confidence,
                    0.0,
                    1.0,
                )
            )
        elif darkness_confidence > 0.0:
            weights = np.asarray([0.40, 0.60 * darkness_confidence])
            refined = (weights[0] * hough_center + weights[1] * dark_value) / float(
                weights.sum()
            )
            center_confidence = float(np.clip(darkness_confidence, 0.0, 1.0))
        elif outer_confidence > 0.0:
            refined = outer_value
            center_confidence = float(np.clip(outer_confidence, 0.0, 1.0))
        else:
            refined = hough_center
            center_confidence = 0.0
        distance = float(np.linalg.norm(np.asarray(refined) - expected))
        if distance > identity_radius:
            continue
        score = (
            0.55 * (1.0 - min(distance / identity_radius, 1.0))
            + 0.30 * red_fraction
            + 0.15 * center_confidence
        )
        scored.append(
            (score, refined, red_fraction, center_confidence, float(ring_radius))
        )
    if not scored:
        raise RuntimeError(
            "tube fusion candidates crossed the semantic-slot identity gate"
        )
    scored.sort(key=lambda value: value[0], reverse=True)
    score, center, red_fraction, darkness_confidence, detected_radius = scored[0]
    confidence = float(
        np.clip(0.5 * score + 0.3 * red_fraction + 0.2 * darkness_confidence, 0.0, 1.0)
    )
    return LocalTubeObservation(
        center=(float(center[0]), float(center[1])),
        confidence=confidence,
        candidate_count=len(unique),
        radius_px=detected_radius,
    )


def _refine_sparse_observation_occupancy(
    image: np.ndarray,
    projected: Mapping[str, tuple[float, float]],
    initial_color_fractions: Mapping[str, float],
    spacing: float,
    config: Mapping[str, Any],
    *,
    rack_quad: np.ndarray | None = None,
) -> tuple[set[str], dict[str, tuple[float, float]], dict[str, Any]]:
    """Extract destination mouths before globally assigning semantic slots.

    The active destination path requires independently extracted instances.
    Legacy/source configurations retain bounded local fusion and deduplication.
    """
    if config.get("observation_sparse_global_matching", False):
        from .sparse_rack import assign_sparse_mouths, extract_sparse_mouths

        if rack_quad is None:
            raise RuntimeError(
                "independent sparse mouths require a current rack boundary"
            )
        mouths = extract_sparse_mouths(image, rack_quad, spacing, config)
        centers, diagnostics = assign_sparse_mouths(
            projected, mouths, spacing, config,
        )
        return set(centers), centers, diagnostics

    minimum_fraction = float(config.get("tube_ring_min_fraction", 0.5))
    # The projected center of an edge tube can fall on the pale divider even
    # when a substantial part of the red mouth is visible. Do not discard
    # that slot before the identity-bounded local detector can recenter it.
    # Local red support and one-to-one assignment remain the occupancy gates.
    coarse_candidate_fraction = float(
        config.get(
            "observation_sparse_candidate_min_fraction",
            0.55 * minimum_fraction,
        )
    )
    if not 0.0 < coarse_candidate_fraction <= minimum_fraction:
        raise ValueError(
            "observation sparse candidate fraction must be in "
            "(0, ring threshold]"
        )
    search_fraction = float(
        config.get("observation_sparse_search_radius_pitch_fraction", 0.62)
    )
    identity_fraction = float(
        config.get("observation_sparse_identity_radius_pitch_fraction", 0.46)
    )
    minimum_radius = int(
        max(3, round(float(config.get("tube_min_radius_px", 3))))
    )
    maximum_radius = int(
        max(minimum_radius + 2, round(float(config.get("tube_max_radius_px", 14))))
    )
    hue_ranges = config["tube_hue_ranges"]
    minimum_saturation = int(config["tube_min_saturation"])
    hough_param1 = float(config.get("tube_hough_param1", 70))
    hough_param2 = float(config.get("tube_hough_param2", 7))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    candidates: list[tuple[float, str, tuple[float, float], float]] = []
    attempted = 0
    refined_count = 0
    fallback_count = 0
    below_ring_candidates = 0
    for name, expected in projected.items():
        coarse_fraction = float(initial_color_fractions.get(name, 0.0))
        if coarse_fraction < coarse_candidate_fraction:
            continue
        if coarse_fraction < minimum_fraction:
            below_ring_candidates += 1
        attempted += 1
        expected_array = np.asarray(expected, dtype=np.float64)
        try:
            observation = detect_local_tube_center(
                image,
                (float(expected_array[0]), float(expected_array[1])),
                max(5, int(round(search_fraction * spacing))),
                hue_ranges,
                minimum_saturation,
                hough_param1,
                hough_param2,
                minimum_radius,
                maximum_radius,
                identity_radius_px=max(4.0, identity_fraction * spacing),
                use_bright_rim=False,
            )
            center = observation.center
            red_fraction = _tube_color_fraction(
                hsv,
                center,
                max(2, int(round(0.38 * spacing))),
                hue_ranges,
                minimum_saturation,
            )
            # Keep a strong coarse detection when the local dark-hole fusion
            # lands on a partially occluded mouth. For a weak coarse candidate
            # the local detector must provide the red support; otherwise a
            # neighbouring cap or divider reflection could create a false
            # occupied slot.
            if red_fraction < minimum_fraction * 0.70:
                if coarse_fraction < minimum_fraction:
                    continue
                center = (float(expected_array[0]), float(expected_array[1]))
                red_fraction = coarse_fraction
                fallback_count += 1
            else:
                refined_count += 1
            confidence = float(
                0.55 * observation.confidence
                + 0.30 * red_fraction
                + 0.15 * (1.0 - min(
                    np.linalg.norm(np.asarray(center) - expected_array)
                    / max(identity_fraction * spacing, 1.0),
                    1.0,
                ))
            )
        except (RuntimeError, ValueError):
            # A weak projected candidate is only a hint for the local
            # identity-bounded detector.  If that detector cannot find a
            # matching opening, do not turn the projected divider/edge colour
            # into a false occupied slot.  Strong coarse detections retain the
            # legacy fallback because their red annulus is already decisive.
            if coarse_fraction < minimum_fraction:
                continue
            center = (float(expected_array[0]), float(expected_array[1]))
            red_fraction = coarse_fraction
            confidence = 0.65 * coarse_fraction
            fallback_count += 1
        candidates.append((confidence, name, center, red_fraction))

    # A physical opening must not be assigned to two logical slots.  Use the
    # strongest local evidence first, while allowing two neighbouring tubes to
    # remain separate at roughly one lattice pitch.
    candidates.sort(key=lambda value: value[0], reverse=True)
    minimum_separation = float(
        config.get("observation_sparse_min_center_separation_pitch_fraction", 0.50)
    ) * spacing
    selected: list[tuple[float, str, tuple[float, float], float]] = []
    rejected_duplicates = 0
    for candidate in candidates:
        center = np.asarray(candidate[2], dtype=np.float64)
        if any(
            float(np.linalg.norm(center - np.asarray(existing[2])))
            < minimum_separation
            for existing in selected
        ):
            rejected_duplicates += 1
            continue
        selected.append(candidate)
    refined_centers = {
        name: center
        for _, name, center, _ in selected
    }
    return (
        set(refined_centers),
        refined_centers,
        {
            "coarse_candidates": len(candidates),
            "coarse_below_ring_candidates": below_ring_candidates,
            "local_attempts": attempted,
            "local_refined": refined_count,
            "coarse_fallbacks": fallback_count,
            "duplicate_rejections": rejected_duplicates,
        },
    )


def detect_identity_bounded_hough_circle(
    image: np.ndarray,
    expected_center: tuple[float, float],
    search_radius_px: int,
    hough_param1: float,
    hough_param2: float,
    minimum_radius_px: int,
    maximum_radius_px: int,
    identity_radius_px: float,
) -> LocalTubeObservation:
    """Return the nearest Hough tube circle inside one semantic-slot gate."""
    height, width = image.shape[:2]
    expected = np.asarray(expected_center, dtype=np.float64)
    if expected.shape != (2,) or not np.isfinite(expected).all():
        raise ValueError("expected center must contain two finite values")
    search_radius = int(search_radius_px)
    identity_radius = float(identity_radius_px)
    if search_radius < 5:
        raise ValueError("Hough search radius must be at least 5 px")
    if not 0.0 < identity_radius <= float(search_radius):
        raise ValueError("Hough identity radius must fit inside the search window")
    x, y = np.round(expected).astype(int)
    x0, x1 = max(0, x - search_radius), min(width, x + search_radius + 1)
    y0, y1 = max(0, y - search_radius), min(height, y + search_radius + 1)
    patch = image[y0:y1, x0:x1]
    if min(patch.shape[:2], default=0) < 12:
        raise RuntimeError("Hough tube search window is outside the D435 image")
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    candidates = []
    # The first pass is deliberately selective.  A slightly more permissive
    # accumulator threshold is used only when that pass finds no identity-safe
    # circle; the semantic center gate still prevents an adjacent tube from
    # being accepted.
    accumulator_thresholds = (
        float(hough_param2),
        max(4.0, 0.72 * float(hough_param2)),
    )
    for accumulator_threshold in dict.fromkeys(accumulator_thresholds):
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=max(4.0, 1.6 * int(minimum_radius_px)),
            param1=float(hough_param1),
            param2=accumulator_threshold,
            minRadius=int(minimum_radius_px),
            maxRadius=int(maximum_radius_px),
        )
        if circles is None:
            continue
        for cx, cy, radius in circles[0]:
            center = np.asarray([float(cx + x0), float(cy + y0)])
            distance = float(np.linalg.norm(center - expected))
            if distance <= identity_radius:
                candidates.append((distance, center, float(radius)))
        if candidates:
            break
    if not candidates:
        raise RuntimeError(
            "no Hough tube circle remained inside the semantic-slot identity gate"
        )
    candidates.sort(key=lambda value: value[0])
    distance, center, radius = candidates[0]
    # Distance is already hard-limited by the semantic identity gate.  Keep a
    # non-zero confidence at that boundary so a valid Hough measurement can
    # correct accumulated plane-prediction bias instead of being discarded
    # precisely when that correction is most useful.
    confidence = float(
        np.clip(1.0 - 0.5 * distance / identity_radius, 0.0, 1.0)
    )
    return LocalTubeObservation(
        center=(float(center[0]), float(center[1])),
        confidence=confidence,
        candidate_count=len(candidates),
        radius_px=radius,
    )


def _ellipse_point_residuals(
    points: np.ndarray,
    ellipse,
) -> tuple[np.ndarray, np.ndarray]:
    """Return approximate pixel residuals and ellipse angles for 2-D points."""
    (cx, cy), (width, height), angle_degrees = ellipse
    semi_x = 0.5 * float(width)
    semi_y = 0.5 * float(height)
    if semi_x <= 0.0 or semi_y <= 0.0:
        raise ValueError("ellipse axes must be positive")
    angle = np.deg2rad(float(angle_degrees))
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    delta = np.asarray(points, dtype=np.float64).reshape(-1, 2) - [cx, cy]
    local_x = cosine * delta[:, 0] + sine * delta[:, 1]
    local_y = -sine * delta[:, 0] + cosine * delta[:, 1]
    normalized = np.sqrt((local_x / semi_x) ** 2 + (local_y / semi_y) ** 2)
    residuals = np.abs(normalized - 1.0) * min(semi_x, semi_y)
    parameters = np.mod(
        np.arctan2(local_y / semi_y, local_x / semi_x),
        2.0 * np.pi,
    )
    return residuals, parameters


def _ellipse_arc_coverage_degrees(parameters: np.ndarray) -> float:
    """Measure angular support after removing the largest unsupported gap."""
    values = np.sort(np.asarray(parameters, dtype=np.float64).reshape(-1))
    if values.size < 2:
        return 0.0
    wrapped = np.concatenate([values, values[:1] + 2.0 * np.pi])
    largest_gap = float(np.max(np.diff(wrapped)))
    return float(np.degrees(max(0.0, 2.0 * np.pi - largest_gap)))


def detect_identity_bounded_ransac_ellipse(
    image: np.ndarray,
    expected_center: tuple[float, float],
    search_radius_px: int,
    identity_radius_px: float,
    minimum_radius_px: int,
    maximum_radius_px: int,
    *,
    pale_minimum_value: int = 105,
    pale_neutral_ratio: float = 0.42,
    ransac_iterations: int = 320,
    inlier_threshold_px: float = 1.6,
    minimum_inliers: int = 18,
    minimum_arc_coverage_deg: float = 145.0,
    minimum_axis_ratio: float = 0.45,
    random_seed: int = 0,
    center_gates: Sequence[tuple[Sequence[float], float]] = (),
    minimum_confidence: float = 0.0,
    identity_neighbors: Sequence[Sequence[float]] = (),
    identity_margin_px: float = 0.0,
    bilateral_rim_only: bool = False,
) -> LocalTubeObservation:
    """Fit the requested tube's pale mouth rim with an identity-safe RANSAC.

    The semantic tracker supplies ``expected_center``.  A broad crop includes
    the complete projected rim, while the smaller center gate prevents an
    adjacent tube from becoming the requested slot.  Only pale rim edges are
    sampled, so the red wall and star-shaped insert do not bias the axis.
    """
    expected = np.asarray(expected_center, dtype=np.float64)
    if expected.shape != (2,) or not np.isfinite(expected).all():
        raise ValueError("expected center must contain two finite values")
    search_radius = int(search_radius_px)
    identity_radius = float(identity_radius_px)
    minimum_radius = float(minimum_radius_px)
    maximum_radius = float(maximum_radius_px)
    if search_radius < 8:
        raise ValueError("ellipse search radius must be at least 8 px")
    if not 0.0 < identity_radius <= float(search_radius):
        raise ValueError("ellipse identity radius must fit inside the ROI")
    if minimum_radius < 2.0 or maximum_radius <= minimum_radius:
        raise ValueError("invalid ellipse radius limits")
    if not 0.20 <= float(minimum_axis_ratio) <= 1.0:
        raise ValueError("ellipse minimum axis ratio must be in [0.20, 1.0]")
    if int(ransac_iterations) < 20 or int(minimum_inliers) < 5:
        raise ValueError("invalid ellipse RANSAC iteration/inlier configuration")
    gates = [(np.asarray(point, dtype=np.float64), float(limit))
             for point, limit in center_gates]
    if any(point.shape != (2,) or not np.isfinite(point).all()
           or not np.isfinite(limit) or limit <= 0.0
           for point, limit in gates):
        raise ValueError("invalid independent ellipse center gate")
    if not 0.0 <= float(minimum_confidence) <= 1.0:
        raise ValueError("invalid ellipse confidence threshold")
    neighbors = np.asarray(identity_neighbors, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(neighbors).all() or not np.isfinite(identity_margin_px) \
            or identity_margin_px < 0.0:
        raise ValueError("invalid ellipse neighbour identity gate")

    height, width = image.shape[:2]
    x, y = np.round(expected).astype(int)
    x0, x1 = max(0, x - search_radius), min(width, x + search_radius + 1)
    y0, y1 = max(0, y - search_radius), min(height, y + search_radius + 1)
    patch = image[y0:y1, x0:x1]
    if min(patch.shape[:2], default=0) < 18:
        raise RuntimeError("ellipse tube ROI is outside the D435 image")

    blue, green, red = cv2.split(patch)
    red_value = red.astype(np.float32)
    neutral = np.minimum(blue, green).astype(np.float32)
    pale = (
        (red_value >= float(pale_minimum_value))
        & (neutral >= float(pale_neutral_ratio) * np.maximum(red_value, 1.0))
        & (red_value >= 0.82 * green.astype(np.float32))
        & (red_value >= 0.82 * blue.astype(np.float32))
    ).astype(np.uint8) * 255
    pale = cv2.morphologyEx(
        pale,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8),
        iterations=1,
    )
    pale_edges = cv2.Canny(pale, 40, 120)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    image_edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.8), 45, 135)
    pale_neighbourhood = cv2.dilate(
        pale,
        np.ones((3, 3), np.uint8),
        iterations=1,
    )
    edges = cv2.bitwise_or(
        pale_edges,
        cv2.bitwise_and(image_edges, pale_neighbourhood),
    )
    edge_y, edge_x = np.nonzero(edges)
    if edge_x.size < int(minimum_inliers):
        raise RuntimeError(
            "RANSAC ellipse found too few pale tube-rim edge points: "
            f"{edge_x.size}"
        )
    points = np.column_stack(
        [edge_x.astype(np.float32) + x0, edge_y.astype(np.float32) + y0]
    )
    # Do not sample indiscriminately across neighbouring or concentric rims.
    # Boundary-curve clustering is essential here: without it, five RANSAC
    # samples can come from two tubes and still define a plausible but shifted
    # ellipse between them.
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )
    point_groups = []
    for contour in contours:
        local_points = contour.reshape(-1, 2)
        if local_points.shape[0] < int(minimum_inliers):
            continue
        group = local_points.astype(np.float32)
        group[:, 0] += x0
        group[:, 1] += y0
        point_groups.append(group)
    if not point_groups:
        point_groups = [points]

    def valid_geometry(ellipse) -> bool:
        center = np.asarray(ellipse[0], dtype=np.float64)
        axes = np.asarray(ellipse[1], dtype=np.float64)
        if not np.isfinite(center).all() or not np.isfinite(axes).all():
            return False
        semi_minor = 0.5 * float(np.min(axes))
        semi_major = 0.5 * float(np.max(axes))
        if float(np.linalg.norm(center - expected)) > identity_radius:
            return False
        if any(float(np.linalg.norm(center - point)) > limit
               for point, limit in gates):
            return False
        if len(neighbors) and float(np.min(
            np.linalg.norm(neighbors - center, axis=1)
        )) <= float(np.linalg.norm(center - expected)) + identity_margin_px:
            return False
        if semi_minor < 0.65 * minimum_radius:
            return False
        if semi_major > 1.25 * maximum_radius:
            return False
        if semi_major <= 0.0 or semi_minor / semi_major < minimum_axis_ratio:
            return False
        return True

    rng = np.random.default_rng(int(random_seed))
    hypotheses = []
    accepted_hypotheses = 0
    iterations_per_group = max(
        40,
        int(np.ceil(int(ransac_iterations) / len(point_groups))),
    )
    for group in point_groups:
        for _ in range(iterations_per_group):
            indices = rng.choice(group.shape[0], size=5, replace=False)
            try:
                ellipse = cv2.fitEllipseDirect(group[indices].reshape(-1, 1, 2))
            except cv2.error:
                continue
            if not valid_geometry(ellipse):
                continue
            residuals, parameters = _ellipse_point_residuals(group, ellipse)
            inliers = residuals <= float(inlier_threshold_px)
            inlier_count = int(np.count_nonzero(inliers))
            if inlier_count < int(minimum_inliers):
                continue
            coverage = _ellipse_arc_coverage_degrees(parameters[inliers])
            if coverage < float(minimum_arc_coverage_deg):
                continue
            accepted_hypotheses += 1
            center_distance = float(
                np.linalg.norm(np.asarray(ellipse[0], dtype=np.float64) - expected)
            )
            median_residual = float(np.median(residuals[inliers]))
            inlier_ratio = float(inlier_count / group.shape[0])
            score = (
                float(inlier_count)
                + 8.0 * inlier_ratio
                + 0.025 * coverage
                - 0.75 * median_residual
                - 0.50 * center_distance
            )
            hypotheses.append((score, inliers, group))
    if not hypotheses:
        raise RuntimeError(
            "no identity-safe RANSAC ellipse had sufficient rim support"
        )

    # A five-point hypothesis can fit the outer sleeve just inside the size
    # gate, then grow beyond it when refined on all of its rim inliers.  That
    # invalid fit must not hide a supported inner-mouth contour in the same
    # ROI.  Try candidates in score order, validating each *refined* geometry
    # and its original contour support; never reuse an unrefined hypothesis or
    # relax the semantic-slot, size, inlier, or arc gates.
    geometry_rejected = 0
    support_rejected = 0
    fit_failed = 0
    confidence_rejected = 0
    for _, candidate_inliers, candidate_group in sorted(
        hypotheses, key=lambda candidate: candidate[0], reverse=True
    ):
        inlier_points = candidate_group[candidate_inliers]
        if bilateral_rim_only:
            # Fit the two side arcs, excluding top/bottom cap edges which
            # are readily confused with fingers and rack highlights.
            try:
                seed = cv2.fitEllipseAMS(inlier_points.reshape(-1, 1, 2))
            except cv2.error:
                fit_failed += 1
                continue
            angle = np.radians(seed[2])
            half_width = np.hypot(seed[1][0]*np.cos(angle), seed[1][1]*np.sin(angle))/2
            half_height = np.hypot(seed[1][0]*np.sin(angle), seed[1][1]*np.cos(angle))/2
            dx = inlier_points[:, 0] - seed[0][0]
            side_points = []
            for side in (-1, 1):
                points_on_side = inlier_points[side*dx >= .45*half_width]
                if len(points_on_side) < 6 or np.ptp(points_on_side[:, 1]) < .6*half_height:
                    break
                side_points.extend(points_on_side)
            else:
                inlier_points = np.asarray(side_points, dtype=np.float32)
                if len(inlier_points) >= minimum_inliers:
                    try:
                        refined = cv2.fitEllipseAMS(inlier_points.reshape(-1, 1, 2))
                    except cv2.error:
                        fit_failed += 1
                        continue
                    if not valid_geometry(refined):
                        geometry_rejected += 1
                        continue
                    # Use side evidence for all subsequent support checks.
                    candidate_group = inlier_points
                    candidate_inliers = np.ones(len(inlier_points), dtype=bool)
                else:
                    support_rejected += 1
                    continue
            if len(side_points) != len(inlier_points):
                support_rejected += 1
                continue
        try:
            refined = cv2.fitEllipseAMS(inlier_points.reshape(-1, 1, 2))
        except cv2.error:
            fit_failed += 1
            continue
        if not valid_geometry(refined):
            geometry_rejected += 1
            continue
        residuals, parameters = _ellipse_point_residuals(candidate_group, refined)
        inliers = residuals <= float(inlier_threshold_px)
        inlier_count = int(np.count_nonzero(inliers))
        coverage = _ellipse_arc_coverage_degrees(parameters[inliers])
        if inlier_count < int(minimum_inliers) or coverage < float(
            minimum_arc_coverage_deg
        ):
            support_rejected += 1
            continue
        center_score = 1.0 - min(
            float(np.linalg.norm(np.asarray(refined[0]) - expected))
            / identity_radius, 1.0,
        )
        support_score = min(
            inlier_count / max(np.pi * float(np.mean(refined[1])), 1.0), 1.0,
        )
        confidence = float(np.clip(
            0.35 * center_score + 0.35 * min(coverage / 300.0, 1.0)
            + 0.30 * support_score, 0.0, 1.0,
        ))
        if confidence < float(minimum_confidence):
            confidence_rejected += 1
            continue
        best_group = candidate_group
        break
    else:
        raise RuntimeError(
            "no refined identity-safe RANSAC ellipse retained sufficient rim "
            f"support: candidates={accepted_hypotheses}, "
            f"geometry_rejected={geometry_rejected}, "
            f"support_rejected={support_rejected}, fit_failed={fit_failed}, "
            f"confidence_rejected={confidence_rejected}"
        )
    center = np.asarray(refined[0], dtype=np.float64)
    axes = np.asarray(refined[1], dtype=np.float64)
    center_score = 1.0 - min(
        float(np.linalg.norm(center - expected)) / identity_radius,
        1.0,
    )
    coverage_score = min(coverage / 300.0, 1.0)
    support_score = min(
        inlier_count / max(np.pi * float(np.mean(axes)), 1.0),
        1.0,
    )
    confidence = float(
        np.clip(
            0.35 * center_score + 0.35 * coverage_score + 0.30 * support_score,
            0.0,
            1.0,
        )
    )
    return LocalTubeObservation(
        center=(float(center[0]), float(center[1])),
        confidence=confidence,
        candidate_count=accepted_hypotheses,
        radius_px=0.25 * float(axes[0] + axes[1]),
        ellipse_axes_px=(float(axes[0]), float(axes[1])),
        ellipse_angle_deg=float(refined[2]),
        inlier_fraction=float(inlier_count / best_group.shape[0]),
        arc_coverage_deg=float(coverage),
    )


def detect_precise_tube_rim_center(
    image: np.ndarray,
    expected_center: tuple[float, float],
    search_radius_px: int,
    hue_ranges: Sequence[Sequence[int]],
    minimum_saturation: int,
    hough_param1: float,
    hough_param2: float,
    minimum_radius_px: int,
    maximum_radius_px: int,
    identity_radius_px: float | None = None,
    mouth_rim_only: bool = False,
    **ransac_options,
) -> LocalTubeObservation:
    """Return the identity-bounded ROI/RANSAC pale-rim ellipse center."""
    if mouth_rim_only:
        from .mouth_rim import detect_mouth_rim
        return detect_mouth_rim(
            image, expected_center, search_radius_px, hue_ranges,
            minimum_saturation, minimum_radius_px, maximum_radius_px,
            search_radius_px if identity_radius_px is None else identity_radius_px,
            identity_neighbors=ransac_options.get("identity_neighbors", ()),
            identity_margin_px=ransac_options.get("identity_margin_px", 0.0),
            minimum_confidence=ransac_options.get("minimum_confidence", 0.0),
        )
    del hue_ranges, minimum_saturation, hough_param1, hough_param2
    identity_limit = (
        float(search_radius_px)
        if identity_radius_px is None
        else float(identity_radius_px)
    )
    if identity_limit <= 0.0 or identity_limit > float(search_radius_px):
        raise ValueError(
            "identity radius must be positive and no larger than search radius"
        )
    return detect_identity_bounded_ransac_ellipse(
        image,
        expected_center,
        search_radius_px,
        identity_limit,
        minimum_radius_px,
        maximum_radius_px,
        **ransac_options,
    )


def _classify_depth_occupancy(
    slots: Mapping[str, SlotObservation],
    minimum_gap_m: float,
) -> dict[str, bool]:
    names = [name for name, slot in slots.items() if slot.depth_m is not None]
    if len(names) < 12:
        return {name: slot.local_score > 0.25 for name, slot in slots.items()}
    points = np.asarray(
        [[slots[name].tube_center[0], slots[name].tube_center[1], 1.0] for name in names],
        dtype=np.float64,
    )
    depths = np.asarray([slots[name].depth_m for name in names], dtype=np.float64)
    plane, _, _, _ = np.linalg.lstsq(points, depths, rcond=None)
    residuals = depths - points @ plane
    centers = np.asarray(np.percentile(residuals, [25, 75]), dtype=np.float64)
    for _ in range(20):
        labels = np.argmin(abs(residuals[:, None] - centers[None, :]), axis=1)
        updated = centers.copy()
        for cluster in (0, 1):
            if np.any(labels == cluster):
                updated[cluster] = float(np.median(residuals[labels == cluster]))
        if np.allclose(updated, centers):
            break
        centers = updated
    gap = abs(float(centers[1] - centers[0]))
    if gap < minimum_gap_m:
        return {name: slots[name].local_score > 0.25 for name in slots}
    nearer_cluster = int(np.argmin(centers))
    result = {name: False for name in slots}
    for name, label in zip(names, labels):
        result[name] = bool(label == nearer_cluster)
    return result


class WristSceneDetector:
    """Detect fixed-topology racks and refine the requested tube centers.

    Normal V1 observations request both racks.  V2 can pass a private
    ``_observation_box_ids`` list when the source slot is already known; the
    detector then keeps the same projective/grid gates for that rack while
    avoiding an unnecessary registration of the other rack.  A V2 source-only
    pass may also accept the calibrated quad after a strong current-frame
    red-ring support check when dense registration is transiently unavailable.
    The default is deliberately unchanged so archival V1 runs retain the full
    inventory.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        self.last_dense_diagnostics: dict[int, dict[str, Any]] = {}
        # The direct V2 observation path sets this transient context before a
        # detector call.  It lets a registration failure inspect only the
        # requested source opening; normal V1/GUI scans leave it unset.
        self._v2_requested_slot_context: tuple[int, str] | None = None
        self._v2_static_target_overrides: dict[int, dict[str, tuple[Any, ...]]] = {}
        learning = config.get("learning") if isinstance(config, Mapping) else None
        occupancy_settings = (
            learning.get("slot_occupancy")
            if isinstance(learning, Mapping)
            else None
        )
        self.slot_occupancy_learner = SlotOccupancyLearner(occupancy_settings)
        self.learning_candidates = []
        self.registered_frame = None
        self.registered_scene = None
        self.topology = {
            "rows_increase_toward": str(config["rows_increase_toward"]),
            "columns_increase_toward": str(config["columns_increase_toward"]),
        }

    def _observation_box_ids(self) -> tuple[int, ...]:
        """Return validated rack ids for this observation pass."""
        raw = self.config.get("_observation_box_ids", (1, 2))
        if isinstance(raw, (str, bytes)):
            raw = (raw,)
        try:
            values = tuple(dict.fromkeys(int(value) for value in raw))
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "_observation_box_ids must contain rack ids 1 or 2"
            ) from error
        if not values or any(value not in (1, 2) for value in values):
            raise RuntimeError(
                "_observation_box_ids must contain at least one rack id 1 or 2"
            )
        return values

    def detect(self, frame: WristFrame) -> SceneObservation:
        """Return requested logical grids with occupied tube centers."""
        self.last_image_shape = tuple(frame.color.shape[:2])
        self.learning_candidates = []
        self.last_dense_diagnostics = {}
        self._v2_static_target_overrides = {}
        observation_box_ids = self._observation_box_ids()
        configured = self.config.get("box_quadrilaterals_px") or {}
        dense_registered_boxes = set(self.config.get("_registered_dense_boxes", ()))
        structural_registered_boxes = set(self.config.get("_registered_structural_boxes", ()))
        # V2 may accept a strong current-frame red-ring count against the
        # calibrated source grid when perspective registration is transiently
        # unavailable.  Keep this separate from dense registration so the
        # fallback never receives a projective model fitted from incomplete
        # candidates.
        static_geometry_registered_boxes: set[int] = set(
            self.config.get("_registered_static_geometry_boxes", ())
        )
        if configured:
            quads = []
            for box_id in observation_box_ids:
                configured_quad = order_quadrilateral(
                    np.asarray(
                        configured.get(str(box_id), configured.get(box_id)),
                        np.float32,
                    )
                )
                if bool(
                    self.config.get("dynamic_dense_grid_registration", True)
                ):
                    dense_diagnostics: dict[str, Any] = {
                        "configured_quad": configured_quad.copy(),
                    }
                    self.last_dense_diagnostics[box_id] = dense_diagnostics
                    required_boxes = {
                        int(value)
                        for value in self.config.get(
                            "dense_grid_required_boxes", ()
                        )
                    }
                    image_side = str(
                        self.config[
                            f"box_{box_id}_image_side"
                        ]
                    )
                    registration_quad = configured_quad
                    if (
                        box_id == 2
                        and bool(
                            self.config.get("sparse_structure_fallback", False)
                        )
                    ):
                        current_frame_quad = detect_current_rack_quadrilateral(
                            frame.color,
                            image_side=image_side,
                            config=self.config,
                        )
                        if current_frame_quad is not None:
                            registration_quad = current_frame_quad
                            dense_diagnostics["current_frame_quad"] = (
                                current_frame_quad.copy()
                            )
                        else:
                            destination_hints = self.config.get(
                                "destination_detection_quadrilaterals_px", {}
                            )
                            destination_hint = destination_hints.get(
                                str(box_id), destination_hints.get(box_id)
                            )
                            if destination_hint is not None:
                                registration_quad = order_quadrilateral(
                                    np.asarray(destination_hint, np.float32)
                                )
                                dense_diagnostics["fallback_hint_quad"] = (
                                    registration_quad.copy()
                                )
                    yellow_grid = (box_id == 2 and bool(self.config.get(
                        "destination_yellow_grid_enabled", False,
                    )))
                    fitted = None if yellow_grid else _fit_dense_red_tube_grid(
                        frame.color, registration_quad, self.config,
                        diagnostics=dense_diagnostics, image_side=image_side,
                        require_current_roi=box_id in required_boxes,
                    )
                    if fitted is not None:
                        configured_quad, inliers = fitted
                        dense_diagnostics["fitted_quad"] = configured_quad.copy()
                        dense_diagnostics["inliers"] = int(inliers)
                        dense_registered_boxes.add(box_id)
                        print(
                            "D435 current-view dense tube-grid registration: "
                            f"box={box_id} inliers={inliers} "
                            f"strategy={dense_diagnostics.get('selected_strategy')} "
                            f"lattice={dense_diagnostics.get('selected_lattice_size')} "
                            f"opening_support="
                            f"{dense_diagnostics.get('opening_support')}/100",
                            flush=True,
                        )
                    elif (not (box_id == 1 and self.config.get(
                        "source_instance_grid_enabled", False,
                    )) and (yellow_grid or bool(self.config.get(
                        "sparse_structure_fallback", False,
                    )))):
                        try:
                            structural = detect_square_rack_destination(
                                frame.color,
                                registration_quad,
                                dict(
                                    self.config,
                                    _destination_grid_diagnostics=(
                                        dense_diagnostics
                                    ),
                                ),
                                "E5",
                                image_side=image_side,
                            )
                            structural_quad = structural.rack_quadrilateral
                            source_pitch = _median_neighbour_spacing(
                                project_grid_centers(
                                    registration_quad, self.topology
                                )
                            )
                            shift = float(np.linalg.norm(
                                structural_quad.mean(axis=0)
                                - registration_quad.mean(axis=0)
                            ))
                            limit = float(self.config.get(
                                "sparse_structure_max_shift_pitch", 1.5
                            )) * source_pitch
                            confidence_floor = float(self.config.get(
                                "sparse_structure_min_confidence", 0.75
                            ))
                            if (
                                shift > limit
                                or structural.confidence < confidence_floor
                            ):
                                raise RuntimeError(
                                    "sparse rack anchor disagrees with current "
                                    "box identity: shift=%.2f/%.2f px, "
                                    "confidence=%.3f/%.3f"
                                    % (
                                        shift,
                                        limit,
                                        structural.confidence,
                                        confidence_floor,
                                    )
                                )
                        except RuntimeError as error:
                            dense_diagnostics["sparse_structure_error"] = str(error)
                        else:
                            configured_quad = structural_quad
                            structural_registered_boxes.add(box_id)
                            dense_diagnostics["selected_strategy"] = (
                                "sparse-11x11-structure"
                            )
                            dense_diagnostics["fitted_quad"] = structural_quad.copy()
                            dense_diagnostics["structural_confidence"] = float(
                                structural.confidence
                            )
                            dense_diagnostics["structural_corner_count"] = int(
                                getattr(structural, "corner_count", 0)
                            )
                            dense_diagnostics["structural_inlier_count"] = int(
                                getattr(structural, "inlier_count", 0)
                            )
                            print(
                                "D435 current-view sparse structure registration: "
                                "box=%d, confidence=%.3f, shift=%.2f px"
                                % (box_id, structural.confidence, shift),
                                flush=True,
                            )
                    target_context = self._v2_requested_slot_context
                    target_static_requested = bool(
                        self.config.get(
                            "_v2_source_target_static_fallback_enabled", False
                        )
                    ) and len(observation_box_ids) == 1 and (
                        target_context is not None
                        and int(target_context[0]) == int(box_id)
                    )
                    if (
                        fitted is None
                        and (
                            box_id in required_boxes
                            or (
                                box_id == 2
                                and bool(
                                    self.config.get(
                                        "sparse_structure_fallback", False
                                    )
                                )
                            )
                            or target_static_requested
                        )
                        and box_id not in structural_registered_boxes
                    ):
                        static_centers = project_grid_centers(
                            configured_quad,
                            self.topology,
                        )
                        static_spacing = _median_neighbour_spacing(
                            static_centers
                        )
                        static_radius = max(
                            2, int(round(0.38 * static_spacing))
                        )
                        static_hsv = cv2.cvtColor(
                            frame.color, cv2.COLOR_BGR2HSV
                        )
                        static_support = sum(
                            _tube_color_fraction(
                                static_hsv,
                                center,
                                static_radius,
                                self.config["tube_hue_ranges"],
                                int(self.config["tube_min_saturation"]),
                            )
                            >= float(self.config["tube_ring_min_fraction"])
                            for center in static_centers.values()
                        )
                        minimum_support = int(
                            self.config.get(
                                "configured_quad_min_tube_support", 85
                            )
                        )
                        dense_diagnostics["static_support"] = int(static_support)
                        counts = dense_diagnostics.get("candidate_counts", {})
                        source_static_enabled = bool(
                            self.config.get(
                                "_v2_source_static_geometry_fallback_enabled",
                                False,
                            )
                        ) and len(observation_box_ids) == 1
                        source_static_minimum = int(
                            self.config.get(
                                "_v2_source_static_geometry_min_support",
                                minimum_support,
                            )
                        )
                        target_static_enabled = bool(
                            self.config.get(
                                "_v2_source_target_static_fallback_enabled",
                                False,
                            )
                        ) and len(observation_box_ids) == 1
                        target_override = None
                        target_static_reason = None
                        if (
                            target_static_enabled
                            and target_context is not None
                            and int(target_context[0]) == int(box_id)
                        ):
                            target_slot = str(target_context[1]).strip().upper()
                            target_quad = configured_quad
                            current_quad_value = dense_diagnostics.get(
                                "current_frame_quad"
                            )
                            if current_quad_value is not None:
                                current_quad = order_quadrilateral(
                                    np.asarray(current_quad_value, np.float32)
                                )
                                target_spacing = _median_neighbour_spacing(
                                    project_grid_centers(
                                        configured_quad, self.topology
                                    )
                                )
                                target_shift = float(
                                    np.linalg.norm(
                                        current_quad.mean(axis=0)
                                        - configured_quad.mean(axis=0)
                                    )
                                )
                                target_shift_limit = float(
                                    self.config.get(
                                        "_v2_source_target_static_max_shift_pitch_fraction",
                                        1.25,
                                    )
                                ) * target_spacing
                                dense_diagnostics[
                                    "target_static_quad_shift_px"
                                ] = target_shift
                                dense_diagnostics[
                                    "target_static_quad_shift_limit_px"
                                ] = target_shift_limit
                                if target_shift <= target_shift_limit:
                                    target_quad = current_quad
                                else:
                                    target_static_reason = (
                                        "current rack anchor moved beyond target "
                                        "static-grid shift gate"
                                    )
                            if target_static_reason is None:
                                try:
                                    target_centers = project_grid_centers(
                                        target_quad, self.topology
                                    )
                                    expected_target = np.asarray(
                                        target_centers[target_slot],
                                        dtype=np.float64,
                                    )
                                    target_spacing = _median_neighbour_spacing(
                                        target_centers
                                    )
                                    identity_radius = max(
                                        5.0,
                                        float(
                                            self.config.get(
                                                "_v2_source_target_static_identity_pitch_fraction",
                                                0.32,
                                            )
                                        ) * target_spacing,
                                    )
                                    search_radius = max(
                                        8,
                                        int(round(0.52 * target_spacing)),
                                    )
                                    minimum_radius = int(
                                        max(
                                            3,
                                            round(
                                                float(
                                                    self.config.get(
                                                        "tube_min_radius_px", 3
                                                    )
                                                )
                                            ),
                                        )
                                    )
                                    maximum_radius = int(
                                        max(
                                            minimum_radius + 2,
                                            round(
                                                float(
                                                    self.config.get(
                                                        "tube_max_radius_px", 14
                                                    )
                                                )
                                            ),
                                        )
                                    )
                                    candidate_centers = [expected_target]
                                    candidate_confidences = [0.0]
                                    try:
                                        local_circle = (
                                            detect_identity_bounded_hough_circle(
                                                frame.color,
                                                tuple(expected_target),
                                                search_radius,
                                                float(
                                                    self.config.get(
                                                        "tube_hough_param1", 70
                                                    )
                                                ),
                                                float(
                                                    self.config.get(
                                                        "tube_hough_param2", 7
                                                    )
                                                ),
                                                minimum_radius,
                                                maximum_radius,
                                                identity_radius,
                                            )
                                        )
                                    except RuntimeError:
                                        local_circle = None
                                    if local_circle is not None:
                                        candidate_centers.append(
                                            np.asarray(
                                                local_circle.center,
                                                dtype=np.float64,
                                            )
                                        )
                                        candidate_confidences.append(
                                            float(local_circle.confidence)
                                        )
                                    target_min_red = float(
                                        self.config.get(
                                            "_v2_source_target_static_min_red_fraction",
                                            0.50,
                                        )
                                    )
                                    target_strong_red = float(
                                        self.config.get(
                                            "_v2_source_target_static_strong_red_fraction",
                                            0.78,
                                        )
                                    )
                                    target_min_confidence = float(
                                        self.config.get(
                                            "_v2_source_target_static_min_confidence",
                                            0.45,
                                        )
                                    )
                                    best = None
                                    for candidate, confidence in zip(
                                        candidate_centers, candidate_confidences
                                    ):
                                        red_fraction = _tube_color_fraction(
                                            static_hsv,
                                            candidate,
                                            max(2, int(round(0.38 * target_spacing))),
                                            self.config["tube_hue_ranges"],
                                            int(self.config["tube_min_saturation"]),
                                        )
                                        distance = float(
                                            np.linalg.norm(
                                                candidate - expected_target
                                            )
                                        )
                                        score = float(
                                            0.55 * red_fraction
                                            + 0.25
                                            * max(
                                                0.0,
                                                1.0
                                                - distance
                                                / max(identity_radius, 1.0),
                                            )
                                            + 0.20 * float(confidence)
                                        )
                                        if best is None or score > best[0]:
                                            best = (
                                                score,
                                                candidate,
                                                confidence,
                                                red_fraction,
                                            )
                                    if best is None:
                                        raise RuntimeError(
                                            "no target static-grid candidate"
                                        )
                                    _, candidate, confidence, red_fraction = best
                                    if red_fraction < target_min_red or not (
                                        confidence >= target_min_confidence
                                        or red_fraction >= target_strong_red
                                    ):
                                        raise RuntimeError(
                                            "target static-grid red/confidence "
                                            "gate failed: red=%.3f/%.3f, "
                                            "confidence=%.3f/%.3f"
                                            % (
                                                red_fraction,
                                                target_min_red,
                                                confidence,
                                                target_min_confidence,
                                            )
                                        )
                                    target_override = (
                                        np.asarray(candidate, dtype=np.float64),
                                        # Keep the measured local confidence
                                        # honest.  A strong red-ring-only
                                        # acceptance is intentionally allowed
                                        # to retain a zero ellipse score; the
                                        # caller's strong-red gate is the
                                        # evidence that admitted it.
                                        float(confidence),
                                        float(red_fraction),
                                    )
                                    dense_diagnostics[
                                        "target_static_slot"
                                    ] = target_slot
                                    dense_diagnostics[
                                        "target_static_red_fraction"
                                    ] = float(red_fraction)
                                    dense_diagnostics[
                                        "target_static_confidence"
                                    ] = float(confidence)
                                except (
                                    KeyError,
                                    RuntimeError,
                                    TypeError,
                                    ValueError,
                                ) as error:
                                    target_static_reason = str(error)
                        if target_override is not None:
                            # This is a source-only, requested-slot fallback.
                            # Keep all unrelated cells on the calibrated grid;
                            # only the requested center receives the bounded
                            # local measurement.
                            target_slot = str(target_context[1]).strip().upper()
                            self._v2_static_target_overrides.setdefault(
                                int(box_id), {}
                            )[target_slot] = target_override
                            static_geometry_registered_boxes.add(box_id)
                            dense_diagnostics["selected_strategy"] = (
                                "v2-source-target-static-grid"
                            )
                            dense_diagnostics[
                                "target_static_geometry_fallback"
                            ] = True
                            print(
                                "D435 requested-slot static-grid fallback: "
                                f"box={box_id} slot={target_slot} "
                                f"red={target_override[2]:.3f}",
                                flush=True,
                            )
                        elif (
                            source_static_enabled
                            and box_id in observation_box_ids
                            and static_support >= source_static_minimum
                        ):
                            # The calibrated quad is current-frame geometry
                            # only after this conservative red-support gate.
                            # Keep occupancy refinement local to each opening;
                            # do not promote this frame to dense/projective
                            # registration or fit a second global lattice.
                            static_geometry_registered_boxes.add(box_id)
                            dense_diagnostics["selected_strategy"] = (
                                "v2-source-static-grid"
                            )
                            dense_diagnostics["static_geometry_fallback"] = True
                            dense_diagnostics["static_support_threshold"] = (
                                source_static_minimum
                            )
                            print(
                                "D435 source static-grid fallback: "
                                f"box={box_id} support={static_support}/"
                                f"{source_static_minimum}",
                                flush=True,
                            )
                        else:
                            raise RuntimeError(
                                "fresh current-view 10x10 perspective registration "
                                f"failed for box {box_id}; saved coordinates are "
                                "diagnostic only and will not be reused; "
                                f"legacy_support={static_support}/{minimum_support}, "
                                f"candidate_counts={counts}, "
                                f"target_static_error={target_static_reason}, "
                                "sparse_structure_error="
                                f"{dense_diagnostics.get('sparse_structure_error')}; "
                                "source_instance_error="
                                f"{dense_diagnostics.get('source_instance_error')}"
                            )
                quads.append(configured_quad)
            quads_by_box = {
                box_id: quad for box_id, quad in zip(observation_box_ids, quads)
            }
        else:
            quads = find_box_quadrilaterals(
                frame.color,
                float(self.config["grid_min_area_fraction"]),
                float(self.config["grid_max_area_fraction"]),
            )
            quads.sort(key=lambda value: float(value[:, 0].mean()))
            detected_by_box = (
                {1: quads[0], 2: quads[1]}
                if self.config["box_1_image_side"] == "left"
                else {1: quads[1], 2: quads[0]}
            )
            quads_by_box = {
                box_id: detected_by_box[box_id]
                for box_id in observation_box_ids
            }
        gray = cv2.cvtColor(frame.color, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame.color, cv2.COLOR_BGR2HSV)
        configured_display_quads = self.config.get(
            "_display_quadrilaterals_px", {}
        )
        grids = {}
        for box_id, quad in quads_by_box.items():
            if box_id == 1 and self.config.get(
                "source_instance_grid_enabled", False,
            ):
                from .source_rack import fit_source_grid

                diagnostic = self.last_dense_diagnostics.setdefault(box_id, {})
                if "source_instance_grid" in diagnostic:
                    current_quad = np.float32(diagnostic["fitted_quad"])
                else:
                    current_quad, _ = fit_source_grid(
                        frame.color, self.config,
                        str(self.config["box_1_image_side"]), diagnostic,
                    )
                pitch = _median_neighbour_spacing(
                    project_grid_centers(current_quad, self.topology)
                )
                if np.max(np.linalg.norm(current_quad-quad, axis=1)) > .30*pitch:
                    raise RuntimeError(
                        "registered source grid disagrees with current "
                        "boundary-constrained mouths"
                    )
                quad = current_quad
                dense_registered_boxes.add(box_id)
            if box_id == 2 and self.config.get(
                "destination_yellow_grid_enabled", False,
            ):
                from .sparse_rack import fit_yellow_grid

                current_quad, evidence = fit_yellow_grid(frame.color, self.config)
                # Registered rechecks must not inherit a whole-cell error
                # from an earlier accepted model, even if optical flow is stable.
                pitch = _median_neighbour_spacing(
                    project_grid_centers(current_quad, self.topology)
                )
                if (np.max(np.linalg.norm(current_quad - quad, axis=1))
                        > .40 * pitch):
                    raise RuntimeError(
                        "registered yellow grid disagrees with current "
                        "inner boundary"
                    )
                quad = current_quad
                structural_registered_boxes.add(box_id)
                dense_diagnostics = self.last_dense_diagnostics.setdefault(
                    box_id, {},
                )
                dense_diagnostics.update(
                    selected_strategy="sparse-11x11-structure",
                    yellow_grid=evidence, fitted_quad=quad.copy(),
                    structural_confidence=evidence["confidence"],
                    structural_corner_count=evidence["corner_count"],
                    structural_inlier_count=evidence["junction_support_count"],
                )
            projected = project_grid_centers(quad, self.topology)
            spacing = _median_neighbour_spacing(projected)
            radius = max(4, int(round(0.42 * spacing)))
            color_radius = max(2, int(round(0.38 * spacing)))
            initial_color_fractions = {
                name: _tube_color_fraction(
                    hsv,
                    grid_center,
                    color_radius,
                    self.config["tube_hue_ranges"],
                    int(self.config["tube_min_saturation"]),
                )
                for name, grid_center in projected.items()
            }
            tube_slots = {
                name
                for name, fraction in initial_color_fractions.items()
                if fraction >= float(self.config["tube_ring_min_fraction"])
            }
            target_overrides = self._v2_static_target_overrides.get(
                int(box_id), {}
            )
            for target_slot, (_, _, red_fraction) in target_overrides.items():
                initial_color_fractions[target_slot] = max(
                    float(initial_color_fractions.get(target_slot, 0.0)),
                    float(red_fraction),
                )
                if red_fraction >= float(self.config["tube_ring_min_fraction"]):
                    tube_slots.add(target_slot)
            lattice = None
            if (
                str(self.config["occupancy_mode"]) == "tube_color_ring"
                and len(tube_slots) >= int(self.config["tube_lattice_min_candidates"])
                and box_id not in dense_registered_boxes
                and box_id not in static_geometry_registered_boxes
            ):
                lattice = _refine_circular_lattice(
                    gray, projected, quad, self.config
                )
            slots = {}
            for name, grid_center in projected.items():
                if (
                    str(self.config["occupancy_mode"]) == "tube_color_ring"
                    and name in tube_slots
                ):
                    target_override = target_overrides.get(name)
                    if target_override is not None:
                        tube_center = target_override[0]
                        local_score = float(target_override[1])
                    elif lattice is not None:
                        lattice_centers, lattice_confidence = lattice
                        tube_center = lattice_centers[name]
                        local_score = lattice_confidence[name]
                    else:
                        tube_center, local_score = _refine_dark_opening_ellipse_center(
                            gray,
                            grid_center,
                            spacing,
                            float(
                                self.config["tube_center_shift_max_pitch_fraction"]
                            )
                            * spacing,
                        )
                        minimum_center_confidence = float(
                            self.config.get("dense_grid_center_min_confidence", 0.35)
                        )
                        if local_score < minimum_center_confidence:
                            fallback_center, fallback_score = _refine_outer_ring_center(
                                frame.color,
                                grid_center,
                                color_radius,
                                self.config["tube_hue_ranges"],
                                int(self.config["tube_min_saturation"]),
                                float(
                                    self.config[
                                        "tube_center_shift_max_pitch_fraction"
                                    ]
                                )
                                * spacing,
                            )
                            if fallback_score > local_score:
                                tube_center = fallback_center
                                local_score = fallback_score
                elif str(self.config["occupancy_mode"]) == "tube_color_ring":
                    tube_center, local_score = grid_center, 0.0
                else:
                    tube_center, local_score = _refine_local_center(
                        gray, grid_center, radius
                    )
                color_fraction = _tube_color_fraction(
                    hsv,
                    tube_center,
                    color_radius,
                    self.config["tube_hue_ranges"],
                    int(self.config["tube_min_saturation"]),
                )
                slots[name] = SlotObservation(
                    box_id=box_id,
                    slot=name,
                    grid_center=grid_center,
                    tube_center=tube_center,
                    occupied=False,
                    depth_m=_depth_at(frame.depth_m, tube_center),
                    local_score=local_score,
                    tube_color_fraction=color_fraction,
                )
            if (
                str(self.config["occupancy_mode"]) == "tube_color_ring"
                and box_id in dense_registered_boxes
            ):
                measured_centers = {
                    name: slots[name].tube_center for name in tube_slots
                }
                measured_confidences = {
                    name: slots[name].local_score for name in tube_slots
                }
                regularized_centers, center_model = (
                    _regularize_projective_tube_centers(
                        measured_centers,
                        measured_confidences,
                        self.topology,
                        spacing,
                        self.config,
                    )
                )
                appearance_centers, appearance_model = (
                    _refine_centers_with_self_supervised_template(
                        frame.color,
                        regularized_centers,
                        measured_confidences,
                        spacing,
                        self.config,
                    )
                )
                dense_diagnostics = self.last_dense_diagnostics.get(box_id)
                if dense_diagnostics is not None:
                    dense_diagnostics["center_model"] = center_model
                    dense_diagnostics["appearance_model"] = appearance_model
                if int(center_model["model_inliers"]) > 0:
                    print(
                        "D435 tube-center projective regularization: "
                        f"box={box_id} "
                        f"inliers={int(center_model['model_inliers'])}/"
                        f"{int(center_model['model_points'])} "
                        "corrected_outliers="
                        f"{int(center_model['corrected_outliers'])} "
                        "max_residual="
                        f"{float(center_model['maximum_residual_px']):.2f}px",
                        flush=True,
                    )
                if int(appearance_model["template_count"]) > 0:
                    print(
                        "D435 tube-center self-supervised refinement: "
                        f"box={box_id} "
                        f"templates={int(appearance_model['template_count'])} "
                        "accepted="
                        f"{int(appearance_model['accepted_corrections'])}/"
                        f"{int(appearance_model['training_points'])} "
                        "median_shift="
                        f"{float(appearance_model['median_shift_px']):.2f}px "
                        "max_shift="
                        f"{float(appearance_model['maximum_shift_px']):.2f}px",
                        flush=True,
                    )
                model_confidence = min(
                    0.75,
                    0.35
                    + 0.40
                    * float(center_model["model_inliers"])
                    / max(float(center_model["model_points"]), 1.0),
                )
                for name, center in appearance_centers.items():
                    previous = slots[name]
                    color_fraction = _tube_color_fraction(
                        hsv,
                        center,
                        color_radius,
                        self.config["tube_hue_ranges"],
                        int(self.config["tube_min_saturation"]),
                    )
                    center_confidence = float(previous.local_score)
                    if (
                        int(center_model["model_inliers"]) > 0
                        and color_fraction
                        >= float(self.config["tube_ring_min_fraction"])
                    ):
                        # This is not a fabricated local ellipse score: it is
                        # confidence from a 60+ point, eight-row/eight-column
                        # projective model plus independent red-ring support
                        # at this corrected center.
                        center_confidence = max(
                            center_confidence, model_confidence
                        )
                    slots[name] = replace(
                        previous,
                        tube_center=center,
                        depth_m=_depth_at(frame.depth_m, center),
                        local_score=center_confidence,
                        tube_color_fraction=color_fraction,
                    )
            sparse_occupied = None
            if (box_id == 1 and self.config.get(
                "source_instance_grid_enabled", False,
            ) and str(self.config["occupancy_mode"]) == "tube_color_ring"):
                from .sparse_rack import assign_sparse_mouths

                evidence = self.last_dense_diagnostics[box_id][
                    "source_instance_grid"
                ]
                mouths = [
                    {"center": point, "radius_px": radius}
                    for point, radius in zip(
                        evidence["independent_centers"],
                        evidence["independent_radius_px"],
                    )
                ]
                source_centers, assignment = assign_sparse_mouths(
                    projected, mouths, spacing, self.config,
                )
                evidence["assignments"] = assignment["assignments"]
                sparse_occupied = set(source_centers)
                for name, center in source_centers.items():
                    slots[name] = replace(
                        slots[name], tube_center=center,
                        depth_m=_depth_at(frame.depth_m, center),
                    )
            if (
                str(self.config["occupancy_mode"]) == "tube_color_ring"
                and box_id in structural_registered_boxes
            ):
                (
                    sparse_occupied,
                    sparse_centers,
                    sparse_diagnostics,
                ) = _refine_sparse_observation_occupancy(
                    frame.color,
                    projected,
                    initial_color_fractions,
                    spacing,
                    (self.config if box_id == 2 else dict(
                        self.config, observation_sparse_global_matching=False,
                    )),
                    rack_quad=quad,
                )
                dense_diagnostics = self.last_dense_diagnostics.get(box_id)
                if dense_diagnostics is not None:
                    dense_diagnostics["sparse_occupancy"] = sparse_diagnostics
                for name, center in sparse_centers.items():
                    previous = slots[name]
                    color_fraction = _tube_color_fraction(
                        hsv,
                        center,
                        color_radius,
                        self.config["tube_hue_ranges"],
                        int(self.config["tube_min_saturation"]),
                    )
                    slots[name] = replace(
                        previous,
                        tube_center=center,
                        local_score=max(
                            float(previous.local_score),
                            float(color_fraction),
                        ),
                        tube_color_fraction=color_fraction,
                    )
            if str(self.config["occupancy_mode"]) == "tube_color_ring":
                if sparse_occupied is not None:
                    occupied = {
                        name: name in sparse_occupied for name in slots
                    }
                else:
                    occupied = {
                        name: slot.tube_color_fraction
                        >= float(self.config["tube_ring_min_fraction"])
                        for name, slot in slots.items()
                    }
                # A learned slot calibrator may override only weak geometric
                # decisions. Strong red-ring or sparse-structure evidence
                # remains authoritative.
                for name, slot in slots.items():
                    grid_center = projected[name]
                    # The learned appearance patch follows the refined tube
                    # centre when one exists.  A perspective-shifted red rim
                    # otherwise contributes mostly neighbouring-cell pixels,
                    # which makes the offline classifier learn rack geometry
                    # instead of occupancy appearance.
                    patch_center = np.asarray(slot.tube_center, dtype=np.float64)
                    cx, cy = np.rint(patch_center).astype(int)
                    half = max(4, int(round(.48 * spacing)))
                    patch = frame.color[
                        max(0, cy-half):cy+half+1,
                        max(0, cx-half):cx+half+1,
                    ]
                    features = SlotOccupancyLearner.features(
                        slot.tube_color_fraction,
                        slot.local_score,
                        box_id,
                        float(grid_center[0]) / max(frame.color.shape[1], 1),
                        float(grid_center[1]) / max(frame.color.shape[0], 1),
                        patch,
                    )
                    probability = self.slot_occupancy_learner.predict(features)
                    self.learning_candidates.append({
                        "box": int(box_id), "slot": name,
                        "center": list(map(float, grid_center)),
                        "tube_center": list(map(float, slot.tube_center)),
                        "tube_color_fraction": float(slot.tube_color_fraction),
                        "local_score": float(slot.local_score),
                        "features": features.tolist(),
                        "probability": probability,
                        "pseudo_label": bool(occupied[name]),
                        "occupied": None, "reviewed": False,
                    })
                    threshold = float(self.config["tube_ring_min_fraction"])
                    weak = abs(slot.tube_color_fraction - threshold) <= .12
                    # Sparse one-to-one assignment is authoritative. Never
                    # add a second slot for a physical opening via ML.
                    if (sparse_occupied is None and weak
                            and slot.local_score >= .55
                            and self.slot_occupancy_learner.should_override(probability)):
                        occupied[name] = bool(
                            probability >= self.slot_occupancy_learner.threshold
                        )
            else:
                occupied = _classify_depth_occupancy(
                    slots, float(self.config["occupancy_depth_gap_m"])
                )
            slots = {
                name: replace(slot, occupied=occupied[name])
                for name, slot in slots.items()
            }
            local_scores = [slot.local_score for slot in slots.values()]
            display_quad = None
            display_value = configured_display_quads.get(
                str(box_id), configured_display_quads.get(box_id)
            ) if isinstance(configured_display_quads, Mapping) else None
            if display_value is None:
                display_value = self.last_dense_diagnostics.get(box_id, {}).get(
                    "current_frame_quad"
                )
            if display_value is not None:
                candidate_display_quad = np.asarray(
                    display_value, dtype=np.float32
                )
                if candidate_display_quad.shape == (4, 2) and np.isfinite(
                    candidate_display_quad
                ).all():
                    display_quad = order_quadrilateral(candidate_display_quad)
            grids[box_id] = GridObservation(
                box_id=box_id,
                quadrilateral=quad,
                slots=slots,
                confidence=float(np.mean(local_scores)),
                display_quadrilateral=display_quad,
            )
        scene = SceneObservation(grids=grids)
        self.registered_frame = frame.color.copy()
        self.registered_scene = scene
        return scene

    def detect_registered(
        self,
        frame: WristFrame,
        reference: SceneObservation,
    ) -> SceneObservation:
        """Recheck occupancy against a recently fitted rack geometry.

        The arm is stationary during the observation consensus window.  A
        second full red-lattice RANSAC on every median frame is therefore
        redundant and can take longer than the camera window itself.  Reuse
        the *current* quadrilaterals from the first successful fit, disable
        dynamic registration, and still rerun all per-slot colour/ellipse
        checks on the new image.  Callers can fall back to :meth:`detect` if
        this bounded recheck rejects the frame.
        """
        if not isinstance(reference, SceneObservation):
            raise TypeError("registered occupancy reference must be a scene")
        if any(
            diagnostic.get("selected_strategy")
            == "v2-source-target-static-grid"
            for diagnostic in self.last_dense_diagnostics.values()
            if isinstance(diagnostic, Mapping)
        ):
            # A target-only fallback deliberately does not establish a
            # rack-wide optical-flow anchor.  Let the caller run a fresh
            # target-aware detection so two batches cannot silently reuse a
            # stale single-opening measurement.
            raise RuntimeError(
                "target static-grid fallback requires a fresh source recheck"
            )
        if self.registered_frame is None:
            raise RuntimeError("registered recheck has no matching image anchor")
        before = cv2.cvtColor(self.registered_frame, cv2.COLOR_BGR2GRAY)
        after = cv2.cvtColor(frame.color, cv2.COLOR_BGR2GRAY)
        if before.shape != after.shape:
            raise RuntimeError("observation image contract changed")
        current_quads = {}
        current_display_quads = {}
        for box_id, grid in reference.grids.items():
            mask = np.zeros(before.shape, np.uint8)
            cv2.fillConvexPoly(mask, np.rint(grid.quadrilateral).astype(int), 255)
            points = cv2.goodFeaturesToTrack(
                before, maxCorners=160, qualityLevel=.01, minDistance=6, mask=mask
            )
            if points is None or len(points) < 16:
                raise RuntimeError("insufficient rack features for registered recheck")
            moved, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
            if moved is None or status is None:
                raise RuntimeError("rack recheck optical flow failed")
            back, back_status, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None)
            if back is None or back_status is None:
                raise RuntimeError("rack recheck reverse optical flow failed")
            keep = (
                status.ravel().astype(bool) & back_status.ravel().astype(bool)
                & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) <= 1.)
            )
            if np.count_nonzero(keep) < 16:
                raise RuntimeError("rack recheck lost current-frame features")
            transform, inliers = cv2.findHomography(
                points[keep], moved[keep], cv2.RANSAC, 1.5
            )
            if transform is None or np.count_nonzero(inliers) < 12:
                raise RuntimeError("rack recheck geometry lacked consensus")
            quad = cv2.perspectiveTransform(
                np.asarray(grid.quadrilateral, np.float32)[None], transform
            )[0]
            pitch = _median_neighbour_spacing(project_grid_centers(
                grid.quadrilateral, self.topology
            ))
            if np.max(np.linalg.norm(quad-grid.quadrilateral, axis=1)) > .3*pitch:
                raise RuntimeError("rack moved beyond the registered recheck gate")
            current_quads[str(int(box_id))] = quad.tolist()
            if grid.display_quadrilateral is not None:
                display_quad = cv2.perspectiveTransform(
                    np.asarray(grid.display_quadrilateral, np.float32)[None],
                    transform,
                )[0]
                current_display_quads[str(int(box_id))] = display_quad.tolist()
        registered = dict(self.config)
        registered["dynamic_dense_grid_registration"] = False
        # Geometry is already registered from the first accepted median.  The
        # second stationary confirmation still recomputes red occupancy and
        # projective centers, but can skip the appearance-template search;
        # this removes the expensive duplicate template fitting without
        # changing the rack identity or occupancy gates.
        if bool(self.config.get("observation_registered_recheck_fast", False)):
            registered["dense_grid_self_supervised_center_refinement"] = False
        registered["box_quadrilaterals_px"] = current_quads
        if current_display_quads:
            registered["_display_quadrilaterals_px"] = current_display_quads
        # Preserve sparse one-to-one assignment and dense center validation;
        # disabling dynamic registration must not disable either safety gate.
        structural = [box for box, diag in self.last_dense_diagnostics.items()
                      if diag.get("selected_strategy") == "sparse-11x11-structure"]
        if not structural:
            structural = list(self.config.get("_registered_structural_boxes", ()))
        static_geometry = [
            box for box, diag in self.last_dense_diagnostics.items()
            if diag.get("selected_strategy") in {
                "v2-source-static-grid",
                "v2-source-target-static-grid",
            }
        ]
        if not static_geometry:
            static_geometry = list(
                self.config.get("_registered_static_geometry_boxes", ())
            )
        registered["_registered_structural_boxes"] = structural
        registered["_registered_static_geometry_boxes"] = static_geometry
        registered["_registered_dense_boxes"] = [
            box for box in reference.grids
            if box not in structural and box not in static_geometry
        ]
        detector = WristSceneDetector(registered)
        result = detector.detect(frame)
        self.learning_candidates = detector.learning_candidates
        if (self.config.get("source_instance_grid_enabled", False)
                or self.config.get("destination_yellow_grid_enabled", False)):
            # Evidence and the flow anchor must describe the same accepted
            # image as the returned current-frame geometry.
            self.last_dense_diagnostics = detector.last_dense_diagnostics
            self.registered_frame = detector.registered_frame
        return result

    def diagnostic_images(self, frame: WristFrame) -> dict[str, np.ndarray]:
        """Render the latest dense-grid candidates without weakening gates."""
        images: dict[str, np.ndarray] = {}
        palette = (
            (255, 80, 80),
            (80, 255, 80),
            (80, 160, 255),
            (255, 80, 255),
            (0, 255, 255),
        )
        for box_id, diagnostic in self.last_dense_diagnostics.items():
            overlay = frame.color.copy()
            configured_quad = diagnostic.get("configured_quad")
            if configured_quad is not None:
                cv2.polylines(
                    overlay,
                    [np.round(configured_quad).astype(np.int32)],
                    True,
                    (0, 255, 255),
                    2,
                )
            fitted_quad = diagnostic.get("fitted_quad")
            if fitted_quad is not None:
                cv2.polylines(
                    overlay,
                    [np.round(fitted_quad).astype(np.int32)],
                    True,
                    (0, 255, 0),
                    2,
                )
            current_roi = diagnostic.get("current_rack_roi")
            if current_roi is not None:
                x0, y0, x1, y1 = current_roi
                cv2.rectangle(
                    overlay,
                    (int(x0), int(y0)),
                    (int(x1), int(y1)),
                    (255, 255, 0),
                    2,
                )
            labels = []
            for index, (name, points) in enumerate(
                diagnostic.get("candidate_sets", ())
            ):
                color = palette[index % len(palette)]
                for point in points:
                    cv2.circle(
                        overlay,
                        tuple(np.round(point).astype(int)),
                        2,
                        color,
                        -1,
                    )
                labels.append(f"{name}={len(points)}")
            labels.append(
                "selected=%s inliers=%s static=%s/100"
                % (
                    diagnostic.get("selected_strategy"),
                    diagnostic.get("inliers"),
                    diagnostic.get("static_support"),
                )
            )
            for line_index, label in enumerate(labels):
                cv2.putText(
                    overlay,
                    label,
                    (8, 20 + 18 * line_index),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    overlay,
                    label,
                    (8, 20 + 18 * line_index),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
            images[f"box_{box_id}_grid_candidates"] = overlay
            red_mask = diagnostic.get("red_mask")
            if red_mask is not None:
                images[f"box_{box_id}_red_mask"] = red_mask
        return images


def _best_finger_pair(components, stats):
    best = None
    best_score = float("-inf")
    for index, (_, first_label, first_center) in enumerate(components):
        for _, second_label, second_center in components[index + 1:]:
            if first_center[0] < second_center[0]:
                left_label, right_label = first_label, second_label
                left_center, right_center = first_center, second_center
            else:
                left_label, right_label = second_label, first_label
                left_center, right_center = second_center, first_center
            horizontal = float(right_center[0] - left_center[0])
            vertical = abs(float(right_center[1] - left_center[1]))
            if horizontal <= 2.0:
                continue
            left_area = stats[left_label, cv2.CC_STAT_AREA]
            right_area = stats[right_label, cv2.CC_STAT_AREA]
            area_ratio = min(left_area, right_area) / max(left_area, right_area)
            score = 2.0 * area_ratio + horizontal / (vertical + 1.0)
            if score > best_score:
                best = (left_label, right_label)
                best_score = score
    return best


def _inner_tip(points: np.ndarray, side: str, distal_side: str) -> np.ndarray:
    percentile = 10 if distal_side == "top" else 90
    threshold = np.percentile(points[:, 1], percentile)
    distal = (
        points[points[:, 1] <= threshold]
        if distal_side == "top"
        else points[points[:, 1] >= threshold]
    )
    x_percentile = 85 if side == "left" else 15
    x_threshold = np.percentile(distal[:, 0], x_percentile)
    candidates = (
        distal[distal[:, 0] >= x_threshold]
        if side == "left"
        else distal[distal[:, 0] <= x_threshold]
    )
    return np.median(candidates, axis=0).astype(np.float64)


def detect_gripper_center(
    open_image: np.ndarray,
    closed_image: np.ndarray,
    min_component_area: int = 30,
    distal_side: str = "top",
) -> ToolObservation:
    """Extract two moving inner fingertips from the 0.07 m to 0.03 m pair."""
    if open_image.shape != closed_image.shape:
        raise ValueError("open and closed D435 images must have the same shape")
    first = cv2.cvtColor(open_image, cv2.COLOR_BGR2GRAY)
    second = cv2.cvtColor(closed_image, cv2.COLOR_BGR2GRAY)
    difference = cv2.absdiff(first, second)
    threshold = max(12.0, float(np.percentile(difference, 88)))
    mask = np.where(difference >= threshold, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    components = []
    closed_edges = cv2.Canny(second, 40, 120)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_component_area:
            continue
        region = labels == label
        signed_change = float(
            np.mean(second[region].astype(np.float32) - first[region])
        )
        edge_evidence = float(np.mean(closed_edges[region] > 0))
        if signed_change <= 2.0 and edge_evidence < 0.005:
            continue
        components.append((area, label, centroids[label]))
    components.sort(reverse=True, key=lambda item: item[0])
    pair = _best_finger_pair(components[:10], stats)
    if pair is None:
        raise RuntimeError("two symmetric moving gripper fingers were not found")
    left_label, right_label = pair
    left_points = np.column_stack(np.nonzero(labels == left_label))[:, ::-1]
    right_points = np.column_stack(np.nonzero(labels == right_label))[:, ::-1]
    left_tip = _inner_tip(left_points, "left", distal_side)
    right_tip = _inner_tip(right_points, "right", distal_side)
    if left_tip[0] >= right_tip[0]:
        raise RuntimeError("detected gripper finger identities crossed")
    center = 0.5 * (left_tip + right_tip)
    left_area = float(stats[left_label, cv2.CC_STAT_AREA])
    right_area = float(stats[right_label, cv2.CC_STAT_AREA])
    symmetry = min(left_area, right_area) / max(left_area, right_area)
    width = float(np.linalg.norm(right_tip - left_tip))
    vertical = abs(float(left_tip[1] - right_tip[1]))
    alignment = max(0.0, 1.0 - vertical / max(width, 1.0))
    return ToolObservation(
        left_inner_tip=(float(left_tip[0]), float(left_tip[1])),
        right_inner_tip=(float(right_tip[0]), float(right_tip[1])),
        center=(float(center[0]), float(center[1])),
        confidence=float(np.clip(0.55 * symmetry + 0.45 * alignment, 0.0, 1.0)),
    )


def detect_dark_gripper_center(
    image: np.ndarray,
    minimum_area: int = 500,
    maximum_value: int = 130,
    maximum_saturation: int = 255,
    search_top_fraction: float = 0.40,
    reject_red_min_saturation: int = 80,
    minimum_tip_y_fraction: float = 0.40,
    maximum_tip_width_fraction: float = 0.035,
    maximum_tip_width_px: float | None = None,
    maximum_tip_y_difference_fraction: float = 0.08,
    maximum_jaw_gap_px: float | None = None,
    left_tip_x_range_px: tuple[float, float] | None = None,
    right_tip_x_range_px: tuple[float, float] | None = None,
    allow_tip_above_search_band: bool = False,
) -> ToolObservation:
    """Detect the inner reference points of two dark multi-finger jaws.

    A four-finger replacement has two fingers on each moving jaw.  Treating
    the largest bottom-connected dark blob as one finger is unreliable: the
    image border, worktop seams, and the black rack edge can all join that
    blob.  Instead, retain dark columns with a long vertical run in the
    central jaw search area.  The inner columns of the left and right run
    groups define the projected grasp axis regardless of whether the two
    fingers on one jaw are visually separate or overlap in perspective.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("gripper image must be one BGR frame")
    height, width = image.shape[:2]
    if not 0.0 <= float(search_top_fraction) < 1.0:
        raise ValueError("gripper search-top fraction must be in [0, 1)")
    if not float(search_top_fraction) <= float(minimum_tip_y_fraction) < 1.0:
        raise ValueError(
            "gripper minimum-tip Y fraction must be between the search top "
            "and the image bottom"
        )
    if not 0.005 <= float(maximum_tip_width_fraction) <= 0.15:
        raise ValueError(
            "gripper maximum-tip width fraction must be in [0.005, 0.15]"
        )
    if maximum_tip_width_px is not None and not (
        2.0 <= float(maximum_tip_width_px) <= float(width)
    ):
        raise ValueError("gripper maximum-tip width must be within image width")
    if not 0.01 <= float(maximum_tip_y_difference_fraction) <= 0.25:
        raise ValueError(
            "gripper maximum-tip Y difference fraction must be in [0.01, 0.25]"
        )
    if maximum_jaw_gap_px is not None and not 0.0 < float(maximum_jaw_gap_px) < width:
        raise ValueError("gripper maximum jaw gap must be within image width")
    for tip_range in (left_tip_x_range_px, right_tip_x_range_px):
        if tip_range is not None and not (
            len(tip_range) == 2
            and 0.0 <= float(tip_range[0]) < float(tip_range[1]) < width
        ):
            raise ValueError("gripper tip X range must lie within image width")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # The red rack contains ten aligned rows of dark, saturated tube holes.
    # At close range morphology can join those holes into two long vertical
    # runs that look like jaw shafts.  Reject only saturated red pixels; black
    # fingers and their blue specular highlights remain eligible.
    red_like = (
        ((hsv[..., 0] <= 18) | (hsv[..., 0] >= 162))
        & (hsv[..., 1] >= int(reject_red_min_saturation))
        # Red reflections can make a nearly black finger appear saturated.
        # Preserve those dark pixels while excluding the brighter rack rim.
        & (hsv[..., 2] > 40)
    )
    mask = np.where(
        (hsv[..., 2] <= int(maximum_value))
        & (hsv[..., 1] <= int(maximum_saturation)),
        255,
        0,
    ).astype(np.uint8)
    mask = np.where(
        red_like,
        0,
        mask,
    ).astype(np.uint8)
    search_start = int(round(height * float(search_top_fraction)))
    minimum_tip_y = int(round(height * float(minimum_tip_y_fraction)))
    mask[:search_start] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    def longest_vertical_runs(x0: int, x1: int):
        runs = []
        minimum_run = max(8, int(round(0.08 * height)))
        for x in range(x0, x1):
            column = mask[:, x] > 0
            transitions = np.diff(
                np.concatenate(([False], column, [False])).astype(np.int8)
            )
            starts = np.flatnonzero(transitions == 1)
            ends = np.flatnonzero(transitions == -1)
            if starts.size == 0:
                continue
            lengths = ends - starts
            eligible = np.flatnonzero(starts >= minimum_tip_y)
            if eligible.size == 0:
                continue
            index = int(eligible[int(np.argmax(lengths[eligible]))])
            if int(lengths[index]) >= minimum_run:
                runs.append(
                    (
                        int(x),
                        int(starts[index]),
                        int(ends[index]),
                        int(lengths[index]),
                    )
                )
        if not runs:
            return []
        # A broad dark rack edge may provide a short run in every column.
        # Compare with the longest run on this side so the projecting finger
        # shafts remain while horizontal background bands are discarded.
        relative_minimum = max(
            minimum_run,
            int(round(0.45 * max(run[3] for run in runs))),
        )
        return [run for run in runs if run[3] >= relative_minimum]

    def group_runs(runs):
        groups = []
        for run in runs:
            if not groups or run[0] > groups[-1][-1][0] + 2:
                groups.append([])
            groups[-1].append(run)
        minimum_columns = max(2, int(round(0.005 * width)))
        return [group for group in groups if len(group) >= minimum_columns]

    def jaw_candidates(side: str):
        half_width = int(round(0.24 * width))
        if side == "left":
            x0, x1 = width // 2 - half_width, width // 2
        else:
            x0, x1 = width // 2, width // 2 + half_width
        side_runs = longest_vertical_runs(max(0, x0), min(width, x1))
        permitted_range = (
            left_tip_x_range_px if side == "left" else right_tip_x_range_px
        )
        if permitted_range is not None:
            # Crop runs before grouping: at a close view the left finger can
            # join the dark rack edge into one wide group. Its inner-tip X
            # may still lie in range, but the group's width is not a finger.
            side_runs = [
                run for run in side_runs
                if float(permitted_range[0]) <= run[0] <= float(permitted_range[1])
            ]
        groups = group_runs(side_runs)
        if not groups:
            return None

        candidates = []
        maximum_tip_width = (
            float(maximum_tip_width_px)
            if maximum_tip_width_px is not None
            else max(
            # Preserve compatibility with the lower-resolution two-finger
            # fixture, whose rectangular synthetic shaft is 21 px wide.
            # At 640 px the configured fraction remains stricter than the
            # roughly 28--42 px shoulder seen in the hardware failure.
            24.0,
                float(width) * float(maximum_tip_width_fraction),
            )
        )
        tip_band_height = max(4.0, 0.025 * float(height))
        for group in groups:
            xs = np.asarray([run[0] for run in group], dtype=np.float64)
            starts = np.asarray([run[1] for run in group], dtype=np.float64)
            lengths = np.asarray([run[3] for run in group], dtype=np.float64)
            # The shaft and its much lower shoulder can be connected in the
            # mask. Measure the distal cap before choosing the inner columns;
            # otherwise a right-jaw percentile lands on the shoulder and
            # incorrectly rejects the entire narrow shaft as too wide.
            distal = starts <= float(np.min(starts)) + tip_band_height
            if np.count_nonzero(distal) < max(2, int(round(0.005 * width))):
                continue
            xs, starts, lengths = xs[distal], starts[distal], lengths[distal]
            percentile = 75.0 if side == "left" else 25.0
            boundary = float(np.percentile(xs, percentile))
            inner = xs >= boundary if side == "left" else xs <= boundary
            # Use the median of several inner columns instead of one extreme
            # pixel, which is sensitive to specular blue highlights on the
            # new black fingers.
            reference = np.asarray(
                [float(np.median(xs[inner])), float(np.median(starts[inner]))],
                dtype=np.float64,
            )
            permitted_x = (
                left_tip_x_range_px if side == "left" else right_tip_x_range_px
            )
            if permitted_x is not None and not (
                float(permitted_x[0]) <= reference[0] <= float(permitted_x[1])
            ):
                continue
            support = float(np.median(lengths[inner]))

            # At the distal end a real finger is a narrow shaft.  The broad
            # jaw shoulder also contains long dark vertical runs, but many
            # adjacent columns begin at nearly the same, much lower Y.  Limit
            # the horizontal span of columns which begin in the tip band so
            # that exposure changes cannot switch the reference from the
            # narrow fingertip to that shoulder.
            near_tip = starts <= reference[1] + tip_band_height
            tip_xs = xs[near_tip]
            if tip_xs.size < 2:
                continue
            tip_width = float(np.max(tip_xs) - np.min(tip_xs) + 1.0)
            if tip_width > maximum_tip_width:
                continue
            candidates.append((reference, support, tip_width))
        if not candidates:
            return []
        return candidates

    left_candidates = jaw_candidates("left")
    right_candidates = jaw_candidates("right")
    if left_candidates is None or right_candidates is None:
        # Retain the old connected-component path as a compatibility fallback
        # for close crops where too little vertical finger shaft is visible.
        left_candidates = right_candidates = None
    elif not left_candidates or not right_candidates:
        missing_side = "left" if not left_candidates else "right"
        raise RuntimeError(
            f"slender {missing_side} gripper fingertip shaft not found"
        )

    if left_candidates is not None and right_candidates is not None:
        maximum_y_difference = (
            float(height) * float(maximum_tip_y_difference_fraction)
        )
        pairs = []
        for left_candidate in left_candidates:
            for right_candidate in right_candidates:
                left_reference, left_candidate_support, left_tip_width = (
                    left_candidate
                )
                right_reference, right_candidate_support, right_tip_width = (
                    right_candidate
                )
                if left_reference[0] >= right_reference[0]:
                    continue
                y_difference = abs(
                    float(left_reference[1] - right_reference[1])
                )
                if y_difference > maximum_y_difference:
                    continue
                center_offset = abs(
                    0.5 * float(left_reference[0] + right_reference[0])
                    - 0.5 * float(width)
                )
                jaw_gap = float(right_reference[0] - left_reference[0])
                if maximum_jaw_gap_px is not None and jaw_gap > float(
                    maximum_jaw_gap_px
                ):
                    continue
                # Prefer a vertically aligned pair of high, narrow distal
                # shafts on the two inner jaw edges. Support and centrality
                # only break close ties; they must never make a lower, wider
                # shoulder outrank a fingertip.
                score = (
                    4.0 * y_difference
                    + 0.35
                    * 0.5
                    * float(left_reference[1] + right_reference[1])
                    + 1.5 * float(left_tip_width + right_tip_width)
                    + 0.50 * jaw_gap
                    + 0.10 * center_offset
                    - 0.03
                    * float(left_candidate_support + right_candidate_support)
                )
                pairs.append(
                    (
                        score,
                        left_reference,
                        right_reference,
                        left_candidate_support,
                        right_candidate_support,
                    )
                )
        if not pairs:
            raise RuntimeError(
                "no vertically aligned pair of slender gripper fingertips "
                "within the configured jaw gap found"
            )
        (
            _,
            left_tip,
            right_tip,
            left_support,
            right_support,
        ) = min(pairs, key=lambda item: item[0])
        if left_tip[0] >= right_tip[0]:
            raise RuntimeError("dark gripper jaw identities crossed")
        center = 0.5 * (left_tip + right_tip)
        width_px = float(np.linalg.norm(right_tip - left_tip))
        vertical = abs(float(left_tip[1] - right_tip[1]))
        symmetry = min(left_support, right_support) / max(
            left_support, right_support
        )
        alignment = max(0.0, 1.0 - vertical / max(width_px, 1.0))
        return ToolObservation(
            left_inner_tip=(float(left_tip[0]), float(left_tip[1])),
            right_inner_tip=(float(right_tip[0]), float(right_tip[1])),
            center=(float(center[0]), float(center[1])),
            confidence=float(
                np.clip(0.50 * symmetry + 0.50 * alignment, 0.0, 1.0)
            ),
        )

    tips = []
    areas = []
    for side, (x0, x1) in (
        ("left", (0, width // 2)),
        ("right", (width // 2, width)),
    ):
        region = mask[:, x0:x1]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(region)
        candidates = []
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < int(minimum_area):
                continue
            y = int(stats[label, cv2.CC_STAT_TOP])
            component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
            if y + component_height < height - 2:
                continue
            candidates.append((area, label))
        if not candidates:
            raise RuntimeError(f"bottom-connected {side} gripper finger not found")
        area, label = max(candidates)
        yy, xx = np.nonzero(labels == label)
        points = np.column_stack([xx + x0, yy])
        tip = _inner_tip(points, side, "top")
        if float(tip[1]) < float(minimum_tip_y) and not allow_tip_above_search_band:
            raise RuntimeError(
                f"bottom-connected {side} component starts above the "
                "gripper tip search band"
            )
        tips.append(tip)
        areas.append(float(area))

    left_tip, right_tip = tips
    if left_tip_x_range_px is not None and not (
        float(left_tip_x_range_px[0]) <= left_tip[0]
        <= float(left_tip_x_range_px[1])
    ):
        raise RuntimeError("left gripper finger is outside its fixed image range")
    if right_tip_x_range_px is not None and not (
        float(right_tip_x_range_px[0]) <= right_tip[0]
        <= float(right_tip_x_range_px[1])
    ):
        raise RuntimeError("right gripper finger is outside its fixed image range")
    if left_tip[0] >= right_tip[0]:
        raise RuntimeError("dark gripper finger identities crossed")
    if maximum_jaw_gap_px is not None and (
        right_tip[0] - left_tip[0] > float(maximum_jaw_gap_px)
    ):
        raise RuntimeError("dark gripper finger gap exceeds configured maximum")
    center = 0.5 * (left_tip + right_tip)
    width_px = float(np.linalg.norm(right_tip - left_tip))
    vertical = abs(float(left_tip[1] - right_tip[1]))
    symmetry = min(areas) / max(areas)
    alignment = max(0.0, 1.0 - vertical / max(width_px, 1.0))
    return ToolObservation(
        left_inner_tip=(float(left_tip[0]), float(left_tip[1])),
        right_inner_tip=(float(right_tip[0]), float(right_tip[1])),
        center=(float(center[0]), float(center[1])),
        confidence=float(np.clip(0.50 * symmetry + 0.50 * alignment, 0.0, 1.0)),
    )
