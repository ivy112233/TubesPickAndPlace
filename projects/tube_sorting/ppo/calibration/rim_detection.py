# Pure detector from wrist_tube_sorter/grasp. See reference.json.
"""Single-frame pale-mouth RANSAC, adapted from the frozen V1.6 perception code.

Only the local detector is retained: no scene registration, temporal consensus,
legacy workflow imports or hardware operations. Coordinates stay in raw pixels.
"""

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class RimObservation:
    center: tuple
    confidence: float
    candidate_count: int
    radius_px: float
    ellipse_axes_px: tuple
    ellipse_angle_deg: float
    inlier_fraction: float
    arc_coverage_deg: float
    diagnostics: dict = field(default_factory=dict)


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
    diagnostics: dict | None = None,
) -> RimObservation:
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
    if diagnostics is not None:
        diagnostics.update(roi=[x0, y0, x1, y1], pale_mask=pale, edges=edges)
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
        raise RuntimeError("No separate mouth-rim contour has sufficient points")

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
        if semi_major > maximum_radius:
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
        for iteration in range(iterations_per_group + 1):
            # A complete tiny contour is often better conditioned than five
            # nearly adjacent integer pixels. Keep it as one deterministic
            # hypothesis, then run the same RANSAC/support/refinement gates.
            indices = (np.arange(group.shape[0]) if iteration == 0 else
                       rng.choice(group.shape[0], size=5, replace=False))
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
    return RimObservation(
        center=(float(center[0]), float(center[1])),
        confidence=confidence,
        candidate_count=accepted_hypotheses,
        radius_px=0.25 * float(axes[0] + axes[1]),
        ellipse_axes_px=(float(axes[0]), float(axes[1])),
        ellipse_angle_deg=float(refined[2]),
        inlier_fraction=float(inlier_count / best_group.shape[0]),
        arc_coverage_deg=float(coverage),
        diagnostics={"roi": [x0, y0, x1, y1], "pale_mask": pale,
                     "edges": edges, "inlier_points_px": best_group[inliers],
                     "median_residual_px": float(np.median(residuals[inliers]))},
    )
