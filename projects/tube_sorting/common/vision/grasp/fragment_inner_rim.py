"""Whole-inner-rim fitting across disconnected edge fragments."""

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .edge_rim_experiment import measure_candidate, perimeter_samples
from .rim_detection import _ellipse_arc_coverage_degrees, _ellipse_point_residuals

MINIMUM_EDGE_SUPPORT = .60
MINIMUM_ARC_COVERAGE_DEG = 180.
POOLED_HYPOTHESES = 1000


def fit_inner_fragments(image: np.ndarray, edges: np.ndarray, roi: list,
                        hint, pitch: float, options: dict, *, iterations: int = POOLED_HYPOTHESES) -> dict:
    """Fit one ellipse to pooled inner-polarity edges, independent of connectivity."""
    hint = np.asarray(hint, float)
    if hint.shape != (2,) or not np.isfinite(hint).all() or not np.isfinite(pitch) or pitch < 4:
        raise ValueError("Invalid target hint or pitch")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("Iterations must be a positive integer")
    identity_fraction = options["identity_radius_pitch_fraction"]
    minimum_edge_support = options.get("minimum_edge_support_fraction", MINIMUM_EDGE_SUPPORT)
    x0, y0, x1, y1 = roi
    if edges.shape != (y1 - y0, x1 - x0):
        raise ValueError("Edge map and ROI disagree")
    all_points = np.column_stack(np.nonzero(edges)[::-1]).astype(np.float32) + [x0, y0]
    if len(all_points) < options["minimum_inliers"]:
        raise ValueError("Too few edge pixels")
    vectors = all_points - hint
    radius = np.linalg.norm(vectors, axis=1)
    normals = vectors / np.maximum(radius[:, None], 1e-8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def sample(points):
        return cv2.remap(gray, points[:, 0].astype(np.float32)[None],
                         points[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)[0]

    # Choose inward-dark / outward-bright edges from ALL fragments. Radial
    # selection is only a proposal around the original bounded search hint.
    contrast = sample(all_points + 2 * normals) - sample(all_points - 2 * normals)
    mask = ((contrast > 8) & (radius > 3)
            & (radius < pitch * (options["maximum_radius_pitch_fraction"]
                                 + identity_fraction) + 2))
    pool = all_points[mask].astype(np.float32)
    if len(pool) < options["minimum_inliers"]:
        raise ValueError("Too few inner-polarity pixels")
    _, labels = cv2.connectedComponents((edges > 0).astype(np.uint8))
    indices = np.rint(pool - [x0, y0]).astype(int)
    fragment_ids = labels[indices[:, 1], indices[:, 0]]

    # Hundreds of candidates share these exact pixels. Never reuse across frames.
    edge_tree = cKDTree(all_points)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    minimum_radius = .65 * max(2., pitch * options["minimum_radius_pitch_fraction"])
    maximum_radius = pitch * options["maximum_radius_pitch_fraction"]

    def valid(ellipse):
        (cx, cy), (width, height), angle = ellipse
        if not all(map(math.isfinite, (cx, cy, width, height, angle))):
            return False
        minor, major = min(width, height) / 2, max(width, height) / 2
        if (minor < minimum_radius or major > maximum_radius
                or minor / major < options["minimum_axis_ratio"]
                or np.linalg.norm(np.asarray(ellipse[0]) - hint) > pitch * identity_fraction):
            return False
        # If the enclosing circle fits, all 72 perimeter samples fit. For
        # boundary cases retain the original sampled test for rotated ellipses.
        if x0 + 1 + major < cx < x1 - 2 - major and y0 + 1 + major < cy < y1 - 2 - major:
            return True
        perimeter, _ = perimeter_samples(ellipse)
        return bool(np.all(perimeter >= [x0 + 1, y0 + 1]) and np.all(perimeter <= [x1 - 2, y1 - 2]))

    # Overlapping annuli at nearby provisional centres keep disconnected
    # arcs together without requiring a circular final fit. Sobel direction
    # is a soft sampling preference, not a hard point rejection.
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    pixels = np.rint(pool).astype(int)
    gradients = np.column_stack((gradient_x[pixels[:, 1], pixels[:, 0]],
                                 gradient_y[pixels[:, 1], pixels[:, 0]]))
    gradients /= np.maximum(np.linalg.norm(gradients, axis=1)[:, None], 1e-6)
    groups = []
    band = max(1.5, .10 * pitch)
    for dx in (-.20, 0., .20):
        for dy in (-.20, 0., .20):
            origin = hint + pitch * np.array([dx, dy])
            vectors = pool - origin
            radii = np.linalg.norm(vectors, axis=1)
            directions = vectors / np.maximum(radii[:, None], 1e-6)
            alignment = np.maximum(0., np.sum(gradients * directions, axis=1))
            sectors = (np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2 * np.pi)
                       * 12 / (2 * np.pi)).astype(int)
            for radius_fraction in np.linspace(.16, .48, 7):
                error = np.abs(radii - pitch * radius_fraction)
                indices = np.flatnonzero(error <= band)
                occupied = np.unique(sectors[indices])
                if len(indices) < options["minimum_inliers"] or len(occupied) < 5:
                    continue
                weights = (.15 + alignment ** 2) * np.exp(-.5 * (error / band) ** 2)
                groups.append((indices, occupied, sectors, weights))

    rng = np.random.default_rng(0)
    candidates, seen = [], set()
    guided_attempts = 0
    for iteration in range(iterations):
        if groups and iteration % 4 != 0:
            group_index = guided_attempts % len(groups)
            indices, occupied, sectors, weights = groups[group_index]
            if guided_attempts < len(groups):
                sample_points = pool[indices]
            else:
                # Five different angle sectors constrain the whole opening;
                # fragment labels deliberately do not restrict membership.
                chosen = rng.choice(occupied, 5, replace=False)
                selected_indices = []
                for sector in chosen:
                    available = indices[sectors[indices] == sector]
                    probability = weights[available]
                    selected_indices.append(rng.choice(available, p=probability / probability.sum()))
                sample_points = pool[selected_indices]
            guided_attempts += 1
        else:
            # Retain unguided proposals for strong perspective or hint error.
            sample_points = pool if iteration == 0 else pool[rng.choice(len(pool), 5, replace=False)]
        try:
            ellipse = cv2.fitEllipseDirect(sample_points.reshape(-1, 1, 2))
            for _ in range(3):
                if not valid(ellipse):
                    break
                residuals, _ = _ellipse_point_residuals(pool, ellipse)
                inliers = residuals <= 1.2
                if inliers.sum() < options["minimum_inliers"]:
                    break
                ellipse = cv2.fitEllipseAMS(pool[inliers].reshape(-1, 1, 2))
            else:
                if not valid(ellipse):
                    continue
                residuals, angles = _ellipse_point_residuals(pool, ellipse)
                inliers = residuals <= 1.2
                coverage = _ellipse_arc_coverage_degrees(angles[inliers])
                if inliers.sum() < options["minimum_inliers"] or coverage < MINIMUM_ARC_COVERAGE_DEG:
                    continue
                key = tuple(np.round(np.r_[ellipse[0], ellipse[1], ellipse[2]], 2))
                if key in seen:
                    continue
                seen.add(key)
                evidence = measure_candidate(image, all_points, ellipse, rim_edge="inner",
                                             gray=gray, hsv=hsv, edge_tree=edge_tree)
                legacy_failures = []
                for field, threshold in (("edge_support_fraction", minimum_edge_support), ("expected_polarity_fraction", .55),
                                         ("red_support_fraction", options["minimum_red_support"]),
                                         ("weakest_red_quadrant", options["minimum_red_quadrant_support"])):
                    if evidence[field] < threshold:
                        legacy_failures.append(field)
                if evidence["reversed_polarity_fraction"] > .25:
                    legacy_failures.append("reversed_polarity_fraction")
                candidates.append({"ellipse": ellipse, "inlier_points_px": pool[inliers],
                    "inlier_count": int(inliers.sum()), "arc_coverage_deg": coverage,
                    "pool_inlier_fraction": float(inliers.mean()),
                    "supporting_fragments": sorted(set(fragment_ids[inliers].tolist())),
                    "rejected_by": legacy_failures,
                    "existing_evidence_gate_failures": legacy_failures, **evidence})
        except cv2.error:
            continue
    candidates.sort(key=lambda candidate: (candidate["score"], candidate["inlier_count"]), reverse=True)
    accepted = [candidate for candidate in candidates if not candidate["rejected_by"]]
    return {"fitted_candidate": candidates[0] if candidates else None,
            "selected": accepted[0] if accepted else None,
            "accepted_count": len(accepted), "hypotheses": len(candidates),
            "minimum_edge_support_fraction": minimum_edge_support,
            "minimum_arc_coverage_deg": MINIMUM_ARC_COVERAGE_DEG,
            "candidates": candidates, "inner_edge_points_px": pool, "all_edge_points_px": all_points,
            "fragment_labels": fragment_ids, "iterations": iterations,
            "guided_attempts": guided_attempts, "uniform_attempts": iterations - guided_attempts,
            "guided_groups": len(groups), "identity_radius_pitch_fraction": identity_fraction,
            "minimum_red_support": options["minimum_red_support"],
            "minimum_red_quadrant_support": options["minimum_red_quadrant_support"],
            "grouping": "overlapping radial groups, gradient-weighted angular sampling across fragments",
            "target_identity_verified": False}
