"""Shared edge-candidate fitting with explicit inner and outer polarity.

The input is the production detector's unchanged edge map. Contiguous contour
windows propose arcs even when a mouth and the rack share one contour. Equal
angle edge support and signed normal contrast distinguish inner and outer
boundaries. Both are geometric candidates, not independently verified labels.
"""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .rim import red_support
from .rim_detection import (
    _ellipse_arc_coverage_degrees,
    _ellipse_point_residuals,
)


def perimeter_samples(ellipse: tuple, count: int = 72) -> tuple:
    """Return equally spaced ellipse parameters and outward unit normals."""
    theta = np.linspace(0, 2 * np.pi, count, endpoint=False)
    semi_axes = np.asarray(ellipse[1], float) / 2
    angle = np.deg2rad(ellipse[2])
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    directions = np.c_[np.cos(theta), np.sin(theta)]
    points = (directions * semi_axes) @ rotation.T + ellipse[0]
    normals = (directions / semi_axes) @ rotation.T
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return points, normals


def measure_candidate(
    image: np.ndarray, edge_points: np.ndarray, ellipse: tuple,
    *, rim_edge: str = "outer", gray: np.ndarray | None = None,
    hsv: np.ndarray | None = None, edge_tree: cKDTree | None = None,
) -> dict:
    """Measure rim evidence, optionally reusing inputs built for this frame and ROI."""
    perimeter, normals = perimeter_samples(ellipse)
    if edge_tree is None:
        distances = np.sqrt(np.sum(
            (perimeter[:, None] - edge_points[None]) ** 2, axis=2,
        )).min(axis=1)
    else:
        distances, _ = edge_tree.query(perimeter, k=1, eps=0)
    if gray is None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def intensities(points: np.ndarray) -> np.ndarray:
        return cv2.remap(
            gray, points[:, 0].astype(np.float32)[None],
            points[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )[0]

    # The bright rim's OUTER edge should be brighter on its inner side.
    # The insert's boundary often has the opposite polarity.
    contrast = intensities(perimeter - 2 * normals) - intensities(
        perimeter + 2 * normals,
    )
    edge_fraction = float(np.mean(distances <= 1.0))
    positive = float(np.mean(contrast > 8))
    negative = float(np.mean(contrast < -8))
    if rim_edge not in ("inner", "outer"):
        raise ValueError("rim_edge must be inner or outer")
    expected_polarity = positive if rim_edge == "outer" else negative
    reversed_polarity = negative if rim_edge == "outer" else positive
    red, weak = red_support(
        image, np.asarray(ellipse[0]), np.asarray(ellipse[1]) / 2,
        np.deg2rad(ellipse[2]), hsv=hsv,
    )
    return {
        "edge_support_fraction": edge_fraction,
        "bright_inside_fraction": positive,
        "bright_outside_fraction": negative,
        "opposite_contrast_fraction": negative,
        "expected_polarity_fraction": expected_polarity,
        "reversed_polarity_fraction": reversed_polarity,
        "red_support_fraction": red,
        "weakest_red_quadrant": weak,
        "score": (.45 * edge_fraction + .25 * expected_polarity - .25 * reversed_polarity
                  + .15 * red + .15 * weak),
    }


def redetect_from_edges(
    image: np.ndarray,
    edges: np.ndarray,
    roi: list[int],
    expected_center: np.ndarray,
    pitch_px: float,
    options: dict,
    *,
    random_seed: int = 0,
    rim_edge: str = "outer",
    hypotheses_per_contour: int = 801,
) -> dict:
    """Rank inner/outer candidates on saved pixels, retaining identity/size gates.

    This function has no tracker, pose, camera, CAN, or motion interface.
    No hand-selected rim points
    or manually specified result centers are used.
    """
    if rim_edge not in ("inner", "outer"):
        raise ValueError("rim_edge must be inner or outer")
    if type(hypotheses_per_contour) is not int or hypotheses_per_contour < 21:
        raise ValueError("at least 21 hypotheses per contour are required")
    if not np.isfinite(pitch_px) or pitch_px < 4:
        raise ValueError("invalid saved pitch")
    expected = np.asarray(expected_center, dtype=float)
    if expected.shape != (2,) or not np.isfinite(expected).all():
        raise ValueError("invalid saved center hint")
    x0, y0, x1, y1 = roi
    if edges.shape != (y1 - y0, x1 - x0):
        raise ValueError("edge map and ROI disagree")
    edge_points = np.column_stack(np.nonzero(edges)[::-1]).astype(np.float32)
    edge_points += [x0, y0]
    if len(edge_points) < options["minimum_inliers"]:
        raise RuntimeError("too few saved edge pixels")
    minimum = max(2., pitch_px * options["minimum_radius_pitch_fraction"])
    maximum = pitch_px * options["maximum_radius_pitch_fraction"]
    identity = pitch_px * options["identity_radius_pitch_fraction"]

    def valid(ellipse: tuple) -> bool:
        values = np.r_[ellipse[0], ellipse[1], ellipse[2]]
        if not np.isfinite(values).all():
            return False
        axes = np.asarray(ellipse[1]) / 2
        if min(axes) < .65 * minimum or max(axes) > maximum:
            return False
        if min(axes) / max(axes) < options["minimum_axis_ratio"]:
            return False
        if np.linalg.norm(np.asarray(ellipse[0]) - expected) > identity:
            return False
        perimeter, _ = perimeter_samples(ellipse)
        return bool(np.all(perimeter >= [x0 + 1, y0 + 1])
                    and np.all(perimeter <= [x1 - 2, y1 - 2]))

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    rng = np.random.default_rng(random_seed)
    ranked = []
    seen = set()
    hypotheses = 0
    for contour_index, contour in enumerate(contours):
        group = contour.reshape(-1, 2).astype(np.float32) + [x0, y0]
        group = group.astype(np.float32)
        if len(group) < options["minimum_inliers"]:
            continue
        window_iterations = min(300, (hypotheses_per_contour - 1) // 2)
        for iteration in range(hypotheses_per_contour):
            if iteration == 0:
                sample = group
            elif iteration <= window_iterations:
                length = [12, 20, 30, 40, 60, 80][iteration % 6]
                indices = (np.arange(length) + (iteration // 6) * 7) % len(group)
                sample = group[indices]
            else:
                sample = group[rng.choice(len(group), 5, replace=False)]
            try:
                ellipse = cv2.fitEllipseDirect(sample.reshape(-1, 1, 2))
                for _ in range(2):
                    if not valid(ellipse):
                        break
                    residuals, _ = _ellipse_point_residuals(group, ellipse)
                    inliers = residuals <= 1.2
                    if inliers.sum() < options["minimum_inliers"]:
                        break
                    ellipse = cv2.fitEllipseAMS(group[inliers].reshape(-1, 1, 2))
                else:
                    if not valid(ellipse):
                        continue
                    key = tuple(np.round(np.r_[ellipse[0], ellipse[1], ellipse[2]], 2))
                    if key in seen:
                        continue
                    seen.add(key)
                    residuals, parameters = _ellipse_point_residuals(group, ellipse)
                    inliers = residuals <= 1.2
                    coverage = _ellipse_arc_coverage_degrees(parameters[inliers])
                    if (inliers.sum() < options["minimum_inliers"]
                            or coverage < options["minimum_arc_coverage_deg"]):
                        continue
                    hypotheses += 1
                    evidence = measure_candidate(image, edge_points, ellipse,
                                                 rim_edge=rim_edge)
                    contour_fraction = float(inliers.mean())
                    rejected = []
                    for field, threshold in (
                        ("edge_support_fraction", .80 if rim_edge == "inner" else .60),
                        ("expected_polarity_fraction", .55),
                        ("red_support_fraction", options["minimum_red_support"]),
                        ("weakest_red_quadrant", options["minimum_red_quadrant_support"]),
                    ):
                        if evidence[field] < threshold:
                            rejected.append(field)
                    if evidence["reversed_polarity_fraction"] > .25:
                        rejected.append("reversed_polarity_fraction")
                    if rim_edge == "inner":
                        if contour_fraction < .75:
                            rejected.append("contour_inlier_fraction")
                        if coverage < 280:
                            rejected.append("inner_arc_coverage")
                    ranked.append({
                        "ellipse": ellipse, "contour_index": contour_index,
                        "contour_points": len(group),
                        "inlier_count": int(inliers.sum()),
                        "contour_inlier_fraction": contour_fraction,
                        "arc_coverage_deg": coverage,
                        "inlier_points_px": group[inliers].tolist(),
                        **evidence, "rejected_by": rejected,
                    })
            except cv2.error:
                continue
    ranked.sort(key=lambda item: item["score"], reverse=True)
    accepted = [item for item in ranked if not item["rejected_by"]]
    return {
        "selected": accepted[0] if accepted else None,
        "candidates": ranked, "hypotheses": hypotheses,
        "accepted_count": len(accepted),
        "parameters": {
            "rim_edge": rim_edge,
            "hypotheses_per_contour": hypotheses_per_contour,
            "random_seed": random_seed, "refinement_inlier_px": 1.2,
            "perimeter_samples": 72, "edge_distance_px": 1.,
            "contrast_offset_px": 2., "contrast_threshold_gray": 8.,
            "minimum_edge_support": .80 if rim_edge == "inner" else .60,
            "minimum_expected_polarity": .55,
            "maximum_reversed_polarity": .25,
            "minimum_contour_inlier_fraction": .75 if rim_edge == "inner" else None,
            "minimum_inner_coverage_deg": 280 if rim_edge == "inner" else None,
            "score_weights": {"edge": .45, "expected_polarity": .25,
                              "reversed_polarity": -.25, "red": .15, "weak_red": .15},
            "production_options": options,
        },
    }
