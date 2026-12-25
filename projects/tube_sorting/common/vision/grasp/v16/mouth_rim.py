"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

import cv2

import numpy as np

from .models import LocalTubeObservation

DETECTOR_VERSION = "red_supported_inner_rim_v2"


def lip_support(image, ellipse, hue_ranges, minimum_saturation):
    """Require coloured lip outside the fitted inner rim, across all sides."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rotation = np.radians(ellipse[2])
    axes = np.asarray(ellipse[1]) / 2
    # Sample a bounded radial band, requiring adjacent coloured pixels on
    # each ray. An isolated neighbour/rack pixel cannot provide lip evidence.
    scales = np.linspace(1.08, 1.60, 9)
    xy = (
        np.column_stack([np.cos(angles), np.sin(angles)])[:, None, :]
        * axes
        * scales[None, :, None]
    )
    matrix = np.array(
        [[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]]
    )
    xy = np.round(xy @ matrix.T + ellipse[0]).astype(int)
    inside = (
        (xy[..., 0] >= 0)
        & (xy[..., 0] < image.shape[1])
        & (xy[..., 1] >= 0)
        & (xy[..., 1] < image.shape[0])
    )
    samples = hsv[
        np.clip(xy[..., 1], 0, image.shape[0] - 1),
        np.clip(xy[..., 0], 0, image.shape[1] - 1),
    ]
    red = np.zeros(inside.shape, dtype=bool)
    for lower, upper in hue_ranges:
        red |= (samples[..., 0] >= lower) & (samples[..., 0] <= upper)
    red &= inside & (samples[..., 1] >= minimum_saturation) & (samples[..., 2] >= 40)
    rays = np.any(red[:, :-1] & red[:, 1:], axis=1)
    return float(np.mean(rays)), min(
        float(np.mean(part)) for part in np.array_split(rays, 4)
    )


def detect_mouth_rim(
    image,
    expected_center,
    search_radius_px,
    hue_ranges,
    minimum_saturation,
    minimum_radius_px,
    maximum_radius_px,
    identity_radius_px,
    *,
    identity_neighbors=(),
    identity_margin_px=0.0,
    minimum_confidence=0.0,
):
    """Fit a lip-enclosed inner contour; never fit the pale tube body.

    Saturation sweeps handle the red colour cast on the pale inner lip.
    Closed lumen components or inner holes provide visible rim evidence, while
    the outer coloured support rejects rack rectangles and gripper edges.
    """
    expected = np.asarray(expected_center, dtype=float)
    if expected.shape != (2,) or not np.isfinite(expected).all():
        raise ValueError("mouth reference must contain two finite coordinates")
    x, y = np.round(expected).astype(int)
    radius = int(search_radius_px)
    if (
        not 0 < identity_radius_px <= radius
        or not 0 < minimum_radius_px <= maximum_radius_px
    ):
        raise ValueError("mouth search, identity and radius limits are invalid")
    x0, x1 = max(0, x - radius), min(image.shape[1], x + radius + 1)
    y0, y1 = max(0, y - radius), min(image.shape[0], y + radius + 1)
    patch = image[y0:y1, x0:x1]
    if min(patch.shape[:2], default=0) < 18:
        raise RuntimeError("mouth ROI is outside the image")
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    hue_mask = np.zeros(hue.shape, dtype=bool)
    for lower, upper in hue_ranges:
        hue_mask |= (hue >= lower) & (hue <= upper)
    neighbors = np.asarray(identity_neighbors, dtype=float).reshape(-1, 2)
    candidates = []
    rejections = {}

    def reject(reason):
        rejections[reason] = rejections.get(reason, 0) + 1

    for threshold in (150, 170, 190, 210):
        mask = (
            hue_mask
            & (saturation >= max(threshold, minimum_saturation))
            & (value >= 40)
        ).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(
            mask,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_NONE,
        )
        if hierarchy is None:
            continue
        for index, contour in enumerate(contours):
            if len(contour) < 18:
                reject("insufficient_contour_points")
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            if (
                bx <= 1
                or by <= 1
                or bx + bw >= patch.shape[1] - 1
                or by + bh >= patch.shape[0] - 1
            ):
                reject("clipped_roi_contour")
                continue
            hull = cv2.convexHull(contour)
            if len(hull) < 8:
                reject("insufficient_hull_points")
                continue
            try:
                local_ellipse = cv2.fitEllipseAMS(hull)
            except cv2.error:
                reject("ellipse_fit_failed")
                continue
            center = np.asarray(local_ellipse[0], dtype=float) + [x0, y0]
            axes = np.asarray(local_ellipse[1], dtype=float)
            minor, major = np.sort(axes) / 2
            shift = float(np.linalg.norm(center - expected))
            if (
                not np.isfinite(np.r_[center, axes]).all()
                or shift > identity_radius_px
                or minor < 0.65 * minimum_radius_px
                or major > maximum_radius_px
                or minor / major < 0.60
            ):
                reject("identity_or_size")
                continue
            if (
                len(neighbors)
                and np.min(np.linalg.norm(neighbors - center, axis=1))
                <= shift + identity_margin_px
            ):
                reject("neighbor_identity")
                continue
            area_ratio = cv2.contourArea(hull) / (np.pi * minor * major)
            if not 0.70 <= area_ratio <= 1.25:
                reject("contour_area_ratio")
                continue
            angle = np.radians(local_ellipse[2])
            rotation = np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )
            vertices = hull.reshape(-1, 2) - np.asarray(local_ellipse[0])
            normalized = (vertices @ rotation) / (axes / 2)
            residuals = np.abs(np.linalg.norm(normalized, axis=1) - 1) * minor
            inliers = residuals <= 1.6
            inlier_fraction = float(np.mean(inliers))
            if np.count_nonzero(inliers) < 6 or inlier_fraction < 0.60:
                reject("contour_fit_residual")
                continue
            angles = np.sort(
                np.mod(
                    np.arctan2(normalized[inliers, 1], normalized[inliers, 0]),
                    2 * np.pi,
                )
            )
            largest_gap = np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi]))
            coverage = float(360 - np.degrees(largest_gap))
            if coverage < 210:
                reject("insufficient_real_arc")
                continue
            ellipse = (tuple(center), tuple(axes), float(local_ellipse[2]))
            support, weakest = lip_support(
                patch, local_ellipse, hue_ranges, max(100, minimum_saturation)
            )
            if support < 0.75 or weakest < 0.50:
                reject("colored_lip_band")
                continue
            confidence = float(
                0.55 * support
                + 0.25 * weakest
                + 0.20 * (1 - shift / identity_radius_px)
            )
            if confidence < minimum_confidence:
                reject("minimum_confidence")
                continue
            observation = LocalTubeObservation(
                center=tuple(center),
                raw_center=tuple(center),
                confidence=confidence,
                candidate_count=1,
                radius_px=float(np.mean(axes) / 2),
                ellipse_axes_px=tuple(axes),
                ellipse_angle_deg=ellipse[2],
                inlier_fraction=inlier_fraction,
                arc_coverage_deg=coverage,
            )
            candidates.append(
                (confidence - 0.15 * shift / identity_radius_px, observation)
            )
    if not candidates:
        raise RuntimeError(
            "no lip-supported inner mouth contour; tube body excluded; "
            f"rejections={rejections}"
        )
    return max(candidates, key=lambda item: item[0])[1]


