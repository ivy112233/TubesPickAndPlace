"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from itertools import combinations

import numpy as np

def contour_groups(centers, axes, widths, eligible, center_spread, size_spread):
    """Return consistent groups, largest first, without chaining two shapes.

    Input contains at most five stopped-camera frames, one result per frame.
    Every pair must agree, then every member must pass the group's median
    gate. Axes are sorted so a 180-degree angle/axis encoding change cannot
    split the same ellipse. All contours must already have real rim support.
    """
    centers = np.asarray(centers, dtype=float)
    axes = np.sort(np.asarray(axes, dtype=float), axis=1)
    widths = np.asarray(widths, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    if not (0 < center_spread <= 20 and 0 < size_spread <= 20):
        raise ValueError("mouth consensus spread limits must be in (0, 20]")
    eligible &= (
        np.isfinite(centers).all(axis=1)
        & np.isfinite(axes).all(axis=1)
        & (axes > 0).all(axis=1)
        & np.isfinite(widths)
        & (widths > 0)
    )
    indices = np.flatnonzero(eligible).tolist()
    if len(indices) > 5:
        raise ValueError("mouth consensus requires at most five independent frames")
    groups = []
    for count in range(len(indices), 0, -1):
        for group in combinations(indices, count):
            ix = list(group)
            c, a, w = centers[ix], axes[ix], widths[ix]
            if any(
                np.linalg.norm(centers[i] - centers[j]) > 2 * center_spread
                or np.max(np.abs(axes[i] - axes[j])) > 2 * size_spread
                or abs(widths[i] - widths[j]) > 2 * size_spread
                for i, j in combinations(group, 2)
            ):
                continue
            center_error = np.linalg.norm(c - np.median(c, axis=0), axis=1)
            size_error = np.maximum(
                np.max(np.abs(a - np.median(a, axis=0)), axis=1),
                np.abs(w - np.median(w)),
            )
            if np.max(center_error) > center_spread or np.max(size_error) > size_spread:
                continue
            # Keep maximal groups only, so a singleton is not another vote.
            if any(set(group).issubset(existing[1]) for existing in groups):
                continue
            dispersion = float(np.mean(center_error) + np.mean(size_error))
            groups.append((dispersion, group))
    groups.sort(key=lambda item: (-len(item[1]), item[0], item[1]))
    masks = []
    for _, group in groups:
        mask = np.zeros(len(centers), dtype=bool)
        mask[list(group)] = True
        masks.append(mask)
    return masks


def observation_groups(observations, center_spread=4.0, size_spread=4.0):
    """Group real, consistently defined ellipse observations from one stop."""
    centers, axes, widths = [], [], []
    for observation in observations:
        centers.append(observation.raw_center or observation.center)
        shape = observation.ellipse_axes_px
        axes.append(shape if shape is not None else (np.nan, np.nan))
        angle = np.radians(observation.ellipse_angle_deg or 0)
        widths.append(
            2 * np.hypot(shape[0] / 2 * np.cos(angle), shape[1] / 2 * np.sin(angle))
            if shape is not None
            else np.nan
        )
    return contour_groups(
        centers, axes, widths, np.ones(len(centers), bool), center_spread, size_spread
    )


