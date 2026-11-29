"""Live divider refinement against the measured empty rack.

The reference supplies integer identities, never current-frame evidence.
Ridges must remain in disjoint identity windows. A hidden divider requires
independent correction models from the upper and lower image halves.
"""

from __future__ import annotations

import cv2
import numpy as np

from .placement_perception import segment_evidence
from .v1_placement_geometry import _frame_edge_masks, _runs


def ridge_center(profile, peak, lower, upper, valid):
    """Use a bright ridge's centre when its two edges have equal peaks."""
    threshold = max(3.0, 0.5 * float(profile[peak]))
    left = right = peak
    while left > lower and valid[left - 1] and profile[left - 1] >= threshold:
        left -= 1
    while right + 1 < upper and valid[right + 1] and profile[right + 1] >= threshold:
        right += 1
    coordinates = np.arange(left, right + 1)
    return float(np.average(coordinates, weights=profile[coordinates]))


def reference_supported_dividers(
    image,
    reference,
    segments,
    occlusion,
    row_index,
    row_top,
    diagnostics,
    frame_edge_regions=None,
):
    """Measure live DeepLSD-supported rays with fixed-camera identities."""
    height, width = image.shape[:2]
    if reference["size"] != [width, height] or not 0 <= row_index < 10:
        raise RuntimeError("D415 DeepLSD reference camera/index contract changed")
    boundaries = np.asarray(reference["boundaries"], float)
    if boundaries.shape != (11, 2) or not np.isfinite(boundaries).all():
        raise RuntimeError("D415 DeepLSD reference has invalid ordered rays")
    evidence = segment_evidence(segments, image.shape)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.GaussianBlur(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0
    )
    contrast = gray - cv2.GaussianBlur(gray, (31, 1), 0)
    valid = (hsv[..., 1] < 90) & (hsv[..., 2] > 75)
    if occlusion is not None:
        if occlusion.shape != valid.shape:
            raise RuntimeError("D415 DeepLSD occlusion mask has invalid shape")
        valid &= occlusion == 0
    top, bottom = reference["measured_y_range_px"]
    yellow = (
        (hsv[..., 0] >= 15)
        & (hsv[..., 0] <= 40)
        & (hsv[..., 1] >= 90)
        & (hsv[..., 2] >= 65)
    )
    edge_masks = _frame_edge_masks(frame_edge_regions, width, height)
    anchors = {"left": [], "right": []}
    points = []
    for y in range(max(8, int(top)), min(height - 8, int(bottom)) + 1, 4):
        expected = boundaries[:, 0] * y + boundaries[:, 1]
        pitches = np.diff(expected)
        if np.any(pitches <= 0):
            raise RuntimeError("D415 DeepLSD reference rays cross")
        runs = [
            run
            for run in _runs(np.mean(yellow[y - 3 : y + 4], axis=0) > 0.6)
            if 5 <= len(run) <= 0.1 * width
        ]
        for side, index, endpoint in (("left", 0, -1), ("right", 10, 0)):
            radius = 0.18 * pitches[0 if index == 0 else -1]
            candidates = [
                int(run[endpoint])
                for run in runs
                if abs(run[endpoint] - expected[index]) <= radius
                and (edge_masks is None or edge_masks[side][y, run[endpoint]])
            ]
            if len(candidates) == 1:
                anchors[side].append((y, candidates[0]))
        visible = valid[y - 4 : y + 5]
        support = visible.sum(axis=0)
        profile = np.sum(
            np.where(visible, contrast[y - 4 : y + 5], 0), axis=0
        ) / np.maximum(support, 1)
        line_support = np.count_nonzero(evidence[y - 4 : y + 5], axis=0)
        for index in range(1, 10):
            radius = 0.18 * min(pitches[index - 1], pitches[index])
            lo = max(2, int(np.ceil(expected[index] - radius)))
            hi = min(width - 2, int(np.floor(expected[index] + radius)) + 1)
            peaks = [
                x
                for x in range(lo, hi)
                if support[x] >= 5
                and line_support[x] >= 5
                and profile[x] > 3
                and profile[x] > profile[x - 1]
                and profile[x] >= profile[x + 1]
            ]
            if peaks:
                peak = max(peaks, key=lambda position: profile[position])
                x = ridge_center(profile, peak, lo, hi, support >= 5)
                points.append((index, y, x, x - expected[index]))
    if diagnostics is not None:
        diagnostics.update(
            model="deeplsd_reference_supported_lattice",
            candidate_points=points,
            reference_path=reference["reference_path"],
            fixed_grid_image_sha256=reference["image_sha256"],
            live_frame_anchors=anchors,
        )
    # A periodic grid can alias by a whole slot. One live outer-frame ray in
    # its original identity window fixes the absolute phase independently.
    verified_anchors = []
    for side, samples in anchors.items():
        if len(samples) < 5:
            continue
        samples = np.asarray(samples, float)
        if np.ptp(samples[:, 0]) < 40:
            continue
        fit = np.polyfit(samples[:, 0], samples[:, 1], 1)
        if np.max(np.abs(np.polyval(fit, samples[:, 0]) - samples[:, 1])) <= 4:
            verified_anchors.append(side)
    if not verified_anchors:
        raise RuntimeError("D415 DeepLSD lacks a live reference frame anchor")
    if diagnostics is not None:
        diagnostics["verified_frame_anchor_sides"] = verified_anchors
    if len(points) < 24:
        raise RuntimeError("D415 DeepLSD has insufficient live divider evidence")
    values = np.asarray(points, float)
    indices, rows, positions, shifts = values.T
    center_y = float(np.median(rows))
    design = np.column_stack(
        (np.ones(len(values)), rows - center_y, indices, indices * (rows - center_y))
    )
    keep = np.ones(len(values), bool)
    for _ in range(4):
        if keep.sum() < 24 or np.linalg.matrix_rank(design[keep]) < 4:
            raise RuntimeError(
                "D415 DeepLSD reference correction lacks geometric consensus"
            )
        coefficients = np.linalg.lstsq(design[keep], shifts[keep], rcond=None)[0]
        keep = np.abs(design @ coefficients - shifts) <= 2.5
    supported = np.unique(indices[keep])
    supported_rows = np.unique(rows[keep])
    if (
        len(supported) < 6
        or len(supported_rows) < 5
        or np.ptp(supported_rows) < 56
        or np.count_nonzero(supported < 5) < 2
        or np.count_nonzero(supported > 5) < 2
    ):
        raise RuntimeError("D415 DeepLSD lacks distributed live grid support")
    selected = 9 - row_index
    lines, inferred, direct_support = [], [], []
    for index in (selected, selected + 1):
        local = keep & (indices == index)
        if local.sum() >= 5 and np.ptp(rows[local]) >= 40:
            slope, intercept = np.polyfit(rows[local], positions[local], 1)
            residual = np.abs(slope * rows[local] + intercept - positions[local])
            if residual.max() > 3.5:
                raise RuntimeError("D415 DeepLSD selected divider is inconsistent")
            lines.append((float(slope), float(intercept)))
            direct_support.append(
                {
                    "index": index,
                    "sample_count": int(local.sum()),
                    "span_y_px": float(np.ptp(rows[local])),
                    "max_residual_px": float(residual.max()),
                }
            )
        else:
            if index in (0, 10) or not (
                np.any(supported < index) and np.any(supported > index)
            ):
                raise RuntimeError(
                    "D415 DeepLSD hidden boundary lacks bracketing evidence"
                )
            halves = []
            for subset in (keep & (rows <= center_y), keep & (rows > center_y)):
                if subset.sum() < 12 or np.linalg.matrix_rank(design[subset]) < 4:
                    raise RuntimeError(
                        "D415 DeepLSD hidden boundary lacks independent support"
                    )
                halves.append(
                    np.linalg.lstsq(design[subset], shifts[subset], rcond=None)[0]
                )
            for y in (row_top - 65, row_top, row_top + 60):
                vector = np.asarray([1, y - center_y, index, index * (y - center_y)])
                if abs(vector @ (halves[0] - halves[1])) > 3.5:
                    raise RuntimeError(
                        "D415 DeepLSD hidden boundary uncertainty is too high"
                    )
            slope = boundaries[index, 0] + coefficients[1] + index * coefficients[3]
            intercept = (
                boundaries[index, 1]
                + coefficients[0]
                + index * coefficients[2]
                - center_y * (coefficients[1] + index * coefficients[3])
            )
            lines.append((float(slope), float(intercept)))
            inferred.append(index)
    if len(inferred) > 1:
        raise RuntimeError("D415 DeepLSD both target boundaries lack direct support")
    for y in (row_top - 65, row_top, row_top + 60):
        expected = boundaries[:, 0] * y + boundaries[:, 1]
        for index, line in zip((selected, selected + 1), lines):
            adjacent = np.diff(expected)[max(0, index - 1) : min(10, index + 1)]
            if abs(np.polyval(line, y) - expected[index]) > 0.18 * min(adjacent):
                raise RuntimeError(
                    "D415 DeepLSD divider left its fixed reference identity window"
                )
        if np.polyval(lines[0], y) >= np.polyval(lines[1], y):
            raise RuntimeError("D415 DeepLSD selected rays crossed")
    if diagnostics is not None:
        diagnostics.update(
            points=values[keep].tolist(),
            visible_indices=supported.tolist(),
            inferred_indices=inferred,
            direct_divider_support=direct_support,
            lines=lines,
            max_residual_px=float(
                np.max(np.abs((design @ coefficients - shifts)[keep]))
            ),
        )
    return tuple(lines)
