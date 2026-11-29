"""Index close-view rack dividers from either visible yellow side frame."""

import numpy as np


def _fit_sequence(clusters, frame_x, side, column, prior, config):
    """Require a unique continuous divider sequence connecting to a frame."""
    if (column == 1 and side != "left") or (column == 10 and side != "right"):
        raise RuntimeError(
            "target outer boundary requires its visible yellow frame"
        )
    reliable = sorted(
        (float(x), float(weight)) for x, weight, _ in clusters
        if weight >= 45 and (
            x > frame_x + 0.55 * prior if side == "left"
            else x < frame_x - 0.55 * prior
        )
    )
    if len(reliable) < 3:
        raise RuntimeError("too few dividers for a continuous indexed sequence")
    positions = np.asarray([item[0] for item in reliable])
    intervals = np.diff(positions)
    intervals = intervals[
        (intervals >= 0.65 * prior) & (intervals <= 1.40 * prior)
    ]
    if len(intervals) < 2:
        raise RuntimeError(
            "cannot measure a repeated current-frame divider pitch"
        )
    pitch = float(np.median(intervals))
    origin = 0 if side == "left" else 10
    indices = np.rint((positions - frame_x) / pitch).astype(int) + origin
    valid = (indices >= 1) & (indices <= 9)
    positions, indices = positions[valid], indices[valid]
    weights = np.asarray([item[1] for item in reliable])[valid]
    needed = (range(1, min(column, 9) + 1) if side == "left"
              else range(max(1, column - 1), 10))
    if len(indices) < 3:
        raise RuntimeError("too few internal dividers in the indexed rack")
    unique, counts = np.unique(indices, return_counts=True)
    duplicate = unique[counts > 1]
    if any(index in needed for index in duplicate):
        raise RuntimeError(
            "multiple divider clusters claim the same indexed wall"
        )
    # Unrelated extra edges beyond the frame-to-target chain cannot support
    # or invalidate that chain. Remove every ambiguous distant index.
    unambiguous = ~np.isin(indices, duplicate)
    positions, indices, weights = (
        positions[unambiguous], indices[unambiguous], weights[unambiguous]
    )
    if len(indices) < 3:
        raise RuntimeError("too few unique dividers for indexed verification")
    pitch, offset = np.polyfit(indices, positions, 1, w=np.sqrt(weights))
    if not 0.65 * prior <= pitch <= 1.40 * prior:
        raise RuntimeError("measured divider sequence pitch is inconsistent")
    errors = np.abs(positions - (offset + indices * pitch))
    residual_limit = float(config.get(
        "placement_grid_lattice_residual_fraction", 0.16,
    ))
    if np.max(errors) > residual_limit * pitch:
        raise RuntimeError(
            "dividers do not form one consistent indexed sequence"
        )
    frame_error = abs(offset + origin * pitch - frame_x) / pitch
    # A phase margin of at least 0.1 cell rules out adjacent whole-cell phases.
    if frame_error > 0.40:
        raise RuntimeError(
            "yellow frame cannot uniquely anchor the divider phase"
        )
    mapping = {int(index): float(x) for index, x in zip(indices, positions)}
    mapping_weights = {int(index): float(weight) for index, weight in zip(indices, weights)}
    # Establish numbering from strong lines first. Lower-weight edges may
    # fill a directly observed missing wall, but cannot distort the pitch or
    # create a second claim beside an already strong divider.
    minimum_weight = float(config.get("placement_grid_divider_min_weight", 45.))
    weak_indices = []
    for index in needed:
        if index in mapping:
            continue
        predicted = offset + index * pitch
        candidates = [(float(x), float(weight)) for x, weight, _ in clusters
                      if minimum_weight <= weight < 45
                      and abs(x - predicted) <= residual_limit * pitch]
        if len(candidates) == 1:
            mapping[index], mapping_weights[index] = candidates[0]
            weak_indices.append(index)
    missing = [index for index in needed if index not in mapping]
    if missing:
        raise RuntimeError(
            f"missing continuous divider sequence toward {side} frame: "
            f"{missing}"
        )
    # Internal target boundaries must be directly observed, never interpolated.
    # Outer indices are tied to a visible frame and the verified phase.
    boundaries = tuple(
        mapping[index] if index in mapping else float(offset + index * pitch)
        for index in (column - 1, column)
    )
    if not 0.75 * pitch <= boundaries[1] - boundaries[0] <= 1.25 * pitch:
        raise RuntimeError("selected slot divider pitch is inconsistent")
    target_weights = [
        mapping_weights[index]
        for index in (column - 1, column) if index in mapping
    ]
    details = {
        "yellow_frame_anchor_side": side,
        "yellow_frame_anchor_x_px": float(frame_x),
        "yellow_frame_phase_error_cells": float(frame_error),
        "slot_index_direction": "forward" if side == "left" else "reverse",
        "configured_pitch_px": float(prior), "measured_pitch_px": float(pitch),
        "pitch_intervals_px": intervals.tolist(),
        "indexed_dividers_px": {str(i): x for i, x in mapping.items()},
        "divider_sequence_max_residual_px": float(np.max(errors)),
        "weak_indexed_dividers": weak_indices,
    }
    score = (min(target_weights), 0.5 - frame_error, -float(np.mean(errors)))
    return boundaries, details, score


def select_frame_indexed_boundaries(
    hsv, clusters, tube_x, column, config, diagnostics=None,
):
    """Choose a verified side anchor; reject conflicting slot identities."""
    height = hsv.shape[0]
    if not 1 <= column <= 10:
        raise RuntimeError("D435 target column must be 1..10")
    prior = float(config.get("placement_grid_expected_horizontal_pitch_px", 0))
    if not np.isfinite(prior) or prior <= 0:
        raise RuntimeError("D435 indexed slot detection requires grid pitch")
    y0, y1 = int(0.30 * height), int(0.48 * height)
    yellow = ((hsv[y0:y1, :, 0] >= 15) & (hsv[y0:y1, :, 0] <= 40)
              & (hsv[y0:y1, :, 1] >= 100))
    counts = yellow.sum(axis=0)
    qualified = np.flatnonzero(counts >= 0.25 * (y1 - y0))
    runs = np.split(qualified, np.flatnonzero(np.diff(qualified) > 1) + 1)
    accepted, rejected, visible_sides = [], [], []
    for run in runs:
        if len(run) < 3 or len(run) > 1.25 * prior:
            continue
        # End-column tubes are only about half a cell from their outer frame.
        if run[-1] < tube_x - 0.25 * prior:
            side, frame_x = "left", float(run[-1])
        elif run[0] > tube_x + 0.25 * prior:
            side, frame_x = "right", float(run[0])
        else:
            continue
        visible_sides.append(side)
        try:
            result = _fit_sequence(
                clusters, frame_x, side, column, prior, config,
            )
        except RuntimeError as error:
            rejected.append({
                "side": side, "x_px": frame_x, "error": str(error),
            })
        else:
            accepted.append(result)
    if diagnostics is not None:
        diagnostics.update(
            target_column=column, yellow_frame_visible_sides=visible_sides,
            yellow_frame_anchor_rejected=rejected,
            yellow_frame_anchor_candidates=[item[1] for item in accepted],
        )
    if not accepted:
        raise RuntimeError(
            "D435 cannot verify target column from either yellow rack frame; "
            f"visible={visible_sides}, rejected={rejected}"
        )
    selected = max(accepted, key=lambda item: item[2])
    boundaries, details, _ = selected
    # Two valid yellow objects must identify the same target, not two shifted
    # phases. Checking every candidate also rejects ambiguity on a single side.
    for other, info, _ in accepted:
        gate = 0.23 * min(
            details["measured_pitch_px"], info["measured_pitch_px"],
        )
        if np.max(np.abs(np.subtract(boundaries, other))) > gate:
            raise RuntimeError(
                "D435 yellow frame anchors disagree on target slot"
            )
    if diagnostics is not None:
        diagnostics.update(details)
        if details["yellow_frame_anchor_side"] == "left":
            diagnostics["yellow_frame_right_x"] = details[
                "yellow_frame_anchor_x_px"
            ]
        else:
            diagnostics["yellow_right_frame_left_x"] = details[
                "yellow_frame_anchor_x_px"
            ]
    return boundaries, details["measured_pitch_px"]
