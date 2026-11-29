"""D415 side-view, row-direction-only placement visual servo."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from .placement_feedback import guard_placement_feedback
from .pixel_placement import (
    AxisSession, COLUMN_TOLERANCE_PX, ROW_TOLERANCE_PX, align_pixel_axis,
)
from .execution_hooks import ExecutionCancelled, emit_global_preview, emit_preview
from .perception import ROW_LABELS, _cluster_weighted_axis_positions
from .v1_placement_geometry import side_lattice
from .fixed_side_grid import fixed_slot_lines, prepare_fixed_grid
from .wrist_upper_tip import measure_upper_tip
from .wrist_gray_tip import measure_gray_tip
from .placement_perception import (
    dispatch_placement_detection, measure_segmented_wrist_tip, visible_segments,
    refine_tube_mask, segment_evidence,
)
from .wrist_confirmation import WristInitialConfirmation
from .side_clearance import clearance_settings, evaluate_clearance
from .entry_geometry import (
    measure_inner_geometry, measure_registered_inner_geometry,
    measure_shaft_geometry, prepare_entry_reference,
)


SIDE_PREVIEW_WINDOW = "D415 Side Camera"


def _placement_motion_limits(servo):
    """Use one feedback policy for both placement axes."""
    return (
        float(servo.get("correction_motion_position_tolerance_m", 0.00025)),
        float(servo.get("correction_motion_z_tolerance_m", 0.0003)),
        float(servo.get("visual_residual_limit_m", 0.00075)),
    )


def _reusable_placement_samples(
    samples, captured_at, captured_tcp, current_tcp, required, servo, arm,
):
    """Reuse observations only at the same recent, settled TCP pose."""
    maximum_age = float(servo.get("final_joint_check_max_age_s", 5.0))
    if (not samples or captured_tcp is None
            or time.monotonic() - captured_at > maximum_age):
        return []
    delta = np.asarray(current_tcp) - np.asarray(captured_tcp)
    angles = (delta[3:] + np.pi) % (2.0 * np.pi) - np.pi
    if (not np.isfinite(delta).all()
            or np.linalg.norm(delta[:3]) > float(
                arm.get("motion_stable_delta_m", 0.00015))
            or np.linalg.norm(angles) > float(
                arm.get("motion_orientation_tolerance_rad", 0.02))):
        return []
    return list(samples[-required:])


def _median_capture_color(camera, sequence):
    """Use a V2 batch median when the adapter already computed it.

    Legacy camera implementations do not expose the cache and continue to
    use the historical median calculation, keeping this optimization
    backward-compatible with replay and unit-test cameras.
    """
    if len(sequence) == 1:
        return np.asarray(sequence[0].color, dtype=np.uint8)
    cached = getattr(camera, "last_median_color", None)
    cached_count = getattr(camera, "last_median_frame_count", None)
    if cached is not None and cached_count == len(sequence):
        return np.asarray(cached, dtype=np.uint8)
    return np.median(
        np.stack([frame.color for frame in sequence], axis=0), axis=0
    ).astype(np.uint8)


@dataclass(frozen=True)
class SidePlaceObservation:
    """One side-camera tube-to-slot row-axis observation."""

    target_center: tuple[float, float]
    tube_center: tuple[float, float]
    row_axis: tuple[float, float]
    row_error_px: float
    tube_area_px: int
    detection_method: str = "red-tube"
    axis_source_center: tuple[float, float] | None = None
    cap_center: tuple[float, float] | None = None
    row_band: tuple[tuple[float, float], ...] | None = None
    slot_polygon: tuple[tuple[float, float], ...] | None = None
    tube_box_xyxy: tuple[int, int, int, int] | None = None
    tip_edges_x: tuple[float, float] | None = None
    row_limits_at_tip_x: tuple[float, float] | None = None
    tip_overhang_px: float | None = None
    slot_divider_lines: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None
    boundary_model: str = "legacy"
    entry_projection: dict | None = None
    inner_slot_lines: tuple | None = None
    entry_gate_line: tuple | None = None
    inner_boundary_uncertainty_px: float = 0.0
    entry_gate_uncertainty_px: float = 0.0
    tube_measurement_uncertainty_px: float = 0.5
    shaft_dx_dy: float | None = None
    shaft_width_px: float | None = None


@dataclass(frozen=True)
class WristColumnObservation:
    """D435 held-tube position between the two adjacent column dividers."""

    target_x: float
    tube_center: tuple[float, float]
    left_boundary_x: float
    right_boundary_x: float
    column_error_px: float
    horizontal_pitch_px: float
    confidence: float
    line_count: int
    shaft_left_x: float | None = None
    shaft_right_x: float | None = None
    target_reference_y: float | None = None
    shaft_sample_y_range: tuple[float, float] | None = None
    shaft_side_lines: tuple[tuple[float, float], tuple[float, float]] | None = None
    tube_detection_method: str = "legacy-shaft-axis"
    shaft_observed_edges: tuple[float, float] | None = None
    shaft_observed_y: float | None = None


def _wrist_column_consensus(
    observations,
    acceptance_tolerance: float,
    maximum_spread: float,
) -> tuple[bool, dict[str, float | bool]]:
    """Check a bounded stationary D435 column consensus."""
    gate = float(acceptance_tolerance)
    spread_limit = float(maximum_spread)
    if not np.isfinite(gate) or gate <= 0.0:
        raise ValueError("D435 column consensus tolerance must be positive")
    if not np.isfinite(spread_limit) or spread_limit <= 0.0:
        raise ValueError("D435 column consensus spread must be positive")
    errors = np.asarray(
        [float(item.column_error_px) for item in observations], dtype=np.float64
    )
    targets = np.asarray(
        [float(item.target_x) for item in observations], dtype=np.float64
    )
    tubes = np.asarray(
        [float(item.tube_center[0]) for item in observations], dtype=np.float64
    )
    pitches = np.asarray(
        [float(item.horizontal_pitch_px) for item in observations],
        dtype=np.float64,
    )

    def _spread(values: np.ndarray) -> float:
        return float(np.max(np.abs(values - np.median(values))))

    finite = bool(
        len(errors) > 0
        and np.isfinite(np.concatenate((errors, targets, tubes, pitches))).all()
    )
    median_error = float(np.median(errors)) if len(errors) else float("nan")
    error_spread = _spread(errors) if len(errors) else float("inf")
    target_spread = _spread(targets) if len(targets) else float("inf")
    tube_spread = _spread(tubes) if len(tubes) else float("inf")
    pitch_spread = _spread(pitches) if len(pitches) else float("inf")
    accepted = bool(
        finite
        and max(error_spread, target_spread, tube_spread, pitch_spread)
        <= spread_limit
        and abs(median_error) <= gate
    )
    return accepted, {
        "stable": bool(
            finite
            and max(error_spread, target_spread, tube_spread, pitch_spread)
            <= spread_limit
        ),
        "median_error_px": median_error,
        "error_spread_px": error_spread,
        "target_spread_px": target_spread,
        "tube_spread_px": tube_spread,
        "pitch_spread_px": pitch_spread,
        "acceptance_tolerance_px": gate,
        "maximum_spread_px": spread_limit,
        "accepted": accepted,
    }


def _wrist_column_raw_frame_consensus(
    observations: list[WristColumnObservation],
    required: int,
    acceptance_tolerance: float,
    maximum_spread: float,
) -> tuple[WristColumnObservation, dict[str, Any]]:
    """Fuse the tightest valid subset of one D435 capture sequence.

    The median image is the normal fast path.  When a narrow held-tube strip
    disappears in that median, the already captured raw frames can still be
    useful.  This helper accepts only a multi-frame subset, and scores subsets
    with the same rack/tube/pitch/error gates as the stationary consensus.
    A single lucky detector result can therefore never become a servo input.
    """
    required = int(required)
    if not 2 <= required <= len(observations):
        raise ValueError("D435 raw-frame consensus count is invalid")
    limit = float(maximum_spread)
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("D435 raw-frame consensus spread must be positive")

    candidates = []
    for indexes in combinations(range(len(observations)), required):
        selected = tuple(observations[index] for index in indexes)
        accepted, summary = _wrist_column_consensus(
            selected, acceptance_tolerance, limit
        )
        left_boundaries = np.asarray(
            [float(item.left_boundary_x) for item in selected],
            dtype=np.float64,
        )
        right_boundaries = np.asarray(
            [float(item.right_boundary_x) for item in selected],
            dtype=np.float64,
        )
        left_spread = (
            float(np.max(np.abs(left_boundaries - np.median(left_boundaries))))
            if np.isfinite(left_boundaries).all()
            else float("inf")
        )
        right_spread = (
            float(np.max(np.abs(right_boundaries - np.median(right_boundaries))))
            if np.isfinite(right_boundaries).all()
            else float("inf")
        )
        boundary_stable = max(left_spread, right_spread) <= limit
        summary = dict(summary)
        summary["left_boundary_spread_px"] = left_spread
        summary["right_boundary_spread_px"] = right_spread
        summary["stable"] = bool(summary["stable"] and boundary_stable)
        summary["accepted"] = bool(accepted and boundary_stable)
        spread = max(
            float(summary["error_spread_px"]),
            float(summary["target_spread_px"]),
            float(summary["tube_spread_px"]),
            float(summary["pitch_spread_px"]),
            left_spread,
            right_spread,
        )
        candidates.append((
            0 if accepted else 1,
            spread,
            indexes,
            selected,
            summary,
        ))
    _, best_spread, best_indexes, selected, best_summary = min(
        candidates, key=lambda item: (item[0], item[1], item[2])
    )
    if not bool(best_summary["accepted"]):
        raise RuntimeError(
            "D435 raw-frame observations failed consensus: "
            f"spread={best_spread:.2f}px limit={limit:.2f}px "
            f"median_error={float(best_summary['median_error_px']):.2f}px"
        )

    def median_float(values):
        return float(np.median(np.asarray(values, dtype=np.float64)))

    tube_x = median_float([item.tube_center[0] for item in selected])
    tube_y = median_float([item.tube_center[1] for item in selected])
    fused = replace(
        selected[len(selected) // 2],
        target_x=median_float([item.target_x for item in selected]),
        tube_center=(tube_x, tube_y),
        left_boundary_x=median_float(
            [item.left_boundary_x for item in selected]
        ),
        right_boundary_x=median_float(
            [item.right_boundary_x for item in selected]
        ),
        column_error_px=median_float(
            [item.column_error_px for item in selected]
        ),
        horizontal_pitch_px=median_float(
            [item.horizontal_pitch_px for item in selected]
        ),
        confidence=median_float([item.confidence for item in selected]),
        line_count=int(round(median_float([
            item.line_count for item in selected
        ]))),
    )
    summary = dict(best_summary)
    summary.update({
        "required_frames": required,
        "available_observations": len(observations),
        "selected_frame_indices": [int(index) for index in best_indexes],
        "spread_px": best_spread,
        "maximum_spread_px": limit,
    })
    return fused, summary


def _effective_column_step(
    error_px: float,
    derivative_px_per_m: float,
    maximum_step_m: float,
    minimum_effective_step_m: float,
) -> float:
    """Return a bounded correction large enough to cross the arm dead zone."""
    if abs(float(derivative_px_per_m)) < 1e-9:
        raise RuntimeError("D435 1-10 image response is degenerate")
    maximum = float(maximum_step_m)
    minimum = float(minimum_effective_step_m)
    if maximum <= 0.0 or minimum <= 0.0 or minimum > maximum:
        raise RuntimeError(
            "D435 column step limits require 0 < minimum <= maximum"
        )
    scalar = float(
        np.clip(
            -float(error_px) / float(derivative_px_per_m),
            -maximum,
            maximum,
        )
    )
    if 0.0 < abs(scalar) < minimum:
        scalar = float(np.copysign(minimum, scalar))
    return scalar


def _nominal_probe_fallback_derivative(
    measurement: Mapping[str, Any],
    nominal_derivative_px_per_m: float | None,
    minimum_progress_fraction: float,
    fallback_max_step_m: float,
) -> tuple[float, float] | None:
    """Return a conservative derivative when a valid probe is too quiet.

    At the calibrated 0.229 m pose the D435 image can briefly be almost
    unchanged even though the arm completed the probe.  Treating that as a
    fatal calibration error made placement depend on one camera exposure.
    A nominal derivative is safe only when the arm really moved, the prior is
    finite, and the requested probe direction was the direction predicted to
    reduce the residual.  The caller must use the returned step cap for the
    first correction and still pass the normal visual gates.
    """
    if not isinstance(measurement, Mapping):
        return None
    try:
        actual_m = abs(float(measurement["actual_m"]))
        command_m = abs(float(measurement["command_m"]))
        response = float(measurement["response_px"])
        error_before = float(measurement["error_before_px"])
        nominal = float(nominal_derivative_px_per_m)
    except (KeyError, TypeError, ValueError):
        return None
    if not (
        np.isfinite(actual_m)
        and np.isfinite(command_m)
        and np.isfinite(response)
        and np.isfinite(error_before)
        and np.isfinite(nominal)
        and actual_m > 0.0
        and command_m > 0.0
        and abs(nominal) >= 100.0
        and fallback_max_step_m > 0.0
    ):
        return None
    progress = actual_m / command_m
    if progress < float(minimum_progress_fraction):
        return None
    # A nominal fallback is allowed only for a probe whose signed command was
    # already chosen toward the slot.  If the image response is measurable and
    # points the other way, the caller must perform its reverse-probe path.
    if abs(error_before) > 1e-6 and response * error_before > 0.0:
        return None
    # Keep the sign from the calibrated response and the magnitude bounded by
    # the configured prior.  The step cap returned alongside it limits the
    # first correction until a fresh image response is available.
    return float(nominal), float(fallback_max_step_m)


def _choose_column_probe_sign(
    error_px: float,
    nominal_derivative_px_per_m: float | None,
) -> float:
    """Choose a probe direction that initially reduces the column error.

    The D435 1-to-10 image response has a stable sign for a fixed camera and
    wrist orientation.  Reusing that sign prevents the first calibration
    probe from deliberately moving away from the selected slot.  A missing
    or degenerate prior keeps the old neutral positive probe as a safe
    fallback; the measured response is still used for all later corrections.
    """
    if nominal_derivative_px_per_m is None:
        return 1.0
    nominal = float(nominal_derivative_px_per_m)
    error = float(error_px)
    if abs(nominal) < 1e-9 or abs(error) < 1e-9:
        return 1.0
    correction = -error / nominal
    return float(np.sign(correction)) or 1.0


def _side_box_corners(config: Mapping[str, Any], box_id: int) -> np.ndarray:
    side = config.get("side_camera")
    if not isinstance(side, Mapping):
        raise RuntimeError(
            "--side-place-servo requires a side_camera section in the config"
        )
    if not str(side.get("serial", "")):
        raise RuntimeError("D415 side_camera.serial is required")
    corners_by_box = side.get("grid_centers_px")
    corners = (
        corners_by_box.get(str(box_id))
        if isinstance(corners_by_box, Mapping)
        else None
    )
    value = np.asarray(corners, dtype=np.float32)
    if value.shape != (4, 2) or not np.isfinite(value).all():
        raise RuntimeError(
            "D415 side grid is not calibrated for box %d; run "
            "python3 -m wrist_tube_sorter.calibrate_side_grid --config ... "
            "--box %d" % (box_id, box_id)
        )
    return value


def project_side_slot(
    config: Mapping[str, Any], box_id: int, slot: str
) -> tuple[np.ndarray, np.ndarray]:
    """Project a semantic slot and its A-to-K image direction."""
    corners = _side_box_corners(config, box_id)
    transform = cv2.getPerspectiveTransform(
        np.asarray([[0, 0], [9, 0], [9, 9], [0, 9]], np.float32),
        corners,
    )
    row = ROW_LABELS.index(slot[0])
    column = int(slot[1:]) - 1
    samples = np.asarray(
        [[[column, row]], [[column, max(0, row - 1)]], [[column, min(9, row + 1)]]],
        np.float32,
    )
    projected = cv2.perspectiveTransform(samples, transform).reshape(-1, 2)
    if row == 0:
        direction = projected[2] - projected[0]
    elif row == 9:
        direction = projected[0] - projected[1]
    else:
        direction = projected[2] - projected[1]
    norm = float(np.linalg.norm(direction))
    if norm < 2.0:
        raise RuntimeError("D415 calibrated A-K image direction is degenerate")
    return projected[0].astype(np.float64), direction.astype(np.float64) / norm


def project_side_row_band(
    config: Mapping[str, Any], box_id: int, row_label: str
) -> tuple[tuple[float, float], ...]:
    """Project the selected A-K row strip across the D415 rack image."""
    corners = _side_box_corners(config, box_id)
    row = ROW_LABELS.index(row_label)
    transform = cv2.getPerspectiveTransform(
        np.asarray([[0, 0], [9, 0], [9, 9], [0, 9]], np.float32),
        corners,
    )
    samples = np.asarray(
        [[[-0.5, row - 0.5]], [[9.5, row - 0.5]],
         [[9.5, row + 0.5]], [[-0.5, row + 0.5]]],
        np.float32,
    )
    projected = cv2.perspectiveTransform(samples, transform).reshape(-1, 2)
    if not np.isfinite(projected).all():
        raise RuntimeError("D415 projected row band is invalid")
    return tuple(tuple(float(value) for value in point) for point in projected)


def project_side_cell_polygon(
    config: Mapping[str, Any], box_id: int, slot: str
) -> tuple[tuple[float, float], ...]:
    """Project the four corners of one selected D415 slot opening."""
    corners = _side_box_corners(config, box_id)
    transform = cv2.getPerspectiveTransform(
        np.asarray([[0, 0], [9, 0], [9, 9], [0, 9]], np.float32),
        corners,
    )
    row = ROW_LABELS.index(slot[0])
    column = int(slot[1:]) - 1
    samples = np.asarray(
        [[[column - .5, row - .5]], [[column + .5, row - .5]],
         [[column + .5, row + .5]], [[column - .5, row + .5]]],
        np.float32,
    )
    projected = cv2.perspectiveTransform(samples, transform).reshape(-1, 2)
    if not np.isfinite(projected).all():
        raise RuntimeError("D415 projected slot box is invalid")
    return tuple(tuple(float(value) for value in point) for point in projected)


def _side_row_limits_at_y(
    row_band: tuple[tuple[float, float], ...],
    y: float,
    maximum_extrapolation_px: float,
) -> tuple[float, float] | None:
    """Find both E-row boundaries beside the held tube's bottom edge."""
    band = np.asarray(row_band, dtype=np.float64)
    if y < min(band[0, 1], band[3, 1]) - maximum_extrapolation_px or (
        y > max(band[1, 1], band[2, 1]) + maximum_extrapolation_px
    ):
        return None
    intersections = []
    for start, end in ((band[0], band[1]), (band[3], band[2])):
        delta_y = end[1] - start[1]
        if abs(delta_y) < 10.0:
            return None
        intersections.append(float(start[0] + (y - start[1])
                                   * (end[0] - start[0]) / delta_y))
    return tuple(sorted(intersections))


def _detect_side_slot_lines(
    image: np.ndarray,
    row_band: tuple[tuple[float, float], ...],
    rack_bands: tuple[
        tuple[tuple[float, float], ...],
        tuple[tuple[float, float], ...],
    ],
    row_index: int,
    servo: Mapping[str, Any],
    expected_slot_lines: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Index the complete rack from K to A, then track the requested pair."""
    if not 0 <= row_index < len(ROW_LABELS):
        raise ValueError("D415 selected row index is invalid")
    if servo.get("grid_line_mode", "dynamic") == "fixed":
        return fixed_slot_lines(
            image, row_index, servo, servo.get("_placement_diagnostics", {}),
        )
    if "_placement_grid_segments" in servo:
        from .v1_placement_geometry import _side_lattice_dividers
        evidence = segment_evidence(servo["_placement_grid_segments"], image.shape)
        diagnostics = servo.get("_placement_diagnostics")
        lines = _side_lattice_dividers(
            image, min(row_band[0][1], row_band[3][1]), row_index,
            diagnostics, frame_edge_regions=servo.get("frame_edge_regions_px"),
            line_evidence=evidence,
            occlusion_mask=servo.get("_placement_occlusion_mask"),
        )
        if diagnostics is not None:
            diagnostics["model"] = "deeplsd_frame_anchored_lattice"
        return lines
    if servo.get("occlusion_aware_lattice", False):
        return side_lattice(
            image, min(row_band[0][1], row_band[3][1]), row_index,
            servo.get("_placement_diagnostics"),
            reference_lines=expected_slot_lines,
            reference_gate_px=float(
                servo.get("locked_slot_line_gate_px", 12.0)
            ),
            model_spread_gate_px=float(
                servo.get("locked_slot_line_model_spread_px", 8.0)
            ),
            frame_edge_regions=servo.get("frame_edge_regions_px"),
            reference_blend_alpha=float(
                servo.get("locked_slot_line_reference_blend_alpha", 0.35)
            ),
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0)
    contrast = smoothed - cv2.GaussianBlur(smoothed, (31, 1), 0)
    row_top = min(row_band[0][1], row_band[3][1])
    band_height = int(servo.get("slot_line_band_height_px", 23))
    band_step = int(servo.get("slot_line_band_step_px", 29))
    band_count = int(servo.get("slot_line_band_count", 4))
    minimum_contrast = float(servo.get("slot_line_min_contrast", 3.0))
    rack_left_margin = int(servo.get("slot_line_rack_left_margin_px", 90))
    rack_right_margin = int(servo.get("slot_line_rack_right_margin_px", 40))
    peak_merge_radius = int(servo.get("slot_line_peak_merge_radius_px", 14))
    tracking_radius = int(servo.get("slot_line_tracking_radius_px", 15))
    tracks: list[list[tuple[float, float]]] = [[], []]
    previous = None

    for band_index in range(band_count):
        y0 = int(round(row_top)) + 10 + band_index * band_step
        y1 = y0 + band_height
        if y0 < 0 or y1 > image.shape[0]:
            break
        center_y = 0.5 * (y0 + y1 - 1)
        profile = np.percentile(contrast[y0:y1], 75, axis=0).astype(
            np.float32
        )
        profile = cv2.GaussianBlur(profile[None, :], (5, 1), 0)[0]
        if previous is None:
            rack_left = _side_row_limits_at_y(
                rack_bands[0], center_y, 0.0
            )
            rack_right = _side_row_limits_at_y(
                rack_bands[1], center_y, 0.0
            )
            if rack_left is None or rack_right is None:
                break
            left_bound = max(
                2, int(round(rack_left[0])) - rack_left_margin
            )
            right_bound = min(
                image.shape[1] - 3,
                int(round(rack_right[1])) + rack_right_margin,
            )
            peaks = [
                x for x in range(left_bound, right_bound + 1)
                if profile[x] >= minimum_contrast
                and profile[x] > profile[x - 1]
                and profile[x] >= profile[x + 1]
            ]
            groups: list[list[int]] = []
            for peak in peaks:
                if groups and peak - groups[-1][-1] <= peak_merge_radius:
                    groups[-1].append(peak)
                else:
                    groups.append([peak])
            indexed = [
                max(group, key=lambda x: profile[x]) for group in groups
            ]
            # Ten A-K slots have eleven boundaries. Requiring the whole
            # sequence prevents a coarse four-corner projection from silently
            # assigning the neighbouring F slot to a requested G slot.
            if len(indexed) != len(ROW_LABELS) + 1:
                continue
            gaps = np.diff(indexed)
            pitch = float(np.median(gaps))
            if (
                np.any(gaps < 18) or np.any(gaps > 60)
                or np.any(gaps < 0.6 * pitch)
                or np.any(gaps > 1.4 * pitch)
            ):
                continue
            left_index = len(ROW_LABELS) - row_index - 1
            previous = (indexed[left_index], indexed[left_index + 1])
            for side in (0, 1):
                tracks[side].append((center_y, float(previous[side])))
            continue

        current = []
        for side in (0, 1):
            lower = max(2, previous[side] - tracking_radius)
            upper = min(image.shape[1] - 3, previous[side] + tracking_radius)
            peaks = [
                x for x in range(lower, upper + 1)
                if profile[x] >= minimum_contrast
                and profile[x] > profile[x - 1]
                and profile[x] >= profile[x + 1]
            ]
            if not peaks:
                current = []
                break
            current.append(max(peaks, key=lambda x: profile[x]))
        if len(current) != 2 or not 18 <= current[1] - current[0] <= 60:
            continue
        previous = tuple(current)
        for side in (0, 1):
            tracks[side].append((center_y, float(current[side])))

    minimum_bands = int(servo.get("slot_line_min_bands", 3))
    if any(len(track) < minimum_bands for track in tracks):
        raise RuntimeError(
            "D415 cannot verify all eleven rack boundaries and both "
            "selected slot dividers"
        )
    lines = []
    for track in tracks:
        samples = np.asarray(track, dtype=np.float64)
        slope, intercept = np.polyfit(samples[:, 0], samples[:, 1], 1)
        residual = np.max(np.abs(
            samples[:, 1] - (slope * samples[:, 0] + intercept)
        ))
        if abs(slope) > 0.4 or residual > 3.5:
            raise RuntimeError("D415 selected slot divider tracking is unstable")
        lines.append((float(slope), float(intercept)))
    return tuple(lines)


def _side_detected_slot_limits_at_y(
    lines: tuple[tuple[float, float], tuple[float, float]],
    y: float,
) -> tuple[float, float]:
    """Evaluate the measured divider pair at the tube-bottom height."""
    left, right = (slope * y + intercept for slope, intercept in lines)
    if not 18 <= right - left <= 60:
        raise RuntimeError("D415 selected slot divider width is implausible")
    return float(left), float(right)


def _detect_held_red_cap_shaft(
    hsv: np.ndarray,
    red_mask: np.ndarray,
    target_center: np.ndarray,
    row_axis: np.ndarray,
    perpendicular: np.ndarray,
    servo: Mapping[str, Any],
) -> SidePlaceObservation | None:
    """Use the red cap to locate the bright glass shaft below it."""
    height, width = red_mask.shape
    yy, xx = np.indices((height, width), dtype=np.float64)
    offsets = np.stack((xx - target_center[0], yy - target_center[1]))
    row_position = offsets[0] * row_axis[0] + offsets[1] * row_axis[1]
    above_position = (
        offsets[0] * perpendicular[0]
        + offsets[1] * perpendicular[1]
    )
    cap_region = (
        (red_mask > 0)
        & (np.abs(row_position) <= float(
            servo.get("held_red_cap_row_radius_px", 90.0)
        ))
        & (above_position >= float(
            servo.get("held_red_cap_min_above_px", 100.0)
        ))
        & (above_position <= float(
            servo.get("held_red_cap_max_above_px", 340.0)
        ))
        & (yy >= float(servo.get("held_red_cap_min_y_fraction", 0.15)) * height)
    )
    # At a lower servo Z the cap moves down a few pixels. Extend the upper
    # search boundary in small steps and take the first valid cap, before the
    # cap mask can merge with the red rack immediately behind it.
    first_limit = int(round(
        float(servo.get("held_red_cap_max_y_fraction", 0.40)) * height
    ))
    extension = int(round(
        float(servo.get("held_red_cap_max_y_extension_fraction", 0.02))
        * height
    ))
    candidates = []
    stats = centers = None
    for limit in range(first_limit, min(height, first_limit + extension) + 1, 2):
        cap_mask = np.where(cap_region & (yy <= limit), 255, 0).astype(np.uint8)
        count, _, current_stats, current_centers = (
            cv2.connectedComponentsWithStats(cap_mask)
        )
        current_candidates = []
        for index in range(1, count):
            x, y, box_width, box_height, area = current_stats[index]
            if not (
                int(servo.get("held_red_cap_min_area_px", 400)) <= area
                <= int(servo.get("held_red_cap_max_area_px", 4000))
                and 15 <= box_width <= 65
                and 20 <= box_height <= 70
            ):
                continue
            center = np.asarray(current_centers[index], dtype=np.float64)
            distance = abs(float(np.dot(center - target_center, row_axis)))
            current_candidates.append((distance, -int(area), index, center))
        if current_candidates:
            candidates = current_candidates
            stats, centers = current_stats, current_centers
            break
    if not candidates:
        if bool(servo.get("held_red_cap_required", False)):
            raise RuntimeError(
                "D415 red cap not found before it overlaps the background rack"
            )
        return None
    _, _, index, cap_center = min(candidates)
    cap_x, cap_y, cap_width, cap_height, cap_area = stats[index]
    y0 = int(cap_y + cap_height + int(
        servo.get("held_shaft_start_below_cap_px", 10)
    ))
    y1 = y0 + int(servo.get("held_shaft_sample_height_px", 30))
    half_search = int(servo.get("held_shaft_search_half_width_px", 35))
    x0 = int(round(cap_center[0])) - half_search
    x1 = int(round(cap_center[0])) + half_search + 1
    if y0 < 0 or y1 > height or x0 < 0 or x1 > width:
        return None
    brightness = hsv[..., 2]
    profile = np.median(brightness[y0:y1, x0:x1], axis=0).astype(
        np.uint8
    )
    _, bright = cv2.threshold(
        profile.reshape(1, -1), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    positions = np.flatnonzero(bright[0])
    if not positions.size:
        return None
    groups = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
    shaft_candidates = []
    for group in groups:
        shaft_width = int(group[-1] - group[0] + 1)
        shaft_x = float(x0 + 0.5 * (group[0] + group[-1]))
        if (
            int(servo.get("held_shaft_min_width_px", 14)) <= shaft_width
            <= int(servo.get("held_shaft_max_width_px", 36))
            and abs(shaft_x - cap_center[0]) <= float(
                servo.get("held_shaft_cap_center_max_offset_px", 12.0)
            )
        ):
            shaft_candidates.append(
                (abs(shaft_x - cap_center[0]), -shaft_width, shaft_x)
            )
    if shaft_candidates:
        shaft_x = min(shaft_candidates)[2]
        method = "red-cap-shaft-axis"
    else:
        calibrated_offset = servo.get("held_cap_to_shaft_x_px")
        if calibrated_offset is None:
            if bool(servo.get("held_red_cap_required", False)):
                raise RuntimeError(
                    "D415 glass shaft is not visible and cap-to-shaft "
                    "calibration is missing"
                )
            return None
        calibrated_offset = float(calibrated_offset)
        if not np.isfinite(calibrated_offset) or abs(calibrated_offset) > 12.0:
            raise RuntimeError("D415 cap-to-shaft calibration is invalid")
        shaft_x = float(cap_center[0]) + calibrated_offset
        method = "red-cap-calibrated-axis"
    shaft_y = 0.5 * (y0 + y1 - 1)
    source = np.asarray([shaft_x, shaft_y], dtype=np.float64)
    row_offset = float(np.dot(source - target_center, row_axis))
    projected = target_center + row_offset * row_axis
    return SidePlaceObservation(
        target_center=tuple(target_center),
        tube_center=tuple(projected),
        row_axis=tuple(row_axis),
        row_error_px=-row_offset,
        tube_area_px=int(cap_area),
        detection_method=method,
        axis_source_center=tuple(source),
        cap_center=tuple(cap_center),
    )


def detect_side_tube(
    image: np.ndarray,
    target_center: np.ndarray,
    row_axis: np.ndarray,
    config: Mapping[str, Any],
) -> SidePlaceObservation:
    """Locate the held tube/tool axis and measure only its A-K error.

    Prefer the red cap and visible glass shaft.  Dark-axis detection remains
    available for setups that do not require a visible red cap.
    """
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros((height, width), np.uint8)
    ranges = config.get("tube_hue_ranges", [[0, 15], [165, 179]])
    minimum_saturation = int(config.get("tube_min_saturation", 100))
    for lower, upper in ranges:
        mask[
            (hsv[..., 0] >= int(lower))
            & (hsv[..., 0] <= int(upper))
            & (hsv[..., 1] >= minimum_saturation)
        ] = 255
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )
    servo = config.get("servo") or {}
    minimum_area = int(servo.get("tube_min_area_px", 120))
    maximum_area = int(servo.get("tube_max_area_px", 12000))
    row_search_radius = float(
        servo.get(
            "tube_row_search_radius_px",
            servo.get("tube_search_radius_px", 220.0),
        )
    )
    perpendicular = np.asarray(
        [-row_axis[1], row_axis[0]], dtype=np.float64
    )
    # Give the perpendicular axis a stable image meaning: positive is above
    # the rack.  The A-K calibration may appear mirrored if the D415 mounting
    # is changed, but the high-pose held-axis search must still look upward.
    if perpendicular[1] > 0.0:
        perpendicular *= -1.0

    cap_shaft = _detect_held_red_cap_shaft(
        hsv, mask, target_center, row_axis, perpendicular, servo
    )
    if cap_shaft is not None:
        return cap_shaft
    if bool(servo.get("held_red_cap_required", False)):
        raise RuntimeError(
            "D415 could not verify the red cap and glass shaft axis"
        )

    # First look for the dark, vertically elongated gripper/tube centreline.
    # The ROI is expressed in calibrated rack axes: it constrains A-K tightly
    # while allowing the held tube to sit well above the rack plane.
    value = hsv[..., 2]
    yy, xx = np.indices((height, width), dtype=np.float64)
    dx = xx - float(target_center[0])
    dy = yy - float(target_center[1])
    row_coordinate = dx * row_axis[0] + dy * row_axis[1]
    perpendicular_coordinate = (
        dx * perpendicular[0] + dy * perpendicular[1]
    )

    # At the placement high pose the tube tip has not reached the rack plane.
    # Detect the long held axis above the calibrated slot and project it down
    # to the target row.  Searching only near the rack plane is unsafe here:
    # dark screws and side-wall details can otherwise look like a stationary
    # tube and make the one-time probe appear to have zero image response.
    upper_row_radius = float(
        servo.get("held_axis_upper_row_radius_px", 90.0)
    )
    upper_minimum = float(servo.get("held_axis_upper_min_px", 25.0))
    upper_maximum = float(servo.get("held_axis_upper_max_px", 250.0))
    upper_roi = (
        (np.abs(row_coordinate) <= upper_row_radius)
        & (perpendicular_coordinate >= upper_minimum)
        & (perpendicular_coordinate <= upper_maximum)
    )
    upper_values = value[upper_roi]
    if upper_values.size:
        upper_dark_value, _ = cv2.threshold(
            upper_values.reshape(-1, 1),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        upper_dark_value += float(
            servo.get("held_axis_dark_otsu_offset", 0.0)
        )
        upper_dark_limit = int(
            np.clip(
                upper_dark_value,
                int(servo.get("held_axis_dark_value_min", 20)),
                int(servo.get("held_axis_dark_value_max", 90)),
            )
        )
        upper_dark = np.where(
            upper_roi & (value <= upper_dark_limit), 255, 0
        ).astype(np.uint8)
        upper_dark = cv2.morphologyEx(
            upper_dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        upper_y, upper_x = np.nonzero(upper_dark)
        upper_pixels = int(np.count_nonzero(upper_roi))
        upper_dark_fraction = float(upper_x.size) / max(upper_pixels, 1)
        if upper_x.size and upper_dark_fraction <= float(
            servo.get("held_axis_projection_max_dark_fraction", 0.55)
        ):
            upper_points = np.column_stack((upper_x, upper_y)).astype(
                np.float64
            )
            upper_rows = (upper_points - target_center) @ row_axis
            upper_perpendicular = (
                upper_points - target_center
            ) @ perpendicular
            radius = int(np.ceil(upper_row_radius))
            bin_indices = np.rint(upper_rows).astype(int) + radius
            valid = (bin_indices >= 0) & (bin_indices <= 2 * radius)
            histogram = np.bincount(
                bin_indices[valid], minlength=2 * radius + 1
            ).astype(np.float64)
            window = max(
                3, int(servo.get("held_axis_projection_width_px", 9))
            )
            if window % 2 == 0:
                window += 1
            smoothed = np.convolve(
                histogram,
                np.ones(window, dtype=np.float64) / window,
                mode="same",
            )
            peak_index = int(np.argmax(smoothed))
            peak_support = float(smoothed[peak_index])
            minimum_support = float(
                servo.get("held_axis_upper_min_support_px", 55.0)
            )
            half_width = window // 2
            peak_coordinate = float(peak_index - radius)
            peak_points = np.abs(upper_rows - peak_coordinate) <= half_width
            perpendicular_span = (
                float(np.ptp(upper_perpendicular[peak_points]))
                if np.count_nonzero(peak_points) >= 2
                else 0.0
            )
            minimum_span = float(
                servo.get("held_axis_upper_min_length_px", 55.0)
            )
            if (
                peak_support >= minimum_support
                and perpendicular_span >= minimum_span
            ):
                lower = max(0, peak_index - half_width)
                upper = min(histogram.size, peak_index + half_width + 1)
                weights = histogram[lower:upper]
                coordinates = (
                    np.arange(lower, upper, dtype=np.float64) - radius
                )
                row_coordinate_center = float(
                    np.average(coordinates, weights=weights)
                    if float(weights.sum()) > 0.0
                    else peak_coordinate
                )
                tube_center = (
                    np.asarray(target_center, dtype=np.float64)
                    + row_coordinate_center * row_axis
                )
                return SidePlaceObservation(
                    target_center=tuple(target_center),
                    tube_center=tuple(tube_center),
                    row_axis=tuple(row_axis),
                    row_error_px=-row_coordinate_center,
                    tube_area_px=int(round(peak_support * window)),
                    detection_method="upper-dark-axis-projection",
                )

    perpendicular_radius = float(
        servo.get("held_axis_perpendicular_radius_px", 110.0)
    )
    held_axis_roi = (
        (np.abs(row_coordinate) <= row_search_radius)
        & (np.abs(perpendicular_coordinate) <= perpendicular_radius)
    )
    # D415 auto exposure can make the white rack darker than the old fixed
    # V<=90 threshold.  Select the darkest local percentile, capped by the
    # configured absolute maximum, so the tool remains separable in both
    # bright and underexposed frames.
    roi_values = value[held_axis_roi]
    adaptive_dark_value, _ = cv2.threshold(
        roi_values.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    adaptive_dark_value += float(
        servo.get("held_axis_dark_otsu_offset", 0.0)
    )
    dark_value_limit = int(
        np.clip(
            adaptive_dark_value,
            int(servo.get("held_axis_dark_value_min", 20)),
            int(servo.get("held_axis_dark_value_max", 90)),
        )
    )
    dark = np.where(
        held_axis_roi & (value <= dark_value_limit), 255, 0
    ).astype(np.uint8)
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    dark_count, dark_labels, dark_stats, dark_centers = (
        cv2.connectedComponentsWithStats(dark)
    )
    dark_candidates = []
    for index in range(1, dark_count):
        area = int(dark_stats[index, cv2.CC_STAT_AREA])
        if not int(servo.get("held_axis_min_area_px", 180)) <= area <= int(
            servo.get("held_axis_max_area_px", 20000)
        ):
            continue
        points_y, points_x = np.nonzero(dark_labels == index)
        points = np.column_stack((points_x, points_y)).astype(np.float64)
        row_values = (points - target_center) @ row_axis
        perpendicular_values = (points - target_center) @ perpendicular
        row_span = float(np.ptp(row_values))
        perpendicular_span = float(np.ptp(perpendicular_values))
        if perpendicular_span < float(
            servo.get("held_axis_min_length_px", 30.0)
        ):
            continue
        if perpendicular_span < float(
            servo.get("held_axis_min_aspect_ratio", 1.5)
        ) * max(row_span, 1.0):
            continue
        center = np.asarray(dark_centers[index], dtype=np.float64)
        row_distance = abs(float(np.dot(center - target_center, row_axis)))
        if row_distance <= min(
            row_search_radius,
            float(servo.get("held_axis_component_row_radius_px", 80.0)),
        ):
            dark_candidates.append(
                (row_distance, -perpendicular_span, -area, index, center)
            )
    if dark_candidates:
        _, _, _, index, tube_center = min(dark_candidates)
        row_error = float(np.dot(target_center - tube_center, row_axis))
        return SidePlaceObservation(
            target_center=tuple(target_center),
            tube_center=tuple(tube_center),
            row_axis=tuple(row_axis),
            row_error_px=row_error,
            tube_area_px=int(dark_stats[index, cv2.CC_STAT_AREA]),
            detection_method="dark-held-axis",
        )

    # A 0-degree placement posture can make the gripper body and tube merge
    # into one component whose bounding box is no longer slender.  Recover
    # the same centreline from the row-axis projection instead of weakening
    # the connected-component gates.  A true held tool contributes a long,
    # concentrated dark stripe; rack holes contribute only short, scattered
    # responses.
    dark_y, dark_x = np.nonzero(dark)
    roi_pixels = int(np.count_nonzero(held_axis_roi))
    dark_fraction = float(dark_x.size) / max(roi_pixels, 1)
    if dark_x.size and dark_fraction <= float(
        servo.get("held_axis_projection_max_dark_fraction", 0.55)
    ):
        dark_points = np.column_stack((dark_x, dark_y)).astype(np.float64)
        projected_row = (dark_points - target_center) @ row_axis
        radius = int(np.ceil(row_search_radius))
        bin_indices = np.rint(projected_row).astype(int) + radius
        valid = (bin_indices >= 0) & (bin_indices <= 2 * radius)
        histogram = np.bincount(
            bin_indices[valid], minlength=2 * radius + 1
        ).astype(np.float64)
        window = max(3, int(servo.get("held_axis_projection_width_px", 9)))
        if window % 2 == 0:
            window += 1
        smoothed = np.convolve(
            histogram, np.ones(window, dtype=np.float64) / window, mode="same"
        )
        peak_index = int(np.argmax(smoothed))
        peak_support = float(smoothed[peak_index])
        minimum_support = float(
            servo.get("held_axis_projection_min_support_px", 28.0)
        )
        if peak_support >= minimum_support:
            half_width = window // 2
            lower = max(0, peak_index - half_width)
            upper = min(histogram.size, peak_index + half_width + 1)
            weights = histogram[lower:upper]
            coordinates = np.arange(lower, upper, dtype=np.float64) - radius
            row_coordinate_center = float(
                np.average(coordinates, weights=weights)
                if float(weights.sum()) > 0.0
                else peak_index - radius
            )
            tube_center = (
                np.asarray(target_center, dtype=np.float64)
                + row_coordinate_center * row_axis
            )
            row_error = -row_coordinate_center
            return SidePlaceObservation(
                target_center=tuple(target_center),
                tube_center=tuple(tube_center),
                row_axis=tuple(row_axis),
                row_error_px=float(row_error),
                tube_area_px=int(round(peak_support * window)),
                detection_method="dark-axis-projection",
            )

    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        center = np.asarray(centers[index], dtype=np.float64)
        if not minimum_area <= area <= maximum_area:
            continue
        row_distance = abs(float(np.dot(center - target_center, row_axis)))
        perpendicular_distance = abs(
            float(np.dot(center - target_center, perpendicular))
        )
        if row_distance <= row_search_radius and perpendicular_distance <= float(
            servo.get("tube_perpendicular_search_radius_px", 180.0)
        ):
            candidates.append(
                (row_distance, perpendicular_distance, -area, index, center)
            )
    if not candidates:
        raise RuntimeError(
            "D415 did not find the held tube/tool axis near the selected A-K row"
        )
    _, _, _, index, tube_center = min(candidates)
    row_error = float(np.dot(target_center - tube_center, row_axis))
    return SidePlaceObservation(
        target_center=tuple(target_center),
        tube_center=tuple(tube_center),
        row_axis=tuple(row_axis),
        row_error_px=row_error,
        tube_area_px=int(stats[index, cv2.CC_STAT_AREA]),
        detection_method="red-tube",
    )


def _held_tip_identity(observation) -> dict[str, Any] | None:
    """Carry only measured shaft geometry across placement axis switches."""
    edges = getattr(observation, "tip_edges_x", None)
    center = getattr(observation, "tube_center", None)
    if edges is None or center is None:
        return None
    values = np.asarray([*center, edges[1] - edges[0]], dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or values[2] <= 0:
        raise RuntimeError("D415 previous held-tube identity is invalid")
    return {"center_px": values[:2].tolist(), "width_px": float(values[2])}


def _held_tip_search_bounds(slot_center, row_top, image_height, servo, geometry):
    """Bound tip search by the selected column and fixed servo command Z.

    Height padding is a search allowance, not a calibrated displacement or
    a motion-acceptance test. Entry probes keep their measured tip envelope.
    Untagged legacy/replay callers retain their historical search contract.
    """
    above = float(servo.get("held_tip_search_above_row_px", 65))
    below = float(servo.get("held_tip_search_below_row_px", 35))
    extrapolation = float(servo.get("held_tip_row_max_extrapolation_px", 25))
    y0 = max(0, int(round(row_top)) - int(above))
    y1 = min(image_height, int(round(row_top)) + int(below))
    bottom_min, bottom_max = row_top - extrapolation, row_top + below
    settings = servo.get("held_tip_search_geometry") or {}
    command_z = servo.get("_placement_servo_z_m")
    measured_range = servo.get("_entry_tip_y_range_px")
    if measured_range is not None:
        limits = np.asarray(measured_range, dtype=float)
        if (limits.shape != (2,) or not np.isfinite(limits).all()
                or limits[0] < 12 or limits[1] >= image_height - 4
                or not 2 <= limits[1] - limits[0] <= 200):
            raise RuntimeError("D415 entry tube-bottom Z envelope is invalid")
        bottom_min, bottom_max = limits
        y0 = max(0, min(y0, int(bottom_min) - 90))
        y1 = min(image_height, max(y1, int(bottom_max) + 4))
        geometry["held_tip_search_source"] = "measured_entry_envelope"
    elif settings.get("enabled", False) and command_z is not None:
        reference_z = float(settings.get("reference_z_m", .214))
        height_margin = float(settings.get("height_margin_px_per_m", 4000.))
        maximum_delta = float(settings.get("maximum_height_delta_m", .025))
        target_y = float(slot_center[1])
        values = [command_z, reference_z, height_margin, maximum_delta,
                  target_y, above, below, extrapolation]
        if (not np.isfinite(values).all() or float(command_z) <= 0
                or reference_z <= 0 or height_margin <= 0 or maximum_delta <= 0
                or above < 60 or below < 6 or extrapolation <= 0):
            raise RuntimeError("D415 slot/height tube-bottom search settings are invalid")
        delta_z = float(command_z) - reference_z
        if abs(delta_z) > maximum_delta + 1e-9:
            raise RuntimeError("D415 servo height exceeds its tube-bottom search envelope")
        upward_padding = max(0., delta_z) * height_margin
        downward_padding = max(0., -delta_z) * height_margin
        bottom_min = target_y - extrapolation - upward_padding
        bottom_max = target_y + below + downward_padding
        if bottom_max < 12 or bottom_min > image_height - 5:
            raise RuntimeError("D415 slot/height tube-bottom envelope is outside the image")
        bottom_min = max(12., bottom_min)
        bottom_max = min(float(image_height - 5), bottom_max)
        # Include the gripper connection and a small strip below the allowed
        # bottom. Mask clipping must never manufacture an accepted tube tip.
        y0 = max(0, min(y0, int(np.floor(bottom_min - above))))
        y1 = min(image_height, int(np.ceil(bottom_max)) + 6)
        geometry["held_tip_search_source"] = "slot_and_servo_height"
        geometry["held_tip_search_prediction"] = {
            "slot_center_px": [float(value) for value in slot_center],
            "servo_command_z_m": float(command_z),
            "reference_z_m": reference_z,
            "height_margin_px_per_m": height_margin,
            "upward_padding_px": upward_padding,
            "downward_padding_px": downward_padding,
        }
    else:
        geometry["held_tip_search_source"] = "legacy_row_front"
    return y0, y1, bottom_min, bottom_max


def _lower_body_candidate_mask(mask, maximum_width):
    """Separate narrow lower bodies from wide upper joins using row runs.

    Keep the rounded tip's short runs too; the existing multi-row lower-body
    check measures the straight sides. No upper-component width is involved.
    """
    result = np.zeros_like(mask)
    for y in np.flatnonzero(np.any(mask, axis=1)):
        row = np.pad((mask[y] != 0).astype(np.int8), (1, 1))
        changes = np.diff(row)
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        for left, right in zip(starts, ends):
            if right - left <= maximum_width:
                result[y, left:right] = mask[y, left:right]
    return result


def _observe_side_tip_box_classical(
    image: np.ndarray,
    slot_center: np.ndarray,
    row_axis: np.ndarray,
    row_band: tuple[tuple[float, float], ...],
    rack_bands: tuple[
        tuple[tuple[float, float], ...],
        tuple[tuple[float, float], ...],
    ],
    row_index: int,
    servo: Mapping[str, Any],
    expected_slot_lines: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None,
    precomputed_slot_lines: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None,
) -> SidePlaceObservation:
    """Locate the lower tube body and bottom, then compare two A-K centers."""
    height, width = image.shape[:2]
    row_top = min(row_band[0][1], row_band[3][1])
    geometry = servo.get("_placement_diagnostics")
    if geometry is None:
        geometry = {}
    projection = servo.get("_entry_projection")
    plane_y = float(projection["plane_y_px"] if projection else slot_center[1])
    fixed_mode = servo.get("grid_line_mode", "dynamic") == "fixed"
    registered_inner = (
        None if fixed_mode else measure_registered_inner_geometry(image, plane_y, servo)
    )
    if fixed_mode:
        slot_lines = fixed_slot_lines(image, row_index, servo, geometry)
    elif "_placement_grid_segments" in servo:
        slot_lines = _detect_side_slot_lines(
            image, row_band, rack_bands, row_index,
            dict(servo, _placement_diagnostics=geometry),
            expected_slot_lines=expected_slot_lines,
        )
        geometry["slot_lines_source"] = "deeplsd_live_lattice"
    elif registered_inner is not None:
        slot_lines = tuple(tuple(line) for line in registered_inner["inner_lines"])
        geometry.update(
            slot_lines_source="registered_inner_corners",
            model="registered_inner_corners",
            max_residual_px=float(registered_inner["uncertainty_px"]),
            inner_geometry=registered_inner,
        )
    elif precomputed_slot_lines is None:
        slot_lines = _detect_side_slot_lines(
            image, row_band, rack_bands, row_index,
            dict(servo, _placement_diagnostics=geometry),
            expected_slot_lines=expected_slot_lines,
        )
        geometry["slot_lines_source"] = "side_detector"
    else:
        try:
            slot_lines = tuple(
                (float(line[0]), float(line[1]))
                for line in precomputed_slot_lines
            )
        except (TypeError, ValueError, IndexError):
            raise RuntimeError("D415 precomputed slot divider geometry is invalid") from None
        if len(slot_lines) != 2 or not np.isfinite(np.asarray(slot_lines)).all():
            raise RuntimeError("D415 precomputed slot divider geometry is invalid")
        line_y = float(row_top)
        precomputed_width = (
            slot_lines[1][0] * line_y + slot_lines[1][1]
            - slot_lines[0][0] * line_y - slot_lines[0][1]
        )
        if not np.isfinite(precomputed_width) or precomputed_width <= 0.0:
            raise RuntimeError("D415 precomputed slot divider width is invalid")
        geometry["slot_lines_source"] = "v2_row_lattice"
    if expected_slot_lines is not None:
        expected_width = float(
            (expected_slot_lines[1][0] * float(row_top)
             + expected_slot_lines[1][1])
            - (expected_slot_lines[0][0] * float(row_top)
               + expected_slot_lines[0][1])
        )
        if not np.isfinite(expected_width) or expected_width <= 0.0:
            raise RuntimeError("D415 expected slot divider geometry is invalid")
        gate = max(
            float(servo.get("side_identity_gate_min_px", 5.0)),
            float(servo.get("side_identity_gate_pitch_fraction", 0.55))
            * expected_width,
        )
        changes = []
        for current, expected in zip(slot_lines, expected_slot_lines):
            changes.append(abs(
                (current[0] - expected[0]) * float(row_top)
                + current[1] - expected[1]
            ))
        if max(changes) > gate:
            raise RuntimeError(
                "D415 selected slot divider identity changed: "
                f"drift={max(changes):.1f}px gate={gate:.1f}px"
            )
    search_radius = int(servo.get("held_tip_search_radius_px", 90))
    x0 = max(0, int(round(slot_center[0])) - search_radius)
    x1 = min(width, int(round(slot_center[0])) + search_radius + 1)
    identity = servo.get("_held_tip_identity")
    if identity is not None and servo.get("held_tip_track_roi_enabled", False):
        values = np.asarray([*identity["center_px"], identity["width_px"]], dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all() or values[2] <= 0:
            raise RuntimeError("D415 previous held-tube identity is invalid")
        margin = float(servo.get("held_tip_temporal_max_shift_px", 24.0))
        if not np.isfinite(margin) or margin <= 0:
            raise ValueError("D415 held-tip tracking margin is invalid")
        radius = margin + 0.75 * values[2] + 8
        x0 = max(x0, int(np.floor(values[0] - radius)))
        x1 = min(x1, int(np.ceil(values[0] + radius)) + 1)
        geometry["held_tip_roi_source"] = "verified_held_contour"
        geometry["held_tip_tracking_x_range_px"] = [x0, x1]
    y0, y1, bottom_min, bottom_max = _held_tip_search_bounds(
        slot_center, row_top, height, servo, geometry,
    )
    if x1 - x0 < 30 or y1 - y0 < 60:
        raise RuntimeError("D415 tube-bottom search area is outside the image")
    require_top_clearance = bool(servo.get("held_tip_require_top_clearance", True))
    # Legacy configurations can require an upper shaft above the rack lip.
    # Independent lower-body detection does not use that top-clearance gate.
    top_clearance_tolerance_px = float(
        servo.get("held_tip_top_clearance_tolerance_px", 2.0)
    )
    if (
        not np.isfinite(top_clearance_tolerance_px)
        or not 0.0 <= top_clearance_tolerance_px <= 2.0
    ):
        raise RuntimeError("D415 top-clearance pixel tolerance must be 0..2 px")
    identity = servo.get("_held_tip_identity")
    identity_values = None
    identity_max_shift = float(servo.get("held_tip_temporal_max_shift_px", 24.0))
    if identity is not None:
        identity_values = np.asarray(
            [*identity["center_px"], identity["width_px"]], dtype=float,
        )
        if (identity_values.shape != (3,)
                or not np.isfinite(identity_values).all()
                or identity_values[2] <= 0
                or not np.isfinite(identity_max_shift) or identity_max_shift <= 0):
            raise RuntimeError("D415 previous held-tube identity is invalid")
        geometry["held_tip_identity"] = identity

    def matches_identity(edges, tip_y):
        if identity_values is None:
            return True
        measured = np.array([0.5 * sum(edges), tip_y, edges[1] - edges[0]])
        difference = np.abs(measured - identity_values)
        if (np.any(difference[:2] > identity_max_shift)
                or difference[2] > max(4.0, 0.25 * identity_values[2])):
            candidate_rejections.append({
                "reason": "held_tube_identity_changed",
                "measured_center_px": measured[:2].tolist(),
                "measured_width_px": float(measured[2]),
            })
            return False
        return True

    top_limit = (row_top - int(servo.get("held_tip_min_top_clearance_px", 52))
                 + top_clearance_tolerance_px)
    value = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 2]
    local_value = value[y0:y1, x0:x1]
    fixed_threshold = servo.get("held_tip_dark_value_threshold")
    if fixed_threshold is None:
        otsu_limit, _ = cv2.threshold(
            local_value, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        dark_limit = int(np.clip(
            otsu_limit,
            int(servo.get("held_tip_dark_value_min", 20)),
            int(servo.get("held_tip_dark_value_max", 90)),
        ))
    else:
        try:
            threshold = float(fixed_threshold)
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "D415 fixed dark threshold must be an integer in 0..255"
            ) from error
        if (not np.isfinite(threshold) or not 0 <= threshold <= 255
                or not threshold.is_integer()):
            raise RuntimeError(
                "D415 fixed dark threshold must be an integer in 0..255"
            )
        dark_limit = int(threshold)
    dark = np.zeros((height, width), np.uint8)
    dark[y0:y1, x0:x1] = np.where(
        local_value <= dark_limit, 255, 0
    ).astype(np.uint8)
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    if "_placement_tube_mask" in servo:
        predicted = np.asarray(servo["_placement_tube_mask"])
        if predicted.shape != (height, width) or predicted.dtype != np.uint8:
            raise RuntimeError("D415 learned tube mask has invalid shape/type")
        dark = np.zeros_like(predicted)
        refined = refine_tube_mask(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), predicted)
        dark[y0:y1, x0:x1] = refined[y0:y1, x0:x1]
    # At the raised 0.229 m pose the black shaft can touch a dark rack edge
    # and become one very wide connected component.  Keep only vertically
    # persistent structure for candidate extraction; this separates the
    # narrow carried tube/shaft from a horizontal rack shadow without changing
    # the legacy detector used outside the V1 occlusion-aware mode.
    candidate_mask = dark
    if servo.get("occlusion_aware_lattice", False):
        candidate_mask = cv2.morphologyEx(
            dark, cv2.MORPH_OPEN,
            np.ones((int(servo.get("held_tip_vertical_open_px", 13)), 3),
                    np.uint8),
        )
    full_components = None
    independent_lower_body = not require_top_clearance
    if independent_lower_body:
        # Only the lower strip defines the carried tube. A wider gripper
        # connected above it must neither veto it nor supply its bbox width.
        _, _, full_stats, _ = cv2.connectedComponentsWithStats(candidate_mask)
        full_components = full_stats[1:].tolist()
        candidate_mask = _lower_body_candidate_mask(
            candidate_mask, int(servo.get("held_tip_max_bottom_width_px", 40)),
        )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_mask)
    geometry["held_tip_detection"] = {
        "search_xyxy": [x0, y0, x1, y1],
        "dark_value_limit": dark_limit,
        "threshold_method": ("learned_mask" if "_placement_tube_mask" in servo
                             else "fixed" if fixed_threshold is not None else "otsu"),
        "candidate_region_source": (
            "lower_body_row_runs" if independent_lower_body else "full_component"
        ),
        "require_top_clearance": require_top_clearance,
        "row_top_y": float(row_top),
        "bottom_y_range_px": [float(bottom_min), float(bottom_max)],
        "minimum_top_clearance_px": int(
            servo.get("held_tip_min_top_clearance_px", 52)
        ),
        "top_clearance_tolerance_px": top_clearance_tolerance_px,
        "components": [
            {
                "xywh": [int(value) for value in stats[index, :4]],
                "area_px": int(stats[index, cv2.CC_STAT_AREA]),
                "top_clearance_px": float(
                    row_top - stats[index, cv2.CC_STAT_TOP]
                ),
            }
            for index in range(1, count)
            if stats[index, cv2.CC_STAT_AREA] >= int(
                servo.get("held_tip_min_area_px", 400)
            )
        ],
    }
    if full_components is not None:
        geometry["held_tip_detection"]["full_components_xywha"] = full_components
    maximum_component_width = int(
        servo.get("held_tip_max_component_width_px", 70)
    )
    # A shaft can be joined to a rack shadow without exceeding the normal
    # component-width limit. In that case the upper bbox is only slightly
    # wider than a tube, while the lower body remains the same narrow,
    # identity-bearing strip. Treat near-limit components as merged when
    # the lower-body test below confirms that strip; this keeps the ordinary
    # tube gate strict.
    merged_component_trigger = int(
        servo.get(
            "held_tip_merged_component_trigger_width_px",
            max(50, maximum_component_width - 10),
        )
    )
    if not 8 <= merged_component_trigger <= maximum_component_width:
        raise RuntimeError(
            "D415 merged-component trigger width must be between 8 px and "
            "the normal component-width limit"
        )
    merged_component_width = int(
        servo.get(
            "held_tip_merged_component_max_width_px",
            max(maximum_component_width, 110),
        )
    )
    allow_merged_component = bool(
        servo.get("held_tip_allow_merged_component", False)
    )
    candidates = []
    candidate_rejections = []
    rounded_clearance_candidates = []
    for index in range(1, count):
        x, y, box_width, box_height, area = stats[index]
        bottom = y + box_height - 1
        component_width_ok = (
            independent_lower_body or 8 <= box_width <= maximum_component_width
        )
        merged_component = bool(
            independent_lower_body and allow_merged_component
            and box_width >= merged_component_trigger
        )
        # Reuse the existing narrow/merged lower-width formulas on the
        # extracted region. A slanted body or connected narrow strips may
        # still have a wide bbox; its upper gripper is no longer involved.
        if (
            not independent_lower_body and allow_merged_component
            and merged_component_trigger <= box_width <= merged_component_width
        ):
            # The component may still be below the historical 70 px merged
            # threshold, but a narrow persistent lower body is enough to
            # establish the carried-tube identity. The temporal x gate and
            # lower-width/row gates remain mandatory below.
            component_width_ok = True
            merged_component = True
        if (
            not independent_lower_body and allow_merged_component
            and maximum_component_width < box_width <= merged_component_width
        ):
            # At the 0.229 m pose the dark shaft can touch a rack wall.  The
            # resulting component is wide at its upper end, but its lower
            # body still contains a narrow, persistent group at the tube
            # centre.  Validate that lower group below instead of accepting a
            # wide component by width alone.
            component_width_ok = True
            merged_component = True
        # Row geometry is subpixel, while a component's top is an integer
        # raster coordinate. Only a previously measured, narrow held shaft
        # in the locked slot may use the next raster pixel. Identity is
        # checked again on its lower-body edges before it becomes a candidate.
        rounded_clearance = bool(
            require_top_clearance and identity_values is not None
            and expected_slot_lines is not None
            and not merged_component and top_limit < y <= np.ceil(top_limit)
        )
        if not (
            area >= int(servo.get("held_tip_min_area_px", 400))
            and box_height >= int(servo.get("held_tip_min_height_px", 35))
            and component_width_ok
            and bottom_min <= bottom <= bottom_max
            # When enabled, the legacy gate requires the same component
            # to extend above the lip. Otherwise a detached lower body can
            # qualify on its own bottom, width and identity measurements.
            and (not require_top_clearance or (
                y <= row_top - 35 and (y <= top_limit or rounded_clearance)
            ))
            and box_height >= int(
                servo.get("held_tip_min_vertical_extent_px", 48)
            )
        ):
            candidate_rejections.append({
                "index": int(index),
                "reason": "component_geometry_gate",
                "xywh": [int(x), int(y), int(box_width), int(box_height)],
            })
            continue
        # The rounded final few pixels of the dark tip change width with
        # threshold and exposure. Measure both straight lower-body sides
        # over several rows immediately above that cap instead.
        side_samples = []
        if merged_component:
            minimum_width = int(
                servo.get("held_tip_merged_component_min_bottom_width_px", 18)
            )
        else:
            minimum_width = max(12, int(round(0.5 * box_width)))
        maximum_bottom_width = int(
            servo.get("held_tip_max_bottom_width_px", 40)
        )
        if minimum_width > maximum_bottom_width:
            candidate_rejections.append({
                "index": int(index), "reason": "bottom_width_limits",
            })
            continue
        for sample_y in range(max(y, bottom - 18), bottom - 5):
            positions = np.flatnonzero(labels[sample_y] == index)
            groups = np.split(
                positions, np.flatnonzero(np.diff(positions) > 1) + 1
            ) if positions.size else []
            valid = [
                group for group in groups
                if minimum_width <= group.size <= int(
                    maximum_bottom_width
                )
            ]
            if not valid:
                continue
            group = min(
                valid,
                key=lambda points: abs(
                    0.5 * (points[0] + points[-1]) - slot_center[0]
                ),
            )
            side_samples.append((float(group[0]), float(group[-1])))
        if len(side_samples) < 6:
            candidate_rejections.append({
                "index": int(index),
                "reason": "insufficient_lower_body_rows",
                "sample_count": len(side_samples),
            })
            continue
        edges = tuple(
            float(np.median([sample[side] for sample in side_samples]))
            for side in (0, 1)
        )
        tip_y = float(bottom)
        row_limits = _side_detected_slot_limits_at_y(slot_lines, tip_y)
        tip_x = 0.5 * (edges[0] + edges[1])
        if not matches_identity(edges, tip_y):
            continue
        temporal_x = servo.get("_temporal_tube_center_x")
        if temporal_x is not None:
            temporal_max_shift = float(
                servo.get("held_tip_temporal_max_shift_px", 24.0)
            )
            if (
                not np.isfinite(float(temporal_x))
                or not np.isfinite(temporal_max_shift)
                or temporal_max_shift <= 0.0
            ):
                raise RuntimeError(
                    "D415 temporal held-tube identity gate is invalid"
                )
            if abs(tip_x - float(temporal_x)) > temporal_max_shift:
                geometry.setdefault("temporal_rejections", []).append({
                    "tip_x": float(tip_x),
                    "previous_x": float(temporal_x),
                    "shift_px": float(abs(tip_x - float(temporal_x))),
                    "max_shift_px": temporal_max_shift,
                })
                continue
        row_center_x = 0.5 * (row_limits[0] + row_limits[1])
        if rounded_clearance:
            rounded_clearance_candidates.append(int(index))
        candidates.append((
            abs(tip_x - row_center_x), -int(area), index,
            edges, tip_y, row_limits, False,
        ))
    geometry.setdefault("held_tip_detection", {})[
        "candidate_rejections"
    ] = candidate_rejections
    geometry["held_tip_detection"]["identity_raster_rounding_candidates"] = (
        rounded_clearance_candidates
    )
    geometry["held_tip_detection"].setdefault("fallback_used", False)
    geometry["held_tip_detection"].setdefault("fallback_candidates", 0)

    # A single median batch can briefly lose the narrow lower strip when the
    # black shaft touches a rack wall.  V2 enables this fallback explicitly:
    # it relaxes only the pixel-count gates, keeps the locked divider pair and
    # temporal identity gate, and requires a stable narrow strip over several
    # rows.  It is therefore a recovery path for a known occlusion failure,
    # not a second unrestricted detector.
    fallback_used = False
    if not candidates and bool(servo.get("held_tip_fallback_enabled", False)):
        fallback_min_area = max(
            200,
            int(round(0.65 * float(servo.get("held_tip_min_area_px", 400)))),
        )
        fallback_min_height = max(
            30, int(servo.get("held_tip_min_height_px", 35)) - 8
        )
        fallback_clearance = max(
            0,
            int(servo.get("held_tip_fallback_clearance_px", 8)),
        )
        fallback_min_rows = int(servo.get("held_tip_fallback_min_rows", 4))
        fallback_max_edge_spread = float(
            servo.get("held_tip_fallback_max_edge_spread_px", 3.5)
        )
        fallback_max_center_distance = float(
            servo.get("held_tip_fallback_max_center_distance_px", 60.0)
        )
        if not 3 <= fallback_min_rows <= 12:
            raise RuntimeError(
                "D415 fallback lower-body row count must be between 3 and 12"
            )
        if not (
            np.isfinite(fallback_max_edge_spread)
            and 0.0 < fallback_max_edge_spread <= 8.0
            and np.isfinite(fallback_max_center_distance)
            and fallback_max_center_distance > 0.0
        ):
            raise RuntimeError("D415 fallback geometry limits are invalid")
        fallback_max_bottom_width = int(
            servo.get(
                "held_tip_fallback_max_bottom_width_px",
                max(40, min(60, merged_component_width)),
            )
        )
        if not 12 <= fallback_max_bottom_width <= merged_component_width:
            raise RuntimeError(
                "D415 fallback lower-body width must be between 12 px and "
                "the merged-component width"
            )
        geometry["held_tip_detection"]["fallback_max_bottom_width_px"] = (
            fallback_max_bottom_width
        )
        fallback_rejections = []
        fallback_candidates = []
        for index in range(1, count):
            x, y, box_width, box_height, area = stats[index]
            bottom = y + box_height - 1
            width_ok = 8 <= box_width <= maximum_component_width
            if (
                allow_merged_component
                and maximum_component_width < box_width <= merged_component_width
            ):
                width_ok = True
            geometry_ok = (
                area >= fallback_min_area
                and box_height >= fallback_min_height
                and width_ok
                and bottom_min <= bottom <= bottom_max
                and (not require_top_clearance or (
                    y <= row_top - 30 and y <= row_top - int(
                        servo.get("held_tip_min_top_clearance_px", 52)
                    ) + top_clearance_tolerance_px + fallback_clearance
                ))
                and box_height >= max(
                    40, int(servo.get("held_tip_min_vertical_extent_px", 48)) - 8
                )
            )
            if not geometry_ok:
                fallback_rejections.append({
                    "index": int(index),
                    "reason": "fallback_geometry_gate",
                    "xywh": [int(x), int(y), int(box_width), int(box_height)],
                    "area_px": int(area),
                    "bottom_y": int(bottom),
                })
                continue
            minimum_width = max(
                10,
                int(
                    servo.get(
                        "held_tip_merged_component_min_bottom_width_px", 18
                    )
                    - 4
                )
                if box_width > maximum_component_width
                else int(round(0.4 * box_width)),
            )
            maximum_bottom_width = int(
                servo.get("held_tip_max_bottom_width_px", 40)
            ) + 4
            maximum_bottom_width = max(
                maximum_bottom_width, fallback_max_bottom_width
            )
            side_samples = []
            for sample_y in range(max(y, bottom - 22), bottom - 4):
                positions = np.flatnonzero(labels[sample_y] == index)
                groups = (
                    np.split(
                        positions, np.flatnonzero(np.diff(positions) > 1) + 1
                    )
                    if positions.size
                    else []
                )
                valid = [
                    group for group in groups
                    if minimum_width <= group.size <= maximum_bottom_width
                ]
                if not valid:
                    continue
                group = min(
                    valid,
                    key=lambda points: abs(
                        0.5 * (points[0] + points[-1]) - slot_center[0]
                    ),
                )
                side_samples.append((float(group[0]), float(group[-1])))
            if len(side_samples) < fallback_min_rows:
                fallback_rejections.append({
                    "index": int(index),
                    "reason": "fallback_insufficient_lower_body_rows",
                    "sample_count": len(side_samples),
                })
                continue
            edges = tuple(
                float(np.median([sample[side] for sample in side_samples]))
                for side in (0, 1)
            )
            edge_spread = max(
                float(np.ptp([sample[side] for sample in side_samples]))
                for side in (0, 1)
            )
            if edge_spread > fallback_max_edge_spread:
                fallback_rejections.append({
                    "index": int(index),
                    "reason": "fallback_edge_spread",
                    "edge_spread_px": float(edge_spread),
                    "max_edge_spread_px": float(fallback_max_edge_spread),
                    "sample_count": len(side_samples),
                })
                continue
            tip_y = float(bottom)
            row_limits = _side_detected_slot_limits_at_y(slot_lines, tip_y)
            tip_x = 0.5 * (edges[0] + edges[1])
            if not matches_identity(edges, tip_y):
                continue
            temporal_x = servo.get("_temporal_tube_center_x")
            if temporal_x is not None:
                temporal_max_shift = float(
                    servo.get("held_tip_temporal_max_shift_px", 24.0)
                )
                if abs(tip_x - float(temporal_x)) > temporal_max_shift:
                    geometry.setdefault("temporal_rejections", []).append({
                        "tip_x": float(tip_x),
                        "previous_x": float(temporal_x),
                        "shift_px": float(abs(tip_x - float(temporal_x))),
                        "max_shift_px": temporal_max_shift,
                        "fallback": True,
                    })
                    continue
            row_center_x = 0.5 * (row_limits[0] + row_limits[1])
            if abs(tip_x - row_center_x) > fallback_max_center_distance:
                fallback_rejections.append({
                    "index": int(index),
                    "reason": "fallback_center_distance",
                    "center_distance_px": float(abs(tip_x - row_center_x)),
                    "max_center_distance_px": float(
                        fallback_max_center_distance
                    ),
                })
                continue
            fallback_candidates.append((
                abs(tip_x - row_center_x), -int(area), index,
                edges, tip_y, row_limits, True,
            ))
        if fallback_candidates:
            candidates = fallback_candidates
            fallback_used = True
            geometry["held_tip_detection"]["fallback_used"] = True
            geometry["held_tip_detection"]["fallback_candidates"] = len(
                fallback_candidates
            )
        else:
            geometry["held_tip_detection"]["fallback_used"] = False
        geometry["held_tip_detection"]["fallback_rejections"] = (
            fallback_rejections
        )
    if not candidates:
        raise RuntimeError(
            "D415 cannot verify the tube bottom near the selected row"
        )
    candidates.sort()
    if len(candidates) > 1:
        # Do not silently select a neighbouring dark tube when two candidates
        # are geometrically plausible.  A small score gap is an identity
        # ambiguity, not a reason to continue toward the rack.
        margin = float(servo.get("held_tip_candidate_margin_px", 14.0))
        if candidates[1][0] - candidates[0][0] < margin:
            raise RuntimeError(
                "D415 held-tube identity is ambiguous under rack occlusion"
            )
    _, _, index, tip_edges, tip_y, row_limits, candidate_is_fallback = candidates[0]
    x, y, box_width, box_height, _ = stats[index]
    tip_x = 0.5 * (tip_edges[0] + tip_edges[1])
    tip_center = np.asarray([tip_x, tip_y], dtype=np.float64)
    target = np.asarray(
        [0.5 * (row_limits[0] + row_limits[1]), tip_y],
        dtype=np.float64,
    )
    image_row_axis = np.asarray(row_axis, dtype=np.float64)
    error = float(np.dot(target - tip_center, image_row_axis))
    overhang = max(
        0.0, row_limits[0] - tip_edges[0],
        tip_edges[1] - row_limits[1],
    )
    observation = SidePlaceObservation(
        target_center=(float(target[0]), float(target[1])),
        tube_center=(tip_x, tip_y),
        row_axis=tuple(float(value) for value in image_row_axis),
        row_error_px=error,
        tube_area_px=int(stats[index, cv2.CC_STAT_AREA]),
        detection_method=(
            "tube-bottom-row-center-fallback"
            if candidate_is_fallback or fallback_used
            else "tube-bottom-row-center"
        ),
        tube_box_xyxy=(int(x), int(y), int(x + box_width),
                       int(y + box_height)),
        tip_edges_x=tip_edges,
        row_limits_at_tip_x=row_limits,
        tip_overhang_px=overhang,
        slot_divider_lines=slot_lines,
        boundary_model=str(geometry.get("model", "legacy")),
    )
    shaft = measure_shaft_geometry(labels, index, tip_x, tip_y)
    if shaft is not None:
        geometry["measured_shaft"] = shaft
        observation = replace(observation, shaft_dx_dy=shaft["dx_dy"],
                              shaft_width_px=shaft["width_px"],
                              tube_measurement_uncertainty_px=shaft["residual_px"])
    inner = registered_inner
    if inner is None:
        inner = measure_inner_geometry(image, slot_lines, plane_y, servo, geometry)
    if inner is not None:
        observation = replace(
            observation, inner_slot_lines=tuple(tuple(v) for v in inner["inner_lines"]),
            entry_gate_line=tuple(inner["gate_line"]),
            inner_boundary_uncertainty_px=float(inner["uncertainty_px"]),
            entry_gate_uncertainty_px=float(inner["gate_uncertainty_px"]),
            boundary_model=inner["source"],
        )
    if projection is not None:
        observation = project_side_entry_observation(observation, projection, geometry)
    return observation


def _observe_side_tip_box(
    image, slot_center, row_axis, row_band, rack_bands, row_index, servo,
    expected_slot_lines=None, precomputed_slot_lines=None,
):
    """Route proposals through all existing side geometry and identity gates."""
    diagnostics = servo.get("_placement_diagnostics")
    if diagnostics is None:
        diagnostics = {}

    def detector(effective, output):
        return _observe_side_tip_box_classical(
            image, slot_center, row_axis, row_band, rack_bands, row_index,
            dict(effective, _placement_diagnostics=output),
            expected_slot_lines, precomputed_slot_lines,
        )

    return dispatch_placement_detection(image, servo, "side", diagnostics, detector)


def project_side_entry_observation(observation, projection, geometry=None):
    """Compare a carried tube's vertical trajectory with the actual slot plane."""
    if observation.tip_edges_x is None or observation.slot_divider_lines is None:
        raise RuntimeError("entry projection requires independent tube and slot edges")
    plane_y = float(projection["plane_y_px"])
    vertical_slope = float(projection["dx_dy"])
    if observation.entry_gate_line is not None:
        a, b, c = observation.entry_gate_line
        k = observation.tube_center[0] - vertical_slope * observation.tube_center[1]
        denominator = a * vertical_slope + b
        if abs(denominator) < 0.2:
            raise RuntimeError("entry vertical projection is parallel to the measured gate")
        plane_y = float((-c-a*k) / denominator)
    dy = plane_y - float(observation.tube_center[1])
    if not np.isfinite([plane_y, vertical_slope, dy]).all() or abs(dy) > 100:
        raise RuntimeError("entry projection exceeds its validated image range")
    projected_x = observation.tube_center[0] + vertical_slope * dy
    width = observation.tip_edges_x[1] - observation.tip_edges_x[0]
    projected_width = max(width, width + float(projection["width_dx_dy"]) * dy)
    if observation.shaft_width_px is not None:
        projected_width = max(projected_width, float(observation.shaft_width_px))
    tilt_allowance = 0.0
    if observation.shaft_dx_dy is not None and projection.get("release_tcp_z_m") is not None:
        inserted_y = abs(float(projection["dy_dz_px_per_m"]))*max(
            0, float(projection["estimated_plane_tcp_z_m"])-float(projection["release_tcp_z_m"]))
        tilt_allowance = abs(observation.shaft_dx_dy-vertical_slope)*inserted_y
    if not np.isfinite([projected_x, projected_width]).all() or not 10 <= projected_width <= 50:
        raise RuntimeError("entry projection has implausible held-tube width")
    radius = 0.5 * projected_width
    physical_inner = observation.inner_slot_lines is not None
    limits = _side_detected_slot_limits_at_y(
        observation.inner_slot_lines if physical_inner else observation.slot_divider_lines, plane_y)
    target_x = 0.5 * sum(limits)
    model_error = 0.0 if geometry is None else float(
        geometry.get("locked_model_spread_max_px", geometry.get("max_residual_px", 0.0))
    )
    if physical_inner:
        model_error = float(observation.inner_boundary_uncertainty_px)
    uncertainty = (
        float(projection["uncertainty_px"])
        + float(projection.get("slope_uncertainty", 0.0)) * abs(dy)
        + model_error
        + abs(vertical_slope) * float(observation.entry_gate_uncertainty_px)
        + float(observation.tube_measurement_uncertainty_px)
        + tilt_allowance
    )
    if not np.isfinite(uncertainty) or uncertainty < 0.5:
        raise RuntimeError("entry projection requires finite measurement uncertainty")
    divider_half_width = 0.0 if physical_inner else float(projection.get("divider_half_width_px", 2.0))
    if not np.isfinite(divider_half_width) or not (divider_half_width == 0 and physical_inner
                                                or 1.0 <= divider_half_width <= 4.0):
        raise RuntimeError("entry projection requires measured divider width allowance")
    left_margin = projected_x - radius - limits[0] - divider_half_width
    right_margin = limits[1] - projected_x - radius - divider_half_width
    details = {
        "plane_y_px": plane_y, "source_y_px": observation.tube_center[1],
        "source_x_px": observation.tube_center[0], "projected_x_px": projected_x,
        "projected_width_px": projected_width, "uncertainty_px": uncertainty,
        "divider_half_width_px": divider_half_width,
        "left_margin_px": left_margin, "right_margin_px": right_margin,
        "clearance_px": min(left_margin, right_margin) - uncertainty,
        "physical_inner_edges": physical_inner,
        "boundary_source": observation.boundary_model,
        "gate_uncertainty_px": observation.entry_gate_uncertainty_px,
        "shaft_tilt_allowance_px": tilt_allowance,
    }
    return replace(
        observation,
        target_center=(target_x, plane_y), tube_center=(projected_x, plane_y),
        axis_source_center=observation.tube_center,
        row_error_px=float((target_x - projected_x) * observation.row_axis[0]),
        tip_edges_x=(projected_x - radius, projected_x + radius),
        row_limits_at_tip_x=limits,
        tip_overhang_px=max(0.0, -left_margin, -right_margin),
        entry_projection=details,
    )


def _wrist_shaft_edges(
    gray: np.ndarray,
    red_stats: np.ndarray,
    red_x: float,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[float, float]:
    """Match the same two shaft edges across two bands above the red cap."""
    height, width = gray.shape
    cap_top = int(red_stats[cv2.CC_STAT_TOP])
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gradient = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    bands = []
    for start, end in ((70, 45), (45, 20)):
        y0 = max(0, cap_top - start)
        y1 = min(height, cap_top - end)
        if y1 - y0 < 12:
            raise RuntimeError("D435 shaft is too close to the image top")
        profile = np.median(gradient[y0:y1], axis=0)
        left_range = range(max(0, int(red_x - 43)), max(0, int(red_x - 15)))
        right_range = range(min(width, int(red_x + 8)), min(width, int(red_x + 36)))
        if not left_range or not right_range:
            raise RuntimeError("D435 shaft sides are outside the image")
        lefts = [
            x for x in left_range
            if profile[x] <= -45
            and profile[x] <= profile[x - 1]
            and profile[x] < profile[x + 1]
        ]
        rights = [
            x for x in right_range
            if profile[x] >= 45
            and profile[x] >= profile[x - 1]
            and profile[x] > profile[x + 1]
        ]
        if not lefts or not rights:
            raise RuntimeError("D435 could not verify both shaft sides")
        pairs = [
            (left, right, float(-profile[left] + profile[right]))
            for left in lefts for right in rights
            if 32 <= right - left <= 65
            and abs(0.5 * (left + right) - red_x) <= 15
        ]
        if not pairs:
            raise RuntimeError("D435 shaft side spacing is implausible")
        bands.append((y0, y1, pairs))
    if diagnostics is not None:
        diagnostics["shaft_band_candidates"] = [
            {
                "y_range": [y0, y1],
                "pairs": [
                    [left, right, round(score, 1)]
                    for left, right, score in sorted(
                        pairs, key=lambda pair: pair[2], reverse=True
                    )[:8]
                ],
            }
            for y0, y1, pairs in bands
        ]
    consistent = [
        (first, second)
        for first in bands[0][2] for second in bands[1][2]
        if abs(first[0] - second[0]) <= 6
        and abs(first[1] - second[1]) <= 6
    ]
    if not consistent:
        raise RuntimeError("D435 shaft sides disagree across image bands")
    first, second = max(
        consistent,
        key=lambda pair: (
            pair[0][2] + pair[1][2]
            - 2.0 * abs(
                0.25 * sum(pair[0][:2] + pair[1][:2]) - red_x
            )
            - 3.0 * (
                abs(pair[0][0] - pair[1][0])
                + abs(pair[0][1] - pair[1][1])
            )
        ),
    )
    if diagnostics is not None:
        diagnostics["shaft_selected_band_pairs"] = [
            [float(pair[0]), float(pair[1])] for pair in (first, second)
        ]
    return tuple(
        float(np.median([first[side], second[side]]))
        for side in (0, 1)
    )


def _wrist_held_body_edges(
    gray: np.ndarray, component: np.ndarray, stats: np.ndarray,
) -> tuple[float, float]:
    """Require a long red body enclosed by both dark gripper fingers.

    Rack walls above seated caps can mimic dark shaft edges. At the raised
    placement pose the held red body instead extends into the lower tool
    region, with persistent dark fingers on both sides.
    """
    height, width = gray.shape
    _x, top, _body_width, body_height, _area = stats
    bottom = int(top + body_height)
    if bottom < .80 * height:
        raise RuntimeError(
            "D435 red candidate lacks an elongated lower held body"
        )
    # A held body can touch a seated red cap in the colour mask, especially
    # after closing small gaps.  The bounding box of that merged component
    # describes several tubes.  Measure the foreground runs enclosed by the
    # fingers instead of rejecting the entire component's aspect ratio.
    pairs = []
    supported = np.zeros_like(component, dtype=np.uint8)
    start = max(int(top), int(.65 * height))
    for y in range(start, min(height, bottom)):
        points = np.flatnonzero(component[y])
        if len(points) < 15:
            continue
        runs = np.split(points, np.flatnonzero(np.diff(points) > 1) + 1)
        for run in runs:
            left, right = int(run[0]), int(run[-1])
            span = right - left + 1
            if not 20 <= span <= .14 * width:
                continue
            if left < 15 or right + 15 >= width:
                continue
            dark = [np.median(gray[y, left - 14:left - 3]),
                    np.median(gray[y, right + 4:right + 15])]
            if max(dark) <= 70:
                pairs.append((y, left, right))
                supported[y, left:right + 1] = 1
    if len(pairs) < 30:
        raise RuntimeError(
            "D435 held body lacks continuous bilateral gripper evidence"
        )
    _, profiles = cv2.connectedComponents(supported)
    values = np.asarray(pairs, dtype=np.float64)
    valid = []
    for label in range(1, int(profiles.max()) + 1):
        selected = np.asarray([
            pair for pair in values
            if profiles[int(pair[0]), int(.5 * (pair[1] + pair[2]))] == label
        ])
        if len(selected) < 30 or np.ptp(selected[:, 0]) < .10 * height:
            continue
        centers = .5 * (selected[:, 1] + selected[:, 2])
        if np.ptp(np.percentile(centers, [10, 90])) > 5.0:
            continue
        left, right = np.median(selected[:, 1:], axis=0)
        center = .5 * (left + right)
        span = right - left + 1
        # Verify elongation on the isolated shaft core.  A round rack cap
        # between dark rack walls must still fail this gate.
        core_left = int(round(center - .25 * span))
        core_right = int(round(center + .25 * span)) + 1
        core_rows = np.mean(
            component[:, core_left:core_right] != 0, axis=1
        ) >= .80
        anchor = int(np.median(selected[:, 0]))
        body_top, body_bottom = anchor, anchor
        while body_top > int(top) and core_rows[body_top - 1]:
            body_top -= 1
        while body_bottom + 1 < min(height, bottom) and core_rows[body_bottom + 1]:
            body_bottom += 1
        if body_bottom - body_top + 1 < 1.7 * span:
            continue
        valid.append((float(left), float(right)))
    if len(valid) != 1:
        raise RuntimeError(
            "D435 held body lacks a unique elongated shaft with continuous "
            f"bilateral gripper evidence: {len(valid)} profiles"
        )
    return valid[0]


def _select_wrist_slot_boundaries(
    hsv: np.ndarray,
    clusters: list[tuple[float, float, float]],
    tube_x: float,
    column: int,
    config: Mapping[str, Any],
    diagnostics: dict[str, Any] | None,
    gray: np.ndarray | None = None,
    expected_boundaries: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Anchor the requested slot to either verified yellow rack side."""
    from .wrist_frame_anchor import select_frame_indexed_boundaries

    height, width = hsv.shape[:2]
    boundaries, measured_pitch = select_frame_indexed_boundaries(
        hsv, clusters, tube_x, column, config, diagnostics,
    )
    boundaries = list(boundaries)
    if gray is not None:
        blurred = cv2.GaussianBlur(
            gray.astype(np.float32), (3, 3), 0.5
        )
        offset = max(5, min(10, int(round(0.15 * measured_pitch))))
        contrast = (
            blurred[:, offset:-offset]
            - 0.5 * (blurred[:, :-2 * offset] + blurred[:, 2 * offset:])
        )
        profile = np.mean(
            contrast[int(0.30 * height):int(0.46 * height)], axis=0
        )
        refined = []
        for boundary in boundaries:
            search = int(round(0.20 * measured_pitch))
            left = max(offset, int(round(boundary)) - search)
            right = min(width - offset, int(round(boundary)) + search + 1)
            values = profile[left - offset:right - offset]
            if values.size and float(np.max(values)) >= 8.0:
                refined.append(float(left + int(np.argmax(values))))
            else:
                refined.append(boundary)
        if diagnostics is not None:
            diagnostics["hough_boundaries_px"] = boundaries
            diagnostics["ridge_refined_boundaries_px"] = refined
        boundaries = refined
        if not 0.75 * measured_pitch <= boundaries[1] - boundaries[0] <= (
            1.25 * measured_pitch
        ):
            raise RuntimeError("D435 refined slot divider pitch is inconsistent")
    result = (boundaries[0], boundaries[1])
    if expected_boundaries is not None:
        expected_left, expected_right = (
            float(expected_boundaries[0]), float(expected_boundaries[1])
        )
        expected_pitch = expected_right - expected_left
        if expected_pitch <= 0.0 or not np.isfinite(expected_pitch):
            raise RuntimeError("D435 expected slot divider pitch is invalid")
        gate = max(
            float(config.get("column_identity_gate_min_px", 5.0)),
            float(config.get("column_identity_gate_pitch_fraction", 0.24))
            * expected_pitch,
        )
        if (
            abs(result[0] - expected_left) > gate
            or abs(result[1] - expected_right) > gate
        ):
            raise RuntimeError(
                "D435 indexed slot divider identity changed: "
                f"detected={result[0]:.1f}/{result[1]:.1f}px "
                f"expected={expected_left:.1f}/{expected_right:.1f}px "
                f"gate={gate:.1f}px"
            )
    return result


def _verify_wrist_slot_tracking(
    tracked: tuple[float, float],
    detected: tuple[float, float],
    expected_pitch: float,
) -> None:
    """Reject a divider track that no longer identifies the indexed slot."""
    gate = max(5.0, 0.23 * expected_pitch)
    if any(abs(a - b) > gate for a, b in zip(tracked, detected)):
        raise RuntimeError(
            "D435 tracked dividers disagree with the indexed target slot"
        )


def detect_wrist_column(
    image, config, expected_boundaries=None, diagnostics=None,
    tracked_boundaries=None, target_column=None, expected_tube_center_x=None,
    expected_tube_edges=None,
):
    """Select an optional proposal source without weakening the servo gates."""
    output = {} if diagnostics is None else diagnostics

    def detector(effective, evidence):
        return _detect_wrist_column_classical(
            image, effective, expected_boundaries, evidence, tracked_boundaries,
            target_column, expected_tube_center_x, expected_tube_edges,
        )

    return dispatch_placement_detection(image, config, "wrist", output, detector)


def _detect_wrist_column_classical(
    image: np.ndarray,
    config: Mapping[str, Any],
    expected_boundaries: tuple[float, float] | None = None,
    diagnostics: dict[str, Any] | None = None,
    tracked_boundaries: tuple[float, float] | None = None,
    target_column: int | None = None,
    expected_tube_center_x: float | None = None,
    expected_tube_edges: tuple[float, float] | None = None,
) -> WristColumnObservation:
    """Measure the shaft against the two dividers of the indexed slot."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("D435 column-servo image must be one BGR frame")
    height, width = image.shape[:2]
    scale = float(min(height, width))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if "_placement_tube_mask" in config and (target_column is None or not config.get("held_gray_tip_enabled", False)):
        raise RuntimeError("D435 learned silhouette requires the numbered gray-tip detector")
    if target_column is not None and config.get("held_gray_tip_enabled", False):
        tip_diagnostics = {} if diagnostics is None else diagnostics
        if "_placement_tube_mask" in config:
            shaft_edges, shaft_sample_y_range, sample_y, shaft_side_lines = measure_segmented_wrist_tip(
                gray, config["_placement_tube_mask"], config, expected_tube_center_x,
                tip_diagnostics, previous_edges=expected_tube_edges,
            )
        else:
            shaft_edges, shaft_sample_y_range, sample_y, shaft_side_lines = measure_gray_tip(
                gray, config, expected_tube_center_x, tip_diagnostics,
                previous_edges=expected_tube_edges,
            )
        tube = np.asarray([.5 * sum(shaft_edges), sample_y])
        tube_detection_method = "gray-tube-bottom-contour"
        # Mask the measured silhouette and the fixed gripper footprint when
        # looking for background dividers; no color mask is used here.
        occlusion_mask = np.zeros((height, width), np.uint8)
        ys = [sample_y, shaft_sample_y_range[1]]
        polygon = np.asarray([
            [np.polyval(shaft_side_lines[0], y), y] for y in ys
        ] + [
            [np.polyval(shaft_side_lines[1], y), y] for y in reversed(ys)
        ], dtype=np.int32)
        cv2.fillConvexPoly(occlusion_mask, polygon, 255)
        cv2.rectangle(occlusion_mask,
                      (int(285 * width / 640), int(325 * height / 480)),
                      (int(400 * width / 640), height - 1), 255, -1)
        if "_placement_occlusion_mask" in config:
            occlusion_mask = cv2.bitwise_or(occlusion_mask, config["_placement_occlusion_mask"])
        if diagnostics is not None:
            diagnostics["tube_center_px"] = tube.tolist()
            diagnostics["tube_detection_method"] = tube_detection_method
            diagnostics["expected_boundaries_px"] = expected_boundaries
    else:
        red = np.zeros((height, width), np.uint8)
        for lower, upper in config["tube_hue_ranges"]:
            red[
                (hsv[..., 0] >= int(lower))
                & (hsv[..., 0] <= int(upper))
                & (hsv[..., 1] >= int(config["tube_min_saturation"]))
            ] = 255
        red = cv2.morphologyEx(
            red, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
        )
        if diagnostics is not None:
            diagnostics["red_mask"] = red
            diagnostics["expected_boundaries_px"] = expected_boundaries
        count, labels, stats, centers = cv2.connectedComponentsWithStats(red)
        minimum_area = max(
            20,
            int(
                float(config.get("placement_tube_area_min_fraction", 0.002))
                * height
                * width
            ),
        )
        maximum_area = int(
            float(config.get("placement_tube_area_max_fraction", 0.12))
            * height
            * width
        )
        expected = np.asarray(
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
            if minimum_area <= int(stats[index, cv2.CC_STAT_AREA]) <= maximum_area
            and float(config.get("placement_tube_center_min_x_fraction", 0.30))
            * width
            <= float(centers[index, 0])
            <= float(config.get("placement_tube_center_max_x_fraction", 0.70))
            * width
            and float(centers[index, 1])
            >= float(config.get("placement_tube_center_min_y_fraction", 0.35))
            * height
        ]
        if not candidates:
            raise RuntimeError("D435 did not find the held red tube for column alignment")
        temporal_center_x = None
        if expected_tube_center_x is not None:
            try:
                candidate_center_x = float(expected_tube_center_x)
            except (TypeError, ValueError):
                candidate_center_x = float("nan")
            if np.isfinite(candidate_center_x):
                temporal_center_x = candidate_center_x
        ranked_candidates = sorted(
            candidates,
            key=lambda index: (
                abs(float(centers[index, 0]) - temporal_center_x)
                if temporal_center_x is not None
                else float("inf"),
                float(
                    np.linalg.norm(
                        (np.asarray(centers[index]) - expected)
                        / np.asarray([width, height])
                    )
                ),
            ),
        )
        # A seated cap can have rack walls above it that mimic shaft edges.
        # Require the lower elongated body between both gripper fingers instead.
        shaft_edges = None
        tube_label = ranked_candidates[0]
        if (
            target_column is not None
            and config.get("held_tube_identity_guard", False)
            and config.get("held_body_identity_guard", False)
        ):
            identity_errors = []
            held_candidates = []
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for candidate in ranked_candidates:
                try:
                    candidate_edges = _wrist_held_body_edges(
                        gray, labels == candidate, stats[candidate],
                    )
                except RuntimeError as error:
                    identity_errors.append(f"{candidate}:{error}")
                    continue
                held_candidates.append((candidate, candidate_edges))
            if diagnostics is not None:
                diagnostics["held_identity_candidates"] = len(ranked_candidates)
                diagnostics["held_identity_rejected"] = identity_errors
                diagnostics["held_identity_valid_labels"] = [
                    int(c[0]) for c in held_candidates
                ]
                diagnostics["held_identity_method"] = (
                    "lower_body_between_gripper_fingers"
                )
            if len(held_candidates) != 1 and temporal_center_x is None:
                # A rack may expose several red caps with a valid lower-body
                # profile.  Without a stationary prior, ambiguous evidence is a
                # hard hold; it is never resolved by the nearest cap alone.
                raise RuntimeError(
                    "D435 could not uniquely identify the held tube body "
                    "among red caps"
                )
            if temporal_center_x is not None:
                # A prior frame can safely disambiguate only one candidate near
                # the carried tube.  Apply this gate even to a single candidate
                # so a replacement cap cannot silently take over.
                expected_pitch_for_gate = float(
                    config.get("placement_grid_expected_horizontal_pitch_px", 56.0)
                )
                configured_gate = float(
                    config.get(
                        "held_tube_temporal_max_shift_px",
                        0.50 * expected_pitch_for_gate,
                    )
                )
                # Keep the prior inside the neighbouring-slot separation.  The
                # lower bound absorbs sub-pixel detector jitter; the pitch cap
                # prevents a seated tube in the adjacent opening from becoming a
                # valid carried-tube replacement.
                temporal_gate = min(
                    max(18.0, configured_gate),
                    0.45 * expected_pitch_for_gate,
                )
                # The rack can translate in the wrist image while the held shaft
                # remains fixed in the camera.  Compare the prior with the
                # lower-body shaft midpoint, rather than the red component
                # centroid (which is biased by a cap or a merged rack opening).
                near_temporal = [
                    item for item in held_candidates
                    if abs(
                        0.5 * (float(item[1][0]) + float(item[1][1]))
                        - temporal_center_x
                    ) <= temporal_gate
                ]
                if len(near_temporal) != 1:
                    raise RuntimeError(
                        "D435 could not uniquely identify the held tube body "
                        "near its stationary temporal track"
                    )
                tube_label, shaft_edges = near_temporal[0]
                if diagnostics is not None:
                    diagnostics["held_identity_temporal_center_x"] = (
                        temporal_center_x
                    )
                    diagnostics["held_identity_temporal_gate_px"] = temporal_gate
                    diagnostics["held_identity_temporal_candidates"] = [
                        int(item[0]) for item in near_temporal
                    ]
            else:
                tube_label, shaft_edges = held_candidates[0]
            if diagnostics is not None:
                diagnostics["held_identity_selected_label"] = int(tube_label)
                diagnostics["held_identity_component_bbox"] = [
                    int(value) for value in stats[tube_label, :4]
                ]
                diagnostics["held_identity_shaft_edges_px"] = list(shaft_edges)
        tube = np.asarray(centers[tube_label], dtype=np.float64)
        if diagnostics is not None:
            diagnostics["tube_center_px"] = tube.tolist()

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        shaft_sample_y_range = None
        shaft_side_lines = None
        tube_detection_method = "legacy-shaft-axis"
        if target_column is not None and config.get("held_upper_tip_enabled", False):
            if (shaft_edges is None or not config.get("held_body_identity_guard", False)
                    or not config.get("held_tube_identity_guard", False)):
                raise RuntimeError("D435 upper tube-bottom measurement requires held-body identity")
            tip_diagnostics = {} if diagnostics is None else diagnostics
            shaft_edges, shaft_sample_y_range, sample_y = measure_upper_tip(
                gray, labels == tube_label, shaft_edges, tip_diagnostics,
            )
            shaft_side_lines = tuple(tuple(line) for line in
                                     tip_diagnostics["upper_tip_edge_lines"])
            tube = np.asarray([.5 * sum(shaft_edges), sample_y])
            tube_detection_method = "upper-tube-bottom-edges"
            if temporal_center_x is not None and abs(tube[0] - temporal_center_x) > 6.:
                raise RuntimeError("D435 upper tube-bottom center left its stationary track")
            if diagnostics is not None:
                diagnostics["tube_center_px"] = tube.tolist()
                diagnostics["tube_detection_method"] = tube_detection_method
        occlusion_mask = np.where(labels == tube_label, 255, 0).astype(np.uint8)
    reference_y = float(tube[1])
    if target_column is not None:
        reference_y = 0.42 * height
        if shaft_edges is None:
            shaft_edges = _wrist_shaft_edges(
                gray, stats[tube_label], float(tube[0]), diagnostics
            )
        if diagnostics is not None:
            diagnostics["shaft_edges_px"] = list(shaft_edges)
            diagnostics["target_reference_y_px"] = reference_y
    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (5, 5), 1.0),
        int(config.get("placement_grid_canny_low", 30)),
        int(config.get("placement_grid_canny_high", 100)),
    )
    occlusion = cv2.dilate(
        occlusion_mask,
        np.ones((21, 21), np.uint8),
    )
    edges[occlusion > 0] = 0
    if diagnostics is not None:
        diagnostics["canny_edges"] = edges
    if "_placement_grid_segments" in config:
        segments = visible_segments(config["_placement_grid_segments"], occlusion)
        if not len(segments):
            raise RuntimeError("D435 DeepLSD has no visible grid segments")
        # Use network corridors to select current image edges. The original
        # local line fitter and duplicate-wall merger supply pixel geometry.
        corridor = segment_evidence(segments, image.shape, thickness=9)
        edges[corridor == 0] = 0
        if diagnostics is not None:
            diagnostics["grid_line_source"] = "deeplsd_guided_image_edges"
        tracked_boundaries = None
    lines = cv2.HoughLinesP(
        edges,
        1.0,
        np.pi / 360.0,
        threshold=max(
            20,
            int(float(config.get("placement_grid_hough_threshold", 0.04)) * scale),
        ),
        minLineLength=max(
            24,
            int(float(config.get("placement_grid_min_line_fraction", 0.055)) * scale),
        ),
        maxLineGap=max(
            10,
            int(float(config.get("placement_grid_max_gap_fraction", 0.025)) * scale),
        ),
    )
    if lines is None and tracked_boundaries is None:
        raise RuntimeError("D435 column alignment found no grid line segments")
    vertical = []
    slope_ratio = float(config.get("placement_grid_axis_slope_ratio", 2.2))
    for x1, y1, x2, y2 in (
        [] if lines is None else lines[:, 0]
    ):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        if abs(dy) < slope_ratio * max(abs(dx), 1.0):
            continue
        samples = np.linspace(0.1, 0.9, 20)
        sample_x = np.clip(np.rint(x1 + samples * dx).astype(int), 0, width - 1)
        sample_y = np.clip(np.rint(y1 + samples * dy).astype(int), 0, height - 1)
        if float(np.median(gray[sample_y, sample_x])) < float(
            config.get("placement_grid_line_minimum_value", 82)
        ):
            continue
        if float(np.median(hsv[sample_y, sample_x, 1])) > float(
            config.get("placement_grid_line_maximum_saturation", 100)
        ):
            continue
        if target_column is not None and (
            max(y1, y2) < 0.27 * height
            or min(y1, y2) > 0.56 * height
        ):
            continue
        projected_x = float(x1 + (reference_y - y1) * dx / dy)
        distance = (
            0.0
            if min(y1, y2) <= reference_y <= max(y1, y2)
            else min(abs(reference_y - y1), abs(reference_y - y2))
        )
        if distance <= 0.45 * height:
            length = float(np.hypot(dx, dy))
            vertical.append((projected_x, length / (1.0 + 0.01 * distance)))
    clusters = _cluster_weighted_axis_positions(
        vertical,
        max(
            4.0,
            float(config.get("placement_grid_cluster_fraction", 0.018)) * scale,
        ),
    )
    if diagnostics is not None:
        diagnostics["vertical_clusters"] = [
            [float(part) for part in cluster] for cluster in clusters
        ]
    if target_column is not None:
        expected_pitch = float(
            config["placement_grid_expected_horizontal_pitch_px"]
        )
        independent = None
        try:
            independent = _select_wrist_slot_boundaries(
                hsv, clusters, tube[0], target_column, config, diagnostics,
                gray, expected_boundaries,
            )
        except RuntimeError as error:
            if (tracked_boundaries is None
                    or "identity changed" in str(error)
                    or "anchors disagree" in str(error)):
                raise
            if diagnostics is not None:
                diagnostics["independent_detection_error"] = str(error)
        if diagnostics is not None:
            diagnostics["independent_boundaries_px"] = independent
        if tracked_boundaries is None:
            selected = independent
            source = "slot_index_from_yellow_frame"
        else:
            selected = tracked_boundaries
            source = "local_template_tracking"
            if independent is not None:
                _verify_wrist_slot_tracking(
                    selected, independent, expected_pitch
                )
                source = "tracked_and_slot_verified"
        if not 0.65 * expected_pitch <= selected[1] - selected[0] <= (
            1.45 * expected_pitch
        ):
            raise RuntimeError("D435 target slot divider pitch is invalid")
        target_x = 0.5 * (selected[0] + selected[1])
        shaft_x = 0.5 * (shaft_edges[0] + shaft_edges[1])
        error = target_x - shaft_x
        pitch = selected[1] - selected[0]
        maximum_fraction = float(
            config.get("hybrid_column_start_error_max_pitch_fraction", 0.65)
        )
        if abs(error) > maximum_fraction * pitch:
            raise RuntimeError(
                "D435 shaft axis is outside the requested slot gate: "
                f"error={error:.2f}px pitch={pitch:.2f}px"
            )
        if diagnostics is not None:
            diagnostics["selected_boundaries_px"] = list(selected)
            diagnostics["boundary_source"] = source
            diagnostics["shaft_center_x_px"] = shaft_x
            diagnostics["target_center_x_px"] = target_x
            diagnostics["column_error_px"] = error
        return WristColumnObservation(
            target_x=target_x,
            tube_center=(shaft_x, float(tube[1])),
            left_boundary_x=selected[0],
            right_boundary_x=selected[1],
            column_error_px=error,
            horizontal_pitch_px=pitch,
            confidence=float(np.clip(
                1.0 - abs(error) / (maximum_fraction * pitch), 0.0, 1.0
            )),
            line_count=int(0 if lines is None else len(lines)),
            shaft_left_x=shaft_edges[0],
            shaft_right_x=shaft_edges[1],
            target_reference_y=reference_y,
            shaft_sample_y_range=shaft_sample_y_range,
            shaft_side_lines=shaft_side_lines,
            tube_detection_method=tube_detection_method,
            shaft_observed_edges=(tuple(tip_diagnostics["gray_tip_observed_edges_px"])
                                  if tube_detection_method == "gray-tube-bottom-contour" else None),
            shaft_observed_y=(tip_diagnostics["gray_tip_observed_y_px"]
                              if tube_detection_method == "gray-tube-bottom-contour" else None),
        )
    minimum_distance = float(
        config.get("placement_grid_boundary_min_distance_fraction", 0.01)
    ) * width
    maximum_distance = float(
        config.get("placement_grid_boundary_max_distance_fraction", 0.35)
    ) * width
    left = [
        value
        for value in clusters
        if minimum_distance < tube[0] - value[0] < maximum_distance
    ]
    right = [
        value
        for value in clusters
        if minimum_distance < value[0] - tube[0] < maximum_distance
    ]
    minimum_pitch = float(
        config.get("placement_grid_cell_pitch_min_width_fraction", 0.04)
    ) * width
    maximum_pitch = float(
        config.get("placement_grid_cell_pitch_max_width_fraction", 0.42)
    ) * width
    pairs = []
    candidate_pairs = []
    for left_value in left:
        for right_value in right:
            pitch = float(right_value[0] - left_value[0])
            if not minimum_pitch < pitch < maximum_pitch:
                continue
            midpoint = 0.5 * (left_value[0] + right_value[0])
            rejection = None
            if expected_boundaries is None:
                score = pitch + 0.20 * abs(midpoint - tube[0])
            else:
                expected_left, expected_right = expected_boundaries
                expected_pitch = expected_right - expected_left
                boundary_gate = max(5.0, 0.22 * expected_pitch)
                if expected_pitch <= 0.0:
                    rejection = "invalid_expected_pitch"
                elif abs(left_value[0] - expected_left) > boundary_gate:
                    rejection = "left_boundary_jump"
                elif abs(right_value[0] - expected_right) > boundary_gate:
                    rejection = "right_boundary_jump"
                elif abs(pitch - expected_pitch) > 0.12 * expected_pitch:
                    rejection = "pitch_change"
                elif abs(
                    midpoint - 0.5 * (expected_left + expected_right)
                ) > max(3.0, 0.08 * expected_pitch):
                    rejection = "rack_motion_inconsistent"
                score = (
                    abs(left_value[0] - expected_left)
                    + abs(right_value[0] - expected_right)
                )
            candidate_pairs.append(
                {
                    "left_px": float(left_value[0]),
                    "right_px": float(right_value[0]),
                    "pitch_px": pitch,
                    "score": float(score),
                    "rejection": rejection,
                }
            )
            if rejection is not None:
                continue
            pairs.append((score, left_value, right_value))
    if diagnostics is not None:
        diagnostics["candidate_pairs"] = candidate_pairs
    if not pairs and tracked_boundaries is None:
        if expected_boundaries is not None:
            raise RuntimeError(
                "D435 column alignment lost the tracked vertical dividers"
            )
        raise RuntimeError(
            "D435 column alignment did not retain two adjacent vertical "
            "boundaries around the held tube"
        )
    if tracked_boundaries is None:
        _, left_boundary, right_boundary = min(
            pairs, key=lambda value: value[0]
        )
        if diagnostics is not None:
            diagnostics["boundary_source"] = "hough_initial"
    else:
        tracked_left, tracked_right = tracked_boundaries
        tracked_pitch = tracked_right - tracked_left
        if not minimum_pitch < tracked_pitch < maximum_pitch:
            raise RuntimeError("D435 tracked divider pitch is invalid")
        left_boundary = (tracked_left, 0.0, 2.0)
        right_boundary = (tracked_right, 0.0, 2.0)
        if diagnostics is not None and diagnostics.get("boundary_source") is None:
            diagnostics["boundary_source"] = "local_template_tracking"
    if diagnostics is not None:
        diagnostics["selected_boundaries_px"] = [
            float(left_boundary[0]), float(right_boundary[0])
        ]
    pitch = float(right_boundary[0] - left_boundary[0])
    target_x = 0.5 * (left_boundary[0] + right_boundary[0])
    shaft_x = 0.5 * (shaft_edges[0] + shaft_edges[1]) if shaft_edges else float(tube[0])
    error = float(target_x - shaft_x)
    error_fraction = abs(error) / max(pitch, 1.0)
    maximum_fraction = float(
        config.get("hybrid_column_start_error_max_pitch_fraction", 0.65)
    )
    if error_fraction > maximum_fraction:
        raise RuntimeError(
            "D435 column coarse position is outside the adjacent-divider gate: "
            f"error_fraction={error_fraction:.3f} > {maximum_fraction:.3f}"
        )
    support = min((left_boundary[2] + right_boundary[2]) / 4.0, 1.0)
    geometry = max(0.0, 1.0 - error_fraction / maximum_fraction)
    confidence = float(np.clip(0.6 * support + 0.4 * geometry, 0.0, 1.0))
    return WristColumnObservation(
        target_x=target_x,
        tube_center=(shaft_x, float(tube[1])),
        left_boundary_x=float(left_boundary[0]),
        right_boundary_x=float(right_boundary[0]),
        column_error_px=error,
        horizontal_pitch_px=pitch,
        confidence=confidence,
        line_count=int(0 if lines is None else len(lines)),
        shaft_left_x=None if shaft_edges is None else shaft_edges[0],
        shaft_right_x=None if shaft_edges is None else shaft_edges[1],
        target_reference_y=reference_y,
    )


def draw_side_overlay(
    image: np.ndarray,
    observation: SidePlaceObservation,
    box_id: int,
    slot: str,
    state: str,
) -> np.ndarray:
    """Show the measured slot dividers and the two A-K centers."""
    canvas = image.copy()
    tube = tuple(np.rint(observation.tube_center).astype(int))
    target = tuple(np.rint(observation.target_center).astype(int))
    if observation.entry_projection is not None:
        source = tuple(np.rint(observation.axis_source_center).astype(int))
        cv2.circle(canvas, source, 3, (255, 255, 0), -1, cv2.LINE_AA)
        cv2.line(canvas, source, tube, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "ENTRY projected  clearance %.2fpx"
            % observation.entry_projection["clearance_px"],
            (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 1,
            cv2.LINE_AA,
        )
    if observation.slot_divider_lines is not None:
        y0 = tube[1]
        y1 = min(image.shape[0] - 12, y0 + 165)
        for slope, intercept in observation.slot_divider_lines:
            start = (int(round(slope * y0 + intercept)), y0)
            end = (int(round(slope * y1 + intercept)), y1)
            cv2.line(canvas, start, end, (255, 0, 255), 2, cv2.LINE_AA)
    if abs(observation.row_error_px) > 4.0:
        cv2.line(canvas, tube, target, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.circle(canvas, target, 2, (255, 0, 255), -1, cv2.LINE_8)
    cv2.circle(canvas, tube, 2, (0, 255, 0), -1, cv2.LINE_8)
    cv2.putText(
        canvas,
        f"D415 {box_id}:{slot}  A-K {observation.row_error_px:+.1f}px",
        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (255, 255, 255), 2, cv2.LINE_AA,
    )
    return canvas


def draw_wrist_column_overlay(
    image: np.ndarray,
    observation: WristColumnObservation,
    box_id: int,
    slot: str,
    state: str,
) -> np.ndarray:
    """Draw the two D435 column dividers and held-tube horizontal error."""
    canvas = image.copy()
    height = canvas.shape[0]
    width = canvas.shape[1]
    left = int(round(observation.left_boundary_x))
    right = int(round(observation.right_boundary_x))
    target_x = int(round(observation.target_x))
    tube = tuple(np.rint(observation.tube_center).astype(int))
    target_layer = canvas.copy()
    cv2.rectangle(
        target_layer,
        (max(0, left), 0),
        (min(width - 1, right), height - 1),
        (255, 255, 0),
        -1,
    )
    cv2.addWeighted(target_layer, 0.12, canvas, 0.88, 0.0, canvas)
    cv2.line(canvas, (left, 0), (left, height - 1), (255, 255, 0), 3)
    cv2.line(canvas, (right, 0), (right, height - 1), (255, 255, 0), 3)
    cv2.line(canvas, (target_x, 0), (target_x, height - 1), (255, 0, 255), 3)
    cv2.putText(
        canvas, f"COLUMN {slot[1:]}",
        (max(4, target_x - 55), max(105, int(0.25 * height))),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 2, cv2.LINE_AA,
    )
    cv2.drawMarker(
        canvas,
        (target_x, tube[1]),
        (255, 0, 255),
        cv2.MARKER_CROSS,
        28,
        3,
    )
    center_range = observation.shaft_sample_y_range
    cv2.line(
        canvas,
        (tube[0], max(0, tube[1] - 70) if center_range is None else int(center_range[0])),
        (tube[0], min(height - 1, tube[1] + 70) if center_range is None else int(center_range[1]) - 1),
        (0, 255, 0),
        3,
    )
    cv2.circle(canvas, tube, 10, (0, 255, 0), 3)
    cv2.line(canvas, tube, (target_x, tube[1]), (0, 0, 255), 3)
    if observation.shaft_left_x is not None:
        shaft_y = max(0, tube[1] - 95)
        sample_range = observation.shaft_sample_y_range
        sample_top, sample_bottom = (
            (shaft_y - 20, shaft_y + 20) if sample_range is None else
            (int(round(sample_range[0])), int(round(sample_range[1])) - 1)
        )
        for index, side_x in enumerate((observation.shaft_left_x, observation.shaft_right_x)):
            top_x = bottom_x = int(round(side_x))
            if observation.shaft_side_lines is not None:
                slope, intercept = observation.shaft_side_lines[index]
                top_x = int(round(slope * sample_top + intercept))
                bottom_x = int(round(slope * sample_bottom + intercept))
            cv2.line(
                canvas, (top_x, sample_top),
                (bottom_x, sample_bottom), (0, 165, 255), 2,
            )
        mouth_y = int(round(observation.target_reference_y))
        cv2.line(canvas, (left, mouth_y), (right, mouth_y),
                 (255, 0, 255), 2)
    cv2.putText(
        canvas,
        "D435 TARGET SLOT %d:%s | 1-10 CENTER | %s"
        % (box_id, slot, state),
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "tube_x=%.1f target_x=%.1f error=%.2fpx"
        % (
            observation.tube_center[0],
            observation.target_x,
            observation.column_error_px,
        ),
        (12, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if observation.shaft_left_x is not None:
        cv2.putText(
            canvas,
            "dividers=%.1f/%.1f shaft=%.1f/%.1f"
            % (
                observation.left_boundary_x,
                observation.right_boundary_x,
                observation.shaft_left_x,
                observation.shaft_right_x,
            ),
            (12, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (0, 255, 255), 2, cv2.LINE_AA,
        )
    return canvas


def _show_wrist_column(
    image: np.ndarray,
    observation: WristColumnObservation,
    box_id: int,
    slot: str,
    state: str,
    show_preview: bool,
) -> None:
    overlay = draw_wrist_column_overlay(
        image, observation, box_id, slot, state
    )
    emit_preview(overlay)
    if show_preview:
        cv2.imshow("D435 Wrist Camera", overlay)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            raise ExecutionCancelled("operator stopped from the D435 preview window")


def _show(
    image: np.ndarray,
    observation: SidePlaceObservation,
    box_id: int,
    slot: str,
    state: str,
    show_preview: bool,
) -> None:
    overlay = draw_side_overlay(image, observation, box_id, slot, state)
    emit_global_preview(overlay)
    if show_preview:
        cv2.imshow(SIDE_PREVIEW_WINDOW, overlay)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            raise ExecutionCancelled("operator stopped from the D415 preview window")


def _side_stationary_summary(observations, maximum_spread):
    """Compare measured geometry; detector names are diagnostic labels."""
    errors = np.asarray([o.row_error_px for o in observations], dtype=float)
    tubes = np.asarray([
        getattr(o, "tube_center", (0.0, 0.0))[0] for o in observations
    ], dtype=float)
    targets = np.asarray([
        getattr(o, "target_center", (0.0, 0.0))[0] for o in observations
    ], dtype=float)
    models = [getattr(o, "boundary_model", "legacy") for o in observations]
    median = float(np.median(errors))

    def spread(values):
        return float(np.max(np.abs(values - np.median(values))))

    error_spread = spread(errors)
    tube_spread = spread(tubes)
    target_spread = spread(targets)
    finite = bool(np.isfinite(np.concatenate((errors, tubes, targets))).all())
    lines = [getattr(o, "slot_divider_lines", None) for o in observations]
    boundary_spread = 0.0
    if any(line is not None for line in lines):
        try:
            coefficients = np.asarray(lines, dtype=float)
            if coefficients.shape != (len(observations), 2, 2):
                raise ValueError("missing slot walls")
            y = float(np.median([o.target_center[1] for o in observations]))
            values = coefficients[:, :, 0, None] * np.array([y-20, y, y+20])
            values += coefficients[:, :, 1, None]
            boundary_spread = float(np.max(np.abs(
                values - np.median(values, axis=0)
            )))
            finite = finite and bool(np.isfinite(values).all())
        except (TypeError, ValueError):
            finite = False
            boundary_spread = float("inf")
    return {
        "stable": finite and max(
            error_spread, tube_spread, target_spread, boundary_spread
        ) <= maximum_spread,
        "errors_px": errors.tolist(),
        "tube_x_px": tubes.tolist(),
        "target_x_px": targets.tolist(),
        "boundary_models": models,
        "median_error_px": median,
        "error_spread_px": error_spread,
        "tube_spread_px": tube_spread,
        "target_spread_px": target_spread,
        "boundary_spread_px": boundary_spread,
        "maximum_spread_px": maximum_spread,
        "representative": int(np.argmin(np.abs(errors - median))),
    }


def _side_deadband_consensus(
    observations,
    acceptance_tolerance: float,
    maximum_spread: float,
) -> tuple[bool, dict[str, Any]]:
    """Use the requested row tolerance for every stationary alignment check."""
    gate = float(acceptance_tolerance)
    spread = float(maximum_spread)
    if not np.isfinite(gate) or gate <= 0.0:
        raise ValueError("D415 deadband consensus tolerance must be positive")
    if not np.isfinite(spread) or spread <= 0.0:
        raise ValueError("D415 deadband consensus spread must be positive")
    summary = _side_stationary_summary(observations, spread)
    accepted = bool(
        summary["stable"]
        and np.isfinite(summary["median_error_px"])
        and abs(summary["median_error_px"]) <= gate
    )
    summary["acceptance_tolerance_px"] = gate
    summary["accepted"] = accepted
    return accepted, summary


def _side_raw_frame_consensus(
    observations: list[SidePlaceObservation],
    required: int,
    maximum_spread_px: float,
) -> tuple[SidePlaceObservation, dict[str, Any]]:
    """Fuse a bounded set of same-pose D415 frame observations.

    The normal path detects the median image because it is cheap and stable
    when the carried tube is unobstructed.  A median can erase the narrow
    lower tube strip when a rack wall touches the shaft in only one exposure.
    This helper accepts the tightest ``required`` raw-frame subset instead of
    trusting one frame.  It never estimates a position from a lone frame.
    """
    required = int(required)
    limit = float(maximum_spread_px)
    if not 2 <= required <= len(observations):
        raise ValueError("D415 raw-frame consensus count is invalid")
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("D415 raw-frame consensus spread must be positive")

    def spread(items: tuple[SidePlaceObservation, ...]) -> float:
        tube = np.asarray([item.tube_center for item in items], dtype=float)
        target = np.asarray([item.target_center for item in items], dtype=float)
        errors = np.asarray([item.row_error_px for item in items], dtype=float)
        if not np.isfinite(
            np.concatenate((tube.ravel(), target.ravel(), errors))
        ).all():
            return float("inf")
        return float(max(
            np.ptp(tube, axis=0).max(),
            np.ptp(target, axis=0).max(),
            np.ptp(errors),
        ))

    candidates = [
        (spread(tuple(observations[index] for index in indexes)), indexes)
        for indexes in combinations(range(len(observations)), required)
    ]
    best_spread, best_indexes = min(
        candidates, key=lambda item: (item[0], item[1])
    )
    if not np.isfinite(best_spread) or best_spread > limit:
        raise RuntimeError(
            "D415 raw-frame observations disagree: "
            f"spread={best_spread:.2f}px limit={limit:.2f}px"
        )
    selected = tuple(observations[index] for index in best_indexes)
    tube = np.asarray([item.tube_center for item in selected], dtype=float)
    target = np.asarray([item.target_center for item in selected], dtype=float)
    errors = np.asarray([item.row_error_px for item in selected], dtype=float)
    tip_edges = None
    if all(item.tip_edges_x is not None for item in selected):
        tip_edges_array = np.asarray(
            [item.tip_edges_x for item in selected], dtype=float
        )
        tip_edges = tuple(
            float(value) for value in np.median(tip_edges_array, axis=0)
        )
    chosen = selected[len(selected) // 2]
    fused = replace(
        chosen,
        target_center=tuple(
            float(value) for value in np.median(target, axis=0)
        ),
        tube_center=tuple(
            float(value) for value in np.median(tube, axis=0)
        ),
        row_error_px=float(np.median(errors)),
        tube_area_px=int(round(float(np.median([
            item.tube_area_px for item in selected
        ])))),
        tip_edges_x=tip_edges,
        detection_method="raw-frame-consensus",
    )
    return fused, {
        "accepted": True,
        "required_frames": required,
        "available_observations": len(observations),
        "selected_frame_indices": [int(index) for index in best_indexes],
        "spread_px": best_spread,
        "maximum_spread_px": limit,
    }


@guard_placement_feedback
def align_side_row(
    hardware,
    camera,
    config: Mapping[str, Any],
    box_id: int,
    slot: str,
    locked_tcp: np.ndarray,
    base_row_axis: np.ndarray,
    arm_config: Mapping[str, Any],
    show_preview: bool,
    trace_directory: Path,
    tolerance_px: float | None = None,
    session: AxisSession | None = None,
    initial_observation: SidePlaceObservation | None = None,
) -> tuple[np.ndarray, SidePlaceObservation]:
    """Align D415 using base X; a tube left of its slot moves +X."""
    side = config["side_camera"]
    prepare_fixed_grid(config, box_id)
    prepare_entry_reference(config, box_id, slot)
    servo = side.get("servo") or {}
    clearance_policy = clearance_settings(servo)
    if clearance_policy["enabled"] and int(
        (servo.get("small_step_policy") or {}).get("maximum_stationary_rechecks", 3)
    ) < int(clearance_policy["stable_samples"]) - 1:
        raise ValueError("D415 stationary rechecks cannot supply stable clearance samples")
    settle_settings = dict(
        stable_duration_s=float(servo.get("step_stable_duration_s", .6)),
        translation_span_m=float(servo.get("step_translation_span_m", .00015)),
        orientation_span_rad=float(servo.get("step_orientation_span_rad", .002)),
        timeout_s=float(servo.get("step_settle_timeout_s", 5.0)),
        minimum_wait_s=float(servo.get("step_start_delay_s", .3)),
    )
    limits = np.asarray(list(settle_settings.values()))
    if (not np.isfinite(limits).all() or np.any(limits[:4] <= 0)
            or limits[4] < 0 or limits[3] <= limits[0] + limits[4]):
        raise ValueError("D415 per-step stationary wait limits are invalid")
    target, image_row_axis = project_side_slot(config, box_id, slot)
    row_band = project_side_row_band(config, box_id, slot[0])
    rack_bands = (
        project_side_row_band(config, box_id, "K"),
        project_side_row_band(config, box_id, "A"),
    )
    row_index = ROW_LABELS.index(slot[0])
    # A -> K decreases base X. Taught rack skew must not add a Y command.
    # Keep base_row_axis in the API for existing callers and replay adapters.
    base_axis = np.asarray([1., 0.], dtype=np.float64)
    # Keep the carried tube's image identity across fresh frames and
    # small XY moves. The rack can expose a dark seated tube or divider after
    # a small command; without this temporal gate that component may win
    # the geometric candidate score and create a large image jump.
    temporal_tube_center_x: float | None = None
    held_identity = _held_tip_identity(initial_observation)
    if held_identity is not None:
        temporal_tube_center_x = float(held_identity["center_px"][0])
    # V2 can keep the control loop free of synchronous PNG encoding.  V1's
    # direct entry point leaves this enabled so its historical replay traces
    # remain unchanged; V2 still writes failure and final accepted images.
    save_intermediate_images = bool(
        servo.get("_v2_save_intermediate_images", True)
    )
    # The first accepted divider pair establishes the semantic identity of
    # the selected slot.  Later frames refine/translate this pair through the
    # locked multi-model fusion path; they never select a neighbouring pair
    # solely because its edge response is stronger.
    locked_slot_lines: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = getattr(initial_observation, "slot_divider_lines", None)
    frame_not_before: float | None = None

    def wait_after_command(remaining_s: float, before=None, target=None) -> float:
        nonlocal frame_not_before
        print(
            "D415 waiting for this command to settle before recapturing",
            flush=True,
        )
        rejection_settings = ({} if before is None else dict(
            rejection_before_tcp=before, rejection_target_tcp=target))
        try:
            hardware.wait_for_tcp_still(
                **{**settle_settings, **rejection_settings,
                   "timeout_s": min(settle_settings["timeout_s"], remaining_s)},
            )
        finally:
            frame_not_before = time.monotonic()
        return frame_not_before

    def _capture_once(state: str):
        nonlocal temporal_tube_center_x, locked_slot_lines, held_identity
        if frame_not_before is None:
            sequence = camera.capture_sequence(1)
        else:
            capture_after = getattr(camera, "capture_after", None)
            if not callable(capture_after):
                raise RuntimeError("D415 camera cannot capture after the stationary boundary")
            sequence = [capture_after(frame_not_before)]
            stamp = float(sequence[0].timestamp)
            if not np.isfinite(stamp) or stamp <= frame_not_before:
                raise RuntimeError("D415 frame predates the completed stationary wait")
        image = _median_capture_color(camera, sequence)
        expected_size = (
            int(side.get("height", 480)), int(side.get("width", 640))
        )
        if image.shape[:2] != expected_size:
            raise RuntimeError(
                "D415 image size %s does not match configured %s"
                % (image.shape[:2], expected_size)
            )
        safe_state = state.lower().replace(" ", "_")
        raw_path = trace_directory / f"side_servo_{safe_state}_raw.png"
        if save_intermediate_images:
            cv2.imwrite(str(raw_path), image)
        geometry = {}
        precomputed_slot_lines = getattr(camera, "last_row_lines", None)

        def observe_frame(
            frame_image: np.ndarray,
            frame_geometry: dict[str, Any],
        ) -> SidePlaceObservation:
            runtime_servo = dict(
                servo, _placement_diagnostics=frame_geometry,
                _placement_servo_z_m=float(locked_tcp[2]),
            )
            if held_identity is not None:
                runtime_servo["_held_tip_identity"] = held_identity
            if temporal_tube_center_x is not None:
                runtime_servo["_temporal_tube_center_x"] = (
                    temporal_tube_center_x
                )
            if precomputed_slot_lines is not None:
                return _observe_side_tip_box(
                    frame_image,
                    target,
                    image_row_axis,
                    row_band,
                    rack_bands,
                    row_index,
                    runtime_servo,
                    expected_slot_lines=locked_slot_lines,
                    precomputed_slot_lines=precomputed_slot_lines,
                )
            if locked_slot_lines is None:
                # Keep the initial detector call compatible with offline
                # replay/mocked detectors that implement the historical
                # positional signature.
                return _observe_side_tip_box(
                    frame_image,
                    target,
                    image_row_axis,
                    row_band,
                    rack_bands,
                    row_index,
                    runtime_servo,
                )
            return _observe_side_tip_box(
                frame_image,
                target,
                image_row_axis,
                row_band,
                rack_bands,
                row_index,
                runtime_servo,
                expected_slot_lines=locked_slot_lines,
            )

        try:
            observation = observe_frame(image, geometry)
        except RuntimeError as error:
            # Failure images remain available even when V2 suppresses the
            # normal per-capture PNG stream for latency.
            if not save_intermediate_images:
                cv2.imwrite(str(raw_path), image)
            (
                trace_directory / f"side_servo_{safe_state}_diagnostics.json"
            ).write_text(
                json.dumps(
                    {"geometry": geometry, "error": str(error)}, indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            failure = image.copy()
            cv2.drawMarker(
                failure,
                tuple(np.rint(target).astype(int)),
                (255, 0, 255),
                cv2.MARKER_CROSS,
                24,
                2,
            )
            cv2.putText(
                failure,
                f"D415 DETECTION FAILED {box_id}:{slot}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            failure_path = (
                trace_directory / f"side_servo_{safe_state}_failed.png"
            )
            cv2.imwrite(str(failure_path), failure)
            emit_global_preview(failure)
            raise RuntimeError(
                f"{error}; D415 frame saved to {raw_path}"
            ) from error
        detected_lines = observation.slot_divider_lines
        if detected_lines is not None:
            # The reference follows the rack's real image translation after
            # an XY move.  The geometry module has already rejected any
            # update that leaves the previous slot identity or disagrees too
            # much with the other candidate models.
            locked_slot_lines = tuple(
                (float(line[0]), float(line[1]))
                for line in detected_lines
            )
        # Once the first pair is accepted, all subsequent observations carry
        # one stable tracking identity even if the underlying candidates came
        # from different detectors.  The candidate provenance remains in the
        # per-frame diagnostics JSON.
        if locked_slot_lines is not None:
            observation = replace(
                observation, boundary_model="locked_reference_fused"
            )
        (trace_directory / f"side_servo_{safe_state}_diagnostics.json").write_text(
            json.dumps({"geometry": geometry, "observation": asdict(observation)},
                       indent=2) + "\n", encoding="utf-8",
        )
        if save_intermediate_images:
            cv2.imwrite(
                str(trace_directory / f"side_servo_{safe_state}_overlay.png"),
                draw_side_overlay(image, observation, box_id, slot, state),
            )
        if observation.tip_edges_x is not None:
            print(
                "D415 %s: tube bottom x=%.1f target x=%.1f "
                "row error=%.2fpx"
                % (
                    state,
                    observation.tube_center[0],
                    observation.target_center[0],
                    observation.row_error_px,
                ),
                flush=True,
            )
        _show(image, observation, box_id, slot, state, show_preview)
        temporal_tube_center_x = float(
            observation.axis_source_center[0]
            if observation.entry_projection is not None
            else observation.tube_center[0]
        )
        held_identity = _held_tip_identity(observation)
        return image, observation

    capture_attempts = int(servo.get("capture_attempts", 3))
    if not 1 <= capture_attempts <= 5:
        raise RuntimeError("D415 capture attempts must be 1..5")

    def capture(state: str):
        """Retry a visual read at the same TCP pose before failing.

        A transient exposure change or a merged dark component should cause a
        fresh single-image capture, never a motion command.  The final exception is
        still propagated with the last frame and diagnostics intact.
        """
        last_error = None
        for attempt in range(capture_attempts):
            attempt_state = (
                state if attempt == 0
                else f"{state} RETRY {attempt + 1}"
            )
            try:
                return _capture_once(attempt_state)
            except RuntimeError as error:
                last_error = error
                if "operator stopped" in str(error).lower():
                    raise
                if attempt + 1 >= capture_attempts:
                    raise
                print(
                    "D415 %s read %d/%d failed without motion: %s; "
                    "recapturing"
                    % (state, attempt + 1, capture_attempts, error),
                    flush=True,
                )
        raise RuntimeError(str(last_error))

    session = AxisSession() if session is None else session
    try:
        current, image, observation, session = align_pixel_axis(
            hardware, capture, lambda value: value.row_error_px,
            locked_tcp, base_axis, dict(
                servo, probe_m=servo.get("probe_m", .002),
                maximum_step_m=servo.get("maximum_step_m", .002),
                maximum_total_correction_m=servo.get("maximum_total_correction_m", .025),
                maximum_steps=servo.get("maximum_steps", 15),
                small_step_policy={
                    "enabled": True, "minimum_step_m": .0008,
                    "retry_step_m": .0015, "near_tolerance_px": 2.,
                    **(servo.get("small_step_policy") or {}),
                },
            ), tolerance_px=ROW_TOLERANCE_PX,
            name="D415 A-K", session=session, after_command=wait_after_command,
            direction_of=lambda value: np.sign(
                value.target_center[0] - value.tube_center[0]),
            stationary_acceptance=(
                lambda observations: evaluate_clearance(observations, clearance_policy)
            ) if clearance_policy["enabled"] else None,
        )
    finally:
        # Keep the consumed commands and compensation evidence even when
        # alignment fails before the outer placement payload is returned.
        (trace_directory / "side_pixel_servo_history.json").write_text(
            json.dumps(session.history, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if session.response is not None:
        config["side_camera"]["servo"]["_measured_row_response"] = session.response
    cv2.imwrite(
        str(trace_directory / "side_servo_aligned.png"),
        draw_side_overlay(image, observation, box_id, slot, "ALIGNED"),
    )
    return current, observation


def _wrist_rack_translation(
    previous: np.ndarray,
    current: np.ndarray,
    pitch_px: float,
    diagnostics: dict[str, Any] | None = None,
    boundaries: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Measure camera-relative rack motion outside the held tube region."""
    if previous.shape != current.shape or previous.ndim != 3:
        raise RuntimeError("D435 rack registration requires matching color frames")
    height, width = previous.shape[:2]
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    estimates = []
    regions = []
    # The right side contains the rack itself. The left side is a support at
    # another depth and has a different apparent shift under camera motion.
    if boundaries is None:
        boxes = [
            (int(a * width), int(b * width), int(.10 * height), int(.72 * height))
            for a, b in ((.58, .95), (.68, .95), (.75, .95))
        ]
    else:
        left, right = boundaries
        boxes = [
            (max(0, int(left - margin)), min(width, int(right + margin + 45)),
             int(y0 * height), int(.44 * height))
            for margin, y0 in ((35, .08), (40, .10), (45, .12))
        ]
    for x0, x1, y0, y1 in boxes:
        if x1 - x0 < 64 or y1 - y0 < 64:
            continue
        before = np.float32(previous_gray[y0:y1, x0:x1])
        after = np.float32(current_gray[y0:y1, x0:x1])
        if min(float(before.std()), float(after.std())) < 8.0:
            continue
        window = cv2.createHanningWindow(
            (x1 - x0, y1 - y0), cv2.CV_32F
        )
        shift, response = cv2.phaseCorrelate(before, after, window)
        valid = bool(
            np.isfinite(shift).all()
            and response >= 0.50
            and abs(shift[0]) <= max(12.0, 0.50 * pitch_px)
            and abs(shift[1]) <= max(6.0, 0.20 * pitch_px)
        )
        region = {
            "box_xyxy": [x0, y0, x1, y1],
            "shift_px": [float(shift[0]), float(shift[1])],
            "response": float(response),
            "valid": valid,
            "agreeing": False,
        }
        regions.append(region)
        if valid:
            estimates.append((float(response), float(shift[0]), float(shift[1])))
    if diagnostics is not None:
        diagnostics["registration_regions"] = regions
    if len(estimates) < 2:
        raise RuntimeError("D435 rack image registration has too few reliable regions")
    agreement_limit = max(1.5, 0.04 * pitch_px)
    closest_pair = min(
        (
            (first, second)
            for index, first in enumerate(estimates)
            for second in estimates[index + 1:]
        ),
        key=lambda pair: np.linalg.norm(
            np.asarray(pair[0][1:]) - np.asarray(pair[1][1:])
        ),
    )
    if np.linalg.norm(
        np.asarray(closest_pair[0][1:])
        - np.asarray(closest_pair[1][1:])
    ) > agreement_limit:
        raise RuntimeError("D435 rack image registration is inconsistent")
    reference = np.mean(
        np.asarray([estimate[1:] for estimate in closest_pair]), axis=0
    )
    agreeing = [
        estimate
        for estimate in estimates
        if np.linalg.norm(np.asarray(estimate[1:]) - reference)
        <= agreement_limit
    ]
    for region in regions:
        region["agreeing"] = bool(
            region["valid"]
            and np.linalg.norm(
                np.asarray(region["shift_px"]) - reference
            ) <= agreement_limit
        )
    if len(agreeing) < 2:
        raise RuntimeError("D435 rack image registration is inconsistent")
    shifts = np.asarray([estimate[1:] for estimate in agreeing])
    measured = tuple(float(value) for value in np.median(shifts, axis=0))
    if diagnostics is not None:
        diagnostics["rack_shift_px"] = measured
    return measured


def _track_wrist_dividers(
    previous: np.ndarray,
    current: np.ndarray,
    previous_observation: WristColumnObservation,
    rack_shift: tuple[float, float],
    diagnostics: dict[str, Any] | None = None,
) -> tuple[float, float]:
    """Match image patches on both previously selected physical dividers."""
    height, width = previous.shape[:2]
    if current.shape != previous.shape:
        raise RuntimeError("D435 divider tracking requires matching frames")
    before = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    pitch = previous_observation.horizontal_pitch_px
    half_width = max(6, min(10, int(round(0.18 * pitch))))
    search = max(5, min(9, int(round(0.15 * pitch))))
    predicted_y = int(round(rack_shift[1]))
    vertical_search = 4
    matches = []
    for side, boundary in (
        ("left", previous_observation.left_boundary_x),
        ("right", previous_observation.right_boundary_x),
    ):
        old_x = int(round(boundary))
        predicted_x = int(round(boundary + rack_shift[0]))
        side_matches = []
        # The bottom of the old patch included the camera-fixed gripper on
        # the left. Use several upper rack bands and require their agreement.
        for band_index, (start, end) in enumerate(
            ((0.07, 0.32), (0.10, 0.42), (0.22, 0.46))
        ):
            y0 = int(round(start * height))
            y1 = int(round(end * height))
            x0 = predicted_x - half_width - search
            x1 = predicted_x + half_width + search + 1
            if (
                old_x - half_width < 0
                or old_x + half_width >= width
                or x0 < 0 or x1 > width
                or y0 + predicted_y - vertical_search < 0
                or y1 + predicted_y + vertical_search > height
            ):
                continue
            template = before[
                y0:y1, old_x - half_width:old_x + half_width + 1
            ]
            if float(template.std()) < 8.0:
                continue
            roi = after[
                y0 + predicted_y - vertical_search:
                y1 + predicted_y + vertical_search,
                x0:x1,
            ]
            scores = cv2.matchTemplate(
                roi, template, cv2.TM_CCOEFF_NORMED
            )
            _, score, _, location = cv2.minMaxLoc(scores)
            tracked_x = (
                boundary + predicted_x - search + location[0] - old_x
            )
            side_matches.append({
                "side": side,
                "band": band_index,
                "previous_x_px": float(boundary),
                "predicted_x_px": float(boundary + rack_shift[0]),
                "tracked_x_px": float(tracked_x),
                "shift_x_px": float(tracked_x - boundary),
                "score": float(score),
                "template_box_xyxy": [
                    old_x - half_width, y0, old_x + half_width + 1, y1
                ],
                "search_box_xyxy": [
                    x0, y0 + predicted_y - vertical_search,
                    x1, y1 + predicted_y + vertical_search,
                ],
            })
        matches.extend(side_matches)
        reliable = [
            match for match in side_matches if match["score"] >= 0.78
        ]
        if len(reliable) < 2:
            if diagnostics is not None:
                diagnostics["divider_tracking"] = matches
            raise RuntimeError(
                f"D435 {side} divider has too few reliable patch matches"
            )
        shifts = np.asarray([match["shift_x_px"] for match in reliable])
        median_shift = float(np.median(shifts))
        agreeing = [
            match for match in reliable
            if abs(match["shift_x_px"] - median_shift) <= 2.0
        ]
        if len(agreeing) < 2:
            if diagnostics is not None:
                diagnostics["divider_tracking"] = matches
            raise RuntimeError(
                f"D435 {side} divider patches disagree"
            )
        for match in agreeing:
            match["agreeing"] = True
        representative = min(
            agreeing,
            key=lambda match: (
                abs(match["shift_x_px"] - median_shift),
                -match["score"],
            ),
        )
        side_shift = float(representative["shift_x_px"])
        if abs(side_shift - rack_shift[0]) > max(3.0, 0.06 * pitch):
            if diagnostics is not None:
                diagnostics["divider_tracking"] = matches
            raise RuntimeError(
                f"D435 {side} divider motion disagrees with rack motion"
            )
        if side == "left":
            left_shift = side_shift
        else:
            right_shift = side_shift
    if diagnostics is not None:
        diagnostics["divider_tracking"] = matches
    if abs(left_shift - right_shift) > max(2.5, 0.05 * pitch):
        raise RuntimeError("D435 left and right dividers moved inconsistently")
    return (
        previous_observation.left_boundary_x + left_shift,
        previous_observation.right_boundary_x + right_shift,
    )


def _save_wrist_column_diagnostics(
    image: np.ndarray,
    previous: np.ndarray | None,
    diagnostics: Mapping[str, Any],
    directory: Path,
    state: str,
    *,
    save_images: bool = True,
) -> None:
    """Keep divider diagnostics without blocking the servo on PNG encoding."""
    prefix = directory / f"wrist_column_{state}"
    if not save_images:
        serializable = {
            key: value
            for key, value in diagnostics.items()
            if key not in ("red_mask", "canny_edges")
        }
        (directory / f"wrist_column_{state}_diagnostics.json").write_text(
            json.dumps(serializable, indent=2) + "\n", encoding="utf-8"
        )
        return
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for index, cluster in enumerate(diagnostics.get("vertical_clusters", [])):
        x = int(round(cluster[0]))
        cv2.line(canvas, (x, 80), (x, height - 1), (220, 220, 220), 1)
        cv2.putText(
            canvas, f"{cluster[0]:.0f}",
            (x - 10, 95 + 17 * (index % 3)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1,
        )
    expected = diagnostics.get("expected_boundaries_px")
    if expected is not None:
        for value in expected:
            x = int(round(value))
            cv2.line(canvas, (x, 0), (x, height - 1), (255, 0, 255), 2)
        cv2.putText(
            canvas, "predicted L/R: %.1f / %.1f" % tuple(expected),
            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 0, 255), 2,
        )
    pairs = diagnostics.get("candidate_pairs", [])
    if pairs:
        closest = min(pairs, key=lambda pair: pair["score"])
        for value in (closest["left_px"], closest["right_px"]):
            x = int(round(value))
            cv2.line(canvas, (x, 140), (x, height - 1), (0, 165, 255), 2)
        cv2.putText(
            canvas,
            "nearest L/R: %.1f / %.1f  %s" % (
                closest["left_px"], closest["right_px"],
                closest["rejection"] or "accepted",
            ),
            (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 165, 255), 2,
        )
    for value in diagnostics.get("selected_boundaries_px", []):
        x = int(round(value))
        cv2.line(canvas, (x, 160), (x, height - 1), (0, 255, 0), 2)
    shaft = diagnostics.get("shaft_edges_px")
    if shaft is not None:
        for value in shaft:
            x = int(round(value))
            cv2.line(canvas, (x, 230), (x, 315), (0, 165, 255), 2)
        center = int(round(sum(shaft) / 2))
        cv2.line(canvas, (center, 230), (center, 315), (0, 255, 0), 2)
    frame_x = diagnostics.get(
        "yellow_frame_anchor_x_px", diagnostics.get("yellow_frame_right_x"),
    )
    if frame_x is not None:
        x = int(round(frame_x))
        cv2.line(canvas, (x, 145), (x, 225), (0, 255, 255), 2)
    for match in diagnostics.get("divider_tracking", []):
        x = int(round(match["tracked_x_px"]))
        color = (0, 255, 0) if match.get("agreeing") else (0, 165, 255)
        cv2.line(canvas, (x, 155), (x, height - 1), color, 2)
        cv2.putText(
            canvas,
            "%s%d %.2f" % (
                match["side"][0], match.get("band", 0), match["score"]
            ),
            (max(0, x - 30), height - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1,
        )
    tube = diagnostics.get("tube_center_px")
    if tube is not None:
        cv2.circle(
            canvas, tuple(int(round(value)) for value in tube),
            8, (0, 255, 255), 2,
        )
    if save_images:
        cv2.imwrite(str(prefix) + "_candidates.png", canvas)
        for key, suffix in (("canny_edges", "edges"), ("red_mask", "red_mask")):
            if key in diagnostics:
                cv2.imwrite(str(prefix) + f"_{suffix}.png", diagnostics[key])

    regions = diagnostics.get("registration_regions", [])
    if regions:
        registration = image.copy()
        for index, region in enumerate(regions):
            x0, y0, x1, y1 = region["box_xyxy"]
            color = (0, 255, 0) if region["agreeing"] else (0, 0, 255)
            cv2.rectangle(registration, (x0, y0), (x1, y1), color, 2)
            cv2.putText(
                registration,
                "%d: dx=%+.1f dy=%+.1f r=%.2f" % (
                    index, *region["shift_px"], region["response"]
                ),
                (8, height - 78 + 19 * index),
                cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1,
            )
        if save_images:
            cv2.imwrite(str(prefix) + "_registration.png", registration)
    shift = diagnostics.get("rack_shift_px")
    if previous is not None and shift is not None:
        aligned = cv2.warpAffine(
            previous,
            np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]),
            (width, height),
        )
        difference = cv2.convertScaleAbs(
            cv2.absdiff(aligned, image), alpha=3.0
        )
        if save_images:
            cv2.imwrite(str(prefix) + "_registration_diff.png", difference)
    serializable = {
        key: value for key, value in diagnostics.items()
        if key not in ("red_mask", "canny_edges")
    }
    (directory / f"wrist_column_{state}_diagnostics.json").write_text(
        json.dumps(serializable, indent=2) + "\n", encoding="utf-8"
    )


def _wrist_column_detection_config(
    perception_config: Mapping[str, Any],
    servo_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve grid pitch from the top-level visual config or local servo."""
    config = dict(perception_config)
    if "_placement_perception" in servo_config:
        config["_placement_perception"] = servo_config["_placement_perception"]
    pitch = config.get(
        "placement_grid_expected_horizontal_pitch_px",
        servo_config.get("placement_grid_expected_horizontal_pitch_px"),
    )
    if pitch is None or not np.isfinite(float(pitch)) or float(pitch) <= 0:
        raise RuntimeError(
            "D435 requires servo.placement_grid_expected_horizontal_pitch_px"
        )
    config["placement_grid_expected_horizontal_pitch_px"] = float(pitch)
    # V2 passes the normalized root ``servo`` mapping here.  Preserve every
    # placement detector calibration value instead of forwarding only pitch;
    # otherwise the direct V2 entry points lose the identity and temporal
    # gates that the regular V1 loader supplies.
    for key, value in servo_config.items():
        if str(key).startswith("placement_"):
            config[str(key)] = value
    # Keep placement-only identity policy in the resolved detector config;
    # ordinary perception remains backward compatible.
    for key in ("held_tube_identity_guard", "held_body_identity_guard",
                "held_upper_tip_enabled", "held_gray_tip_enabled"):
        if key in servo_config:
            config[key] = bool(servo_config[key])
    for key in (
        "held_tube_temporal_max_shift_px",
        "column_identity_gate_min_px",
        "column_identity_gate_pitch_fraction",
    ):
        if key in servo_config:
            config[key] = servo_config[key]
    for key, value in servo_config.items():
        if str(key).startswith("held_gray_tip_"):
            config[str(key)] = value
    # The raised 0.229 m placement pose has a larger, but repeatable, wrist
    # camera projection offset.  Keep this local to the D435 placement servo
    # configuration; ordinary perception and the legacy 0.214 m path retain
    # the conservative default gate.
    if "column_start_error_max_pitch_fraction" in servo_config:
        start_gate = float(servo_config["column_start_error_max_pitch_fraction"])
        if not np.isfinite(start_gate) or not 0.0 < start_gate <= 4.0:
            raise RuntimeError(
                "D435 column_start_error_max_pitch_fraction must be in (0, 4]"
            )
        config["hybrid_column_start_error_max_pitch_fraction"] = start_gate
    return config


@guard_placement_feedback
def verify_split_axes_without_motion(
    hardware,
    side_camera,
    wrist_camera,
    config: Mapping[str, Any],
    perception_config: Mapping[str, Any],
    servo_config: Mapping[str, Any],
    box_id: int,
    slot: str,
    row_tolerance_px: float,
    trace_directory: Path,
    locked_side_lines: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None,
    initial_wrist_observation: WristColumnObservation | None = None,
    initial_wrist_image: np.ndarray | None = None,
    initial_side_image: np.ndarray | None = None,
    initial_wrist_timestamp_s: float | None = None,
    locked_side_observation: SidePlaceObservation | None = None,
    placement_servo_z_m: float | None = None,
) -> dict[str, Any]:
    """Wait before descent and verify fresh pixels and D415 stationary evidence.

    Cached axis images are deliberately ignored: final evidence must follow
    the stationary wait. D415 uses the same three-frame stationary policy as
    its axis loop; clearance is diagnostic and cannot bypass the 1.5 px threshold.
    """
    hardware.wait_for_tcp_still(timeout_s=5.0)
    started = time.monotonic()
    side_config = config["side_camera"]
    prepare_fixed_grid(config, box_id)
    side_servo = dict(side_config.get("servo") or {})
    clearance_policy = clearance_settings(side_servo)
    if placement_servo_z_m is not None:
        side_servo["_placement_servo_z_m"] = float(placement_servo_z_m)
    geometry = {}
    side_servo["_placement_diagnostics"] = geometry
    held_identity = _held_tip_identity(locked_side_observation)
    if held_identity is not None:
        side_servo["_held_tip_identity"] = held_identity
        side_servo["_temporal_tube_center_x"] = held_identity["center_px"][0]
    target, row_axis = project_side_slot(config, box_id, slot)
    row_band = project_side_row_band(config, box_id, slot[0])
    rack_bands = (
        project_side_row_band(config, box_id, "K"),
        project_side_row_band(config, box_id, "A"),
    )
    paired_capture = getattr(side_camera, "capture_paired_sequence", None)
    capture_side_after = getattr(side_camera, "capture_after", None)
    capture_wrist_after = getattr(wrist_camera, "capture_after", None)
    if callable(capture_side_after) and callable(capture_wrist_after):
        side_sequence = [capture_side_after(started)]
        wrist_sequence = [capture_wrist_after(started)]
        for name, sequence in (("D415", side_sequence), ("D435", wrist_sequence)):
            stamp = float(sequence[0].timestamp)
            if not np.isfinite(stamp) or stamp <= started:
                raise RuntimeError(f"final {name} frame predates the stationary wait")
    elif callable(paired_capture):
        side_sequence, wrist_sequence = paired_capture(wrist_camera, 1, 1)
    else:
        side_sequence = side_camera.capture_sequence(1)
        wrist_sequence = wrist_camera.capture_sequence(1)
    side_image = _median_capture_color(side_camera, side_sequence)
    wrist_image = _median_capture_color(wrist_camera, wrist_sequence)
    # Save exact detector inputs even if either detector subsequently fails.
    cv2.imwrite(str(trace_directory / "v1_final_side_raw.png"), side_image)
    cv2.imwrite(str(trace_directory / "v1_final_wrist_raw.png"), wrist_image)
    if side_image.shape[:2] != (
        int(side_config.get("height", 480)), int(side_config.get("width", 640))
    ):
        raise RuntimeError("final D415 image has an unexpected size")
    kwargs = {}
    lines = getattr(side_camera, "last_row_lines", None)
    if lines is not None:
        kwargs["precomputed_slot_lines"] = lines
    diagnostics_path = trace_directory / "v1_final_detection.json"
    try:
        side_observation = _observe_side_tip_box(
            side_image, target, row_axis, row_band, rack_bands,
            ROW_LABELS.index(slot[0]), side_servo, locked_side_lines, **kwargs,
        )
        side_observations = [side_observation]
        row_acceptance = None
        if clearance_policy["enabled"]:
            near = float((side_servo.get("small_step_policy") or {}).get("near_tolerance_px", 2.))
            maximum_rechecks = int((side_servo.get("small_step_policy") or {}).get(
                "maximum_stationary_rechecks", 3))
            if maximum_rechecks < int(clearance_policy["stable_samples"]) - 1:
                raise ValueError("D415 stationary rechecks cannot supply stable clearance samples")
            for recheck in range(maximum_rechecks + 1):
                row_acceptance = evaluate_clearance(side_observations, clearance_policy)
                if (row_acceptance["action"] != "hold" or recheck == maximum_rechecks
                        or abs(side_observation.row_error_px) > near):
                    break
                hardware.wait_for_tcp_still(timeout_s=5.0)
                boundary = time.monotonic()
                if callable(capture_side_after):
                    fresh = capture_side_after(boundary)
                    stamp = float(fresh.timestamp)
                    if not np.isfinite(stamp) or stamp <= boundary:
                        raise RuntimeError("final D415 recheck frame predates the stationary wait")
                    sequence = [fresh]
                else:
                    sequence = side_camera.capture_sequence(1)
                side_image = _median_capture_color(side_camera, sequence)
                cv2.imwrite(str(trace_directory / f"v1_final_side_recheck_{recheck + 1}_raw.png"), side_image)
                if side_image.shape[:2] != (int(side_config.get("height", 480)),
                                            int(side_config.get("width", 640))):
                    raise RuntimeError("final D415 recheck image has an unexpected size")
                side_observation = _observe_side_tip_box(
                    side_image, target, row_axis, row_band, rack_bands,
                    ROW_LABELS.index(slot[0]), side_servo, locked_side_lines, **kwargs,
                )
                side_observations.append(side_observation)
            if (row_acceptance["action"] == "hold"
                    and abs(side_observation.row_error_px) <= near):
                row_acceptance = dict(row_acceptance, action="stop")
        wrist_config = _wrist_column_detection_config(perception_config, servo_config)
        gray_tip_enabled = wrist_config.get("held_gray_tip_enabled", False)
        prior_center = getattr(initial_wrist_observation, "tube_center", None)
        prior_x = float(prior_center[0]) if gray_tip_enabled and prior_center is not None else None
        prior_edges = getattr(initial_wrist_observation, "shaft_observed_edges", None)
        budget_key = ("held_gray_tip_initial_max_captures" if prior_edges is None
                      else "held_gray_tip_reidentification_max_captures")
        wrist_attempts = (int(wrist_config.get(budget_key, 5 if prior_edges is None else 6))
                          if gray_tip_enabled else 1)
        required = int(wrist_config.get("held_gray_tip_initial_frames", 3))
        timeout = float(wrist_config.get("held_gray_tip_initial_timeout_s", 2.))
        if gray_tip_enabled and (not required <= wrist_attempts <= 24
                                 or not np.isfinite(timeout) or timeout <= 0):
            raise ValueError("D435 final capture budget is invalid")
        confirmation = WristInitialConfirmation(
            required, wrist_config.get("held_gray_tip_consensus_spread_px", 3.),
            timeout, previous_edges=prior_edges,
            previous_y=getattr(initial_wrist_observation, "shaft_observed_y", None),
        ) if gray_tip_enabled else None
        deadline = time.monotonic() + timeout
        next_wrist_stamp = None
        confirmed_column_errors = []
        for attempt in range(wrist_attempts):
            if gray_tip_enabled:
                stamp = float(wrist_sequence[0].timestamp)
                if (not np.isfinite(stamp)
                        or stamp <= started
                        or (next_wrist_stamp is not None and stamp <= next_wrist_stamp)):
                    raise RuntimeError("final D435 confirmation frame is not fresh")
                next_wrist_stamp = stamp
                if time.monotonic() >= deadline:
                    raise RuntimeError("D435 final confirmation time budget exhausted")
            wrist_geometry = {}
            try:
                if confirmation is not None:
                    current_x, _ = confirmation.tube_prior()
                    if current_x is not None:
                        prior_x = current_x
                    elif confirmation.reidentifications:
                        prior_x = None
                wrist_observation = detect_wrist_column(
                    wrist_image, wrist_config, diagnostics=wrist_geometry,
                    target_column=int(slot[1:]), expected_tube_center_x=prior_x,
                    expected_tube_edges=(tuple(confirmation.previous_edges)
                                         if confirmation is not None
                                         and confirmation.previous_edges is not None else None),
                )
                if confirmation is not None:
                    confirmation.record_tube(
                        wrist_observation.tube_center,
                        wrist_observation.shaft_observed_edges, time.monotonic(),
                        observed_y=wrist_observation.shaft_observed_y,
                    )
                    confirmation.record_slot(
                        (wrist_observation.left_boundary_x, wrist_observation.right_boundary_x),
                        time.monotonic(),
                    )
                    evidence = confirmation.evidence(time.monotonic())
                    wrist_geometry["gray_tip_confirmation"] = evidence
                    if len(confirmation.tubes) <= 1:
                        confirmed_column_errors.clear()
                    if confirmation.tubes:
                        confirmed_column_errors.append(float(wrist_observation.column_error_px))
                        del confirmed_column_errors[:-required]
                    if not evidence["ready"]:
                        if attempt + 1 >= wrist_attempts:
                            raise RuntimeError("D435 final confirmation is incomplete: "
                                               f"evidence={evidence}")
                        print("D435 final confirmation pending; holding and recapturing", flush=True)
                    else:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("D435 final confirmation time budget exhausted")
                        break
                else:
                    break
            except RuntimeError as error:
                if confirmation is not None:
                    if ("gray_tip_center_px" in wrist_geometry
                            and "gray_tip_confirmation" not in wrist_geometry):
                        confirmation.record_tube(
                            wrist_geometry["gray_tip_center_px"],
                            wrist_geometry.get("gray_tip_observed_edges_px"), time.monotonic(),
                            observed_y=wrist_geometry.get("gray_tip_observed_y_px"),
                        )
                    elif "gray_tip_center_px" not in wrist_geometry:
                        confirmation.record_miss()
                wrist_geometry["error"] = str(error)
                if attempt + 1 >= wrist_attempts:
                    raise
                print("D435 final bottom check failed; holding and recapturing: %s"
                      % error, flush=True)
            finally:
                _save_wrist_column_diagnostics(
                    wrist_image, None, wrist_geometry, trace_directory,
                    f"final_{attempt + 1}", save_images=False,
                )
            boundary = max(time.monotonic(), next_wrist_stamp or 0.)
            if callable(capture_wrist_after):
                fresh = capture_wrist_after(boundary)
                if not np.isfinite(float(fresh.timestamp)) or float(fresh.timestamp) <= boundary:
                    raise RuntimeError("final D435 retry frame predates its capture boundary")
                wrist_sequence = [fresh]
            else:
                wrist_sequence = wrist_camera.capture_sequence(1)
            wrist_image = _median_capture_color(wrist_camera, wrist_sequence)
            cv2.imwrite(str(trace_directory / f"v1_final_wrist_retry_{attempt + 2}_raw.png"), wrist_image)
    except RuntimeError as error:
        diagnostics_path.write_text(
            json.dumps({"geometry": geometry, "error": str(error)}, indent=2)
            + "\n", encoding="utf-8",
        )
        raise
    diagnostics_path.write_text(
        json.dumps({"geometry": geometry,
                    "row_error_px": float(side_observation.row_error_px),
                    "column_error_px": float(wrist_observation.column_error_px),
                    "row_acceptance": row_acceptance},
                   indent=2) + "\n", encoding="utf-8",
    )
    row_error = float(side_observation.row_error_px)
    column_error = float(wrist_observation.column_error_px)
    if not np.isfinite([row_error, column_error]).all():
        raise RuntimeError("final D415/D435 pixel error is invalid")
    finished = time.monotonic()
    maximum_age = float(side_servo.get("final_joint_check_max_age_s", 5.0))
    if not np.isfinite(maximum_age) or not 0 < maximum_age <= 10:
        raise ValueError("final frame age limit must be in (0, 10] seconds")
    if finished - started > maximum_age:
        raise RuntimeError("final D415/D435 observations are too old")
    current = hardware.snapshot().tcp_pose
    # This position seeds descent; no residual or pose-motion acceptance gate.
    result = {
        "row_error_px": row_error,
        "column_error_px": column_error,
        "row_tolerance_px": ROW_TOLERANCE_PX,
        "column_tolerance_px": COLUMN_TOLERANCE_PX,
        "requested_row_tolerance_px": float(row_tolerance_px),
        "row_pass": (abs(row_error) <= ROW_TOLERANCE_PX
                     and (row_acceptance is None or row_acceptance["action"] == "accept")),
        "row_pixel_pass": abs(row_error) <= ROW_TOLERANCE_PX,
        "row_acceptance": row_acceptance,
        "column_pass": abs(column_error) <= COLUMN_TOLERANCE_PX,
        "row_spread_px": float(np.ptp([value.row_error_px for value in side_observations])),
        "column_spread_px": (float(np.ptp(confirmed_column_errors))
                             if confirmed_column_errors else 0.0),
        "samples_per_camera": 1,
        "side_samples": len(side_observations),
        "wrist_samples": len(confirmation.tubes) if confirmation is not None else 1,
        "wrist_confirmation": confirmation.evidence(finished) if confirmation is not None else None,
        "initial_wrist_observation_reused": False,
        "duration_s": finished - started,
        "tcp_pose": current.tolist(),
    }
    cv2.imwrite(str(trace_directory / "v1_final_side.png"),
                draw_side_overlay(side_image, side_observation, box_id, slot, "FINAL CHECK"))
    cv2.imwrite(str(trace_directory / "v1_final_wrist.png"),
                draw_wrist_column_overlay(wrist_image, wrist_observation, box_id, slot, "FINAL CHECK"))
    (trace_directory / "v1_final_pixels.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8",
    )
    return result


@guard_placement_feedback
def align_wrist_column(
    hardware,
    camera,
    perception_config: Mapping[str, Any],
    box_id: int,
    slot: str,
    locked_tcp: np.ndarray,
    base_column_axis: np.ndarray,
    arm_config: Mapping[str, Any],
    servo_config: Mapping[str, Any],
    show_preview: bool,
    trace_directory: Path,
    session: AxisSession | None = None,
) -> tuple[np.ndarray, WristColumnObservation]:
    """Align D435 using base Y; a tube left of its slot moves -Y."""
    settle_settings = dict(
        stable_duration_s=float(servo_config.get("column_step_stable_duration_s", .6)),
        translation_span_m=float(servo_config.get("column_step_translation_span_m", .00015)),
        orientation_span_rad=float(servo_config.get("column_step_orientation_span_rad", .002)),
        timeout_s=float(servo_config.get("column_step_settle_timeout_s", 5.0)),
        minimum_wait_s=float(servo_config.get("column_step_start_delay_s", .3)),
    )
    limits = np.asarray(list(settle_settings.values()))
    if (not np.isfinite(limits).all() or np.any(limits[:4] <= 0)
            or limits[4] < 0 or limits[3] <= limits[0] + limits[4] + 1e-9):
        raise ValueError("D435 per-step stationary wait limits are invalid")
    # 1 -> 10 decreases base Y. D435 must not introduce any X correction.
    # Keep base_column_axis in the API for existing callers/replay adapters.
    base_axis = np.asarray([0., 1.], dtype=np.float64)
    capture_attempts = int(servo_config.get("column_capture_attempts", 3))
    if not 1 <= capture_attempts <= 5:
        raise RuntimeError("D435 column capture attempts must be 1..5")
    previous_image = None
    previous_observation = None
    column_detection_config = _wrist_column_detection_config(
        perception_config, servo_config
    )
    save_intermediate_images = bool(
        servo_config.get("_v2_save_intermediate_images", True)
    )
    frame_not_before: float | None = None

    def wait_after_command(remaining_s: float, before=None, target=None) -> float:
        nonlocal frame_not_before
        print(
            "D435 waiting for this command to settle before recapturing",
            flush=True,
        )
        rejection_settings = ({} if before is None else dict(
            rejection_before_tcp=before, rejection_target_tcp=target))
        try:
            hardware.wait_for_tcp_still(
                **{**settle_settings, **rejection_settings,
                   "timeout_s": min(settle_settings["timeout_s"], remaining_s)},
            )
        finally:
            frame_not_before = time.monotonic()
        return frame_not_before

    def cache_effective_image(effective_image: np.ndarray) -> None:
        """Expose the image that supplied geometry to V2's paired final gate."""
        if hasattr(camera, "last_median_color"):
            camera.last_median_color = np.asarray(effective_image)
            camera.last_median_frame_count = 1

    def capture(state: str):
        nonlocal previous_image, previous_observation
        safe_state = state.lower().replace(" ", "_")
        gray_lock = column_detection_config.get("held_gray_tip_enabled", False)
        initial_gray_lock = previous_image is None and gray_lock
        required = (int(column_detection_config.get("held_gray_tip_initial_frames", 3))
                    if gray_lock else 1)
        if gray_lock and not 2 <= required <= 5:
            raise RuntimeError("D435 gray tube-bottom confirmation frames must be between 2 and 5")
        budget_key = ("held_gray_tip_initial_max_captures" if initial_gray_lock
                      else "held_gray_tip_reidentification_max_captures")
        attempts = (int(column_detection_config.get(budget_key, 5 if initial_gray_lock else 6))
                    if gray_lock else capture_attempts)
        timeout = float(column_detection_config.get("held_gray_tip_initial_timeout_s", 2.))
        if gray_lock and (not required <= attempts <= 24
                          or not np.isfinite(timeout) or timeout <= 0):
            raise ValueError("D435 stationary capture budget is invalid")
        confirmation = WristInitialConfirmation(
            required, column_detection_config.get("held_gray_tip_consensus_spread_px", 3.),
            timeout,
            previous_edges=getattr(previous_observation, "shaft_observed_edges", None),
            previous_y=getattr(previous_observation, "shaft_observed_y", None),
        ) if gray_lock else None
        deadline = time.monotonic() + timeout
        reference_image, reference_observation = previous_image, previous_observation
        last_error = None
        next_capture_boundary = frame_not_before
        for attempt in range(attempts):
            if gray_lock and time.monotonic() >= deadline:
                raise RuntimeError(
                    "D435 stationary confirmation is incomplete: time budget exhausted; "
                    f"evidence={confirmation.evidence(time.monotonic())}; last error={last_error}"
                )
            print(
                "【信息】D435 %s 视觉采集 %d/%d，验证管底及目标列。"
                % (state, attempt + 1, attempts), flush=True,
            )
            if next_capture_boundary is None:
                sequence = camera.capture_sequence(1)
            else:
                capture_after = getattr(camera, "capture_after", None)
                if not callable(capture_after):
                    raise RuntimeError("D435 camera cannot capture after the stationary boundary")
                sequence = [capture_after(next_capture_boundary)]
                stamp = float(sequence[0].timestamp)
                if not np.isfinite(stamp) or stamp <= next_capture_boundary:
                    raise RuntimeError("D435 frame predates the completed stationary wait")
            if gray_lock:
                next_capture_boundary = float(sequence[0].timestamp)
                if not np.isfinite(next_capture_boundary):
                    raise RuntimeError("D435 stationary confirmation frame has no valid timestamp")
            image = _median_capture_color(camera, sequence)
            attempt_state = (
                safe_state if attempt == 0
                else f"{safe_state}_retry_{attempt + 1}"
            )
            raw_path = trace_directory / f"wrist_column_{attempt_state}_raw.png"
            if save_intermediate_images:
                cv2.imwrite(str(raw_path), image)
            diagnostics = {"state": state, "attempt": attempt + 1}

            def record_tube_evidence():
                # Tube geometry is saved before rack detection. A missing
                # divider must not erase a successfully measured silhouette.
                if confirmation is not None and "gray_tip_center_px" in diagnostics:
                    confirmation.record_tube(
                        diagnostics["gray_tip_center_px"],
                        diagnostics.get("gray_tip_observed_edges_px"), time.monotonic(),
                        observed_y=diagnostics.get("gray_tip_observed_y_px"),
                    )

            try:
                expected_boundaries = None
                tracked_boundaries = None
                expected_tube_center_x = None
                expected_tube_edges = None
                if confirmation is not None:
                    confirmation.evidence(time.monotonic())
                    expected_tube_center_x, expected_tube_edges = confirmation.tube_prior()
                if reference_image is not None:
                    # Preserve the numbered walls from the first valid frame,
                    # even while collecting initial confirmations.
                    expected_boundaries = (
                        reference_observation.left_boundary_x,
                        reference_observation.right_boundary_x,
                    )
                    try:
                        rack_shift = _wrist_rack_translation(
                            reference_image,
                            image,
                            reference_observation.horizontal_pitch_px,
                            diagnostics,
                            expected_boundaries,
                        )
                        expected_boundaries = tuple(value + rack_shift[0]
                                                    for value in expected_boundaries)
                        tracked_boundaries = _track_wrist_dividers(
                            reference_image, image, reference_observation,
                            rack_shift, diagnostics,
                        )
                    except RuntimeError as error:
                        if not initial_gray_lock:
                            raise
                        # No motion has been allowed during this window. Try
                        # independent current-frame indexing against the lock.
                        diagnostics["initial_divider_tracking_error"] = str(error)
                    # The rack shift predicts only the background dividers.
                    # The held tube is attached to the wrist and should remain
                    # at its previous shaft x in the camera image.
                    if (expected_tube_center_x is None
                            and (confirmation is None or not confirmation.reidentifications)):
                        expected_tube_center_x = float(reference_observation.tube_center[0])
                        expected_tube_edges = reference_observation.shaft_observed_edges
                if confirmation is not None and confirmation.previous_edges is not None:
                    expected_tube_edges = tuple(confirmation.previous_edges)

                def observe_frame(
                    frame_image: np.ndarray,
                    frame_geometry: dict[str, Any],
                ) -> WristColumnObservation:
                    """Detect one fresh frame using the locked divider/tube priors."""
                    return detect_wrist_column(
                        frame_image,
                        column_detection_config,
                        expected_boundaries,
                        frame_geometry,
                        tracked_boundaries,
                        target_column=int(slot[1:]),
                        expected_tube_center_x=expected_tube_center_x,
                        expected_tube_edges=expected_tube_edges,
                    )

                observation = observe_frame(image, diagnostics)
                if gray_lock:
                    if "gray_tip_center_px" in diagnostics:
                        record_tube_evidence()
                    else:
                        edges = observation.shaft_observed_edges
                        confirmation.record_tube(
                            observation.tube_center, edges, time.monotonic(),
                            observed_y=observation.shaft_observed_y,
                        )
                    confirmation.record_slot(
                        (observation.left_boundary_x, observation.right_boundary_x),
                        time.monotonic(),
                    )
                    if initial_gray_lock:
                        reference_image, reference_observation = image, observation
                    evidence = confirmation.evidence(time.monotonic())
                    diagnostics["gray_tip_confirmation"] = evidence
                    if evidence["reidentifications"] and not confirmation.tubes:
                        print("D435 outer edges changed consistently; holding and "
                              "re-identifying the tube before three fresh confirmations", flush=True)
                    if not evidence["ready"]:
                        if attempt + 1 >= attempts or time.monotonic() >= deadline:
                            raise RuntimeError(
                                "D435 stationary confirmation is incomplete: "
                                f"evidence={evidence}; last error={last_error}"
                            )
                        print("D435 confirmation: tube %d/%d, slot %d/%d; holding and recapturing"
                              % (evidence["tube_frames"], required,
                                 evidence["slot_frames"], required), flush=True)
                        continue
                    if time.monotonic() >= deadline:
                        raise RuntimeError("D435 stationary confirmation exceeded its time budget")
                # V2 may attach an optional learned shadow observer to the
                # synchronized D435 wrapper.  It receives the same fresh
                # image and deterministic divider result, but its proposal is
                # never substituted into this V1 control loop.
                learned_observer = getattr(
                    camera, "record_d435_observation", None
                )
                if callable(learned_observer):
                    try:
                        learned = learned_observer(
                            image,
                            observation,
                            expected_boundaries=expected_boundaries,
                            phase=state,
                        )
                        if learned is not None:
                            diagnostics["learned_perception"] = {
                                "status": getattr(learned, "status", None),
                                "reason": getattr(learned, "reason", None),
                                "identity": getattr(learned, "identity", None),
                                "confidence": getattr(learned, "confidence", None),
                                "used_for_geometry": getattr(
                                    learned, "used_for_geometry", False
                                ),
                            }
                    except Exception as error:
                        diagnostics["learned_perception_error"] = str(error)
            except RuntimeError as error:
                last_error = str(error)
                if gray_lock and "gray_tip_confirmation" not in diagnostics:
                    if "gray_tip_center_px" not in diagnostics:
                        confirmation.record_miss()
                    record_tube_evidence()
                    diagnostics["gray_tip_confirmation"] = confirmation.evidence(time.monotonic())
                diagnostics["error"] = str(error)
                if not save_intermediate_images:
                    cv2.imwrite(str(raw_path), image)
                # Keep a shadow-only learning sample even when the
                # deterministic divider detector rejects this frame.  Passing
                # no deterministic observation makes the result diagnostic
                # only; the retry/hold decision below is unchanged.
                learned_observer = getattr(camera, "record_d435_observation", None)
                if callable(learned_observer):
                    try:
                        learned = learned_observer(
                            image,
                            None,
                            expected_boundaries=expected_boundaries,
                            phase=f"{state}_detector_failed",
                        )
                        if learned is not None:
                            diagnostics["learned_perception"] = {
                                "status": getattr(learned, "status", None),
                                "reason": getattr(learned, "reason", None),
                                "identity": getattr(learned, "identity", None),
                                "confidence": getattr(learned, "confidence", None),
                            }
                    except Exception as learned_error:
                        diagnostics["learned_perception_error"] = str(
                            learned_error
                        )
                if attempt + 1 >= attempts:
                    raise
                print(
                    "D435 image check %d/%d failed: %s; recapturing "
                    "without arm motion"
                    % (attempt + 1, attempts, error),
                    flush=True,
                )
                continue
            finally:
                _save_wrist_column_diagnostics(
                    image, previous_image, diagnostics,
                    trace_directory,
                    attempt_state,
                    save_images=(
                        save_intermediate_images
                        or "error" in diagnostics
                    ),
                )
            break
        previous_image = image
        previous_observation = observation
        overlay = draw_wrist_column_overlay(
            image, observation, box_id, slot, state
        )
        if save_intermediate_images:
            cv2.imwrite(
                str(
                    trace_directory
                    / f"wrist_column_{attempt_state}_overlay.png"
                ),
                overlay,
            )
        _show_wrist_column(
            image, observation, box_id, slot, state, show_preview
        )
        return image, observation

    settings = {
        "probe_m": servo_config.get("column_probe_m", .0015),
        "maximum_step_m": servo_config.get("column_maximum_step_m", .0018),
        "maximum_total_correction_m": servo_config.get(
            "column_maximum_total_correction_m", .012),
        "maximum_steps": servo_config.get("column_maximum_steps", 12),
        "time_budget_s": servo_config.get("column_time_budget_s", 60.0),
        "nominal_response_px_per_m": servo_config.get(
            "column_nominal_response_px_per_m", -2500.0),
        "response_damping": servo_config.get("column_response_damping", 1.0),
        "_precomputed_derivative": servo_config.get("_precomputed_derivative"),
        "pixel_stagnation_compensation": servo_config.get(
            "column_pixel_stagnation_compensation", {},
        ),
        "small_step_policy": servo_config.get("column_small_step_policy", {"enabled": True}),
    }
    session = AxisSession() if session is None else session
    try:
        current, image, observation, session = align_pixel_axis(
            hardware, capture, lambda value: value.column_error_px,
            locked_tcp, base_axis, settings, tolerance_px=COLUMN_TOLERANCE_PX,
            name="D435 1-10", session=session, after_command=wait_after_command,
            direction_of=lambda value: np.sign(
                value.tube_center[0] - value.target_x),
        )
    finally:
        (trace_directory / "column_pixel_servo_history.json").write_text(
            json.dumps(session.history, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if session.response is not None and isinstance(servo_config, dict):
        servo_config["_measured_column_response"] = session.response
    cache_effective_image(image)
    cv2.imwrite(
        str(trace_directory / "wrist_column_servo_aligned.png"),
        draw_wrist_column_overlay(image, observation, box_id, slot, "ALIGNED"),
    )
    return current, observation
