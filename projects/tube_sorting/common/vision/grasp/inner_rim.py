"""Fresh inner-mouth ellipse measurements shared by grasp teaching and servo."""

import time

import cv2
import numpy as np

from .fragment_inner_rim import (
    MINIMUM_ARC_COVERAGE_DEG, MINIMUM_EDGE_SUPPORT,
    POOLED_HYPOTHESES, fit_inner_fragments,
)
from .rim import validate_options
from tube_sorting.common.workflow.errors import TaskError
from tube_sorting.common.workflow.types import Frame, TubeCenter, finite_vector


METHOD = "inner_rim_guided_v3"
# Retained for the historical v1 offline diagnostic renderer only.
HYPOTHESES_PER_CONTOUR = 41


def candidate_edges(patch: np.ndarray, options: dict) -> tuple[np.ndarray, np.ndarray]:
    """Retain the original pale mask and candidate-edge extraction exactly."""
    blue, green, red = cv2.split(patch)
    red_value = red.astype(np.float32)
    neutral = np.minimum(blue, green).astype(np.float32)
    pale = (
        (red_value >= float(options["pale_minimum_value"]))
        & (neutral >= float(options["pale_neutral_ratio"]) * np.maximum(red_value, 1.))
        & (red_value >= .82 * green.astype(np.float32))
        & (red_value >= .82 * blue.astype(np.float32))
    ).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    pale = cv2.morphologyEx(pale, cv2.MORPH_CLOSE, kernel, iterations=1)
    pale_edges = cv2.Canny(pale, 40, 120)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    image_edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .8), 45, 135)
    edges = cv2.bitwise_or(pale_edges, cv2.bitwise_and(
        image_edges, cv2.dilate(pale, kernel, iterations=1),
    ))
    return pale, edges


class InnerRimCenter:
    """Measure the current inner rim; never fall back to an outer rim or hint."""

    method = METHOD

    def __init__(self, options: dict) -> None:
        validate_options(options)
        self.options = dict(options)
        self.last_diagnostics = None

    def estimate(self, frame: Frame, hint, pitch_px: float) -> TubeCenter:
        started = time.monotonic()
        hint = finite_vector(hint, 2, "mouth hint")
        if not np.isfinite(pitch_px) or pitch_px < 4:
            raise TaskError("recognition", "rim_scale_invalid", "Invalid mouth-plane pitch")
        options = self.options
        identity = pitch_px * options["identity_radius_pitch_fraction"]
        maximum = pitch_px * options["maximum_radius_pitch_fraction"]
        side = max(options["roi_min_px"], pitch_px * options["roi_pitch_fraction"],
                   2 * (maximum + identity + 2))
        if side > options["roi_max_px"]:
            raise TaskError("recognition", "rim_roi_budget", "Complete mouth exceeds configured ROI budget")
        radius = int(np.ceil(side / 2))
        height, width = frame.color.shape[:2]
        x, y = np.rint(hint).astype(int)
        roi = [max(0, x - radius), max(0, y - radius),
               min(width, x + radius + 1), min(height, y + radius + 1)]
        diagnostics = {"roi": roi, "hint_px": hint, "pitch_px": float(pitch_px),
                       "center_semantics": "inner_mouth_rim_ellipse", "detector_method": METHOD,
                       "pooled_hypotheses": POOLED_HYPOTHESES,
                       "minimum_edge_support_fraction": options.get("minimum_edge_support_fraction",
                                                                    MINIMUM_EDGE_SUPPORT),
                       "minimum_arc_coverage_deg": MINIMUM_ARC_COVERAGE_DEG,
                       "grouping": "radial groups with gradient-weighted angular sampling"}
        self.last_diagnostics = (frame, diagnostics)
        try:
            x0, y0, x1, y1 = roi
            patch = frame.color[y0:y1, x0:x1]
            if min(patch.shape[:2], default=0) < 18:
                raise RuntimeError("Inner-rim ROI is outside the wrist image")
            pale, edges = candidate_edges(patch, options)
            diagnostics.update(pale_mask=pale, edges=edges)
            result = fit_inner_fragments(frame.color, edges, roi, hint, pitch_px, options)
            selected = result["selected"]
            diagnostics.update(candidate_count=result["hypotheses"],
                               accepted_candidates=result["accepted_count"],
                               guided_attempts=result["guided_attempts"],
                               uniform_attempts=result["uniform_attempts"],
                               guided_groups=result["guided_groups"],
                               identity_radius_pitch_fraction=result["identity_radius_pitch_fraction"],
                               minimum_red_support=result["minimum_red_support"],
                               minimum_red_quadrant_support=result["minimum_red_quadrant_support"])
            if selected is None:
                reasons = {}
                for candidate in result["candidates"]:
                    for reason in candidate["rejected_by"]:
                        reasons[reason] = reasons.get(reason, 0) + 1
                diagnostics["rejected_candidates_by_condition"] = reasons
                raise RuntimeError("No supported inner-mouth ellipse; outer-rim fallback is disabled")
            ellipse = selected["ellipse"]
            confidence = float(np.clip(selected["score"], 0., 1.))
            if confidence < options["minimum_confidence"]:
                raise RuntimeError("Inner-mouth ellipse evidence score is below minimum")
            diagnostics.update(
                center_px=np.asarray(ellipse[0]), ellipse_axes_px=ellipse[1],
                ellipse_angle_deg=ellipse[2], confidence=confidence,
                inlier_points_px=selected["inlier_points_px"],
                inlier_fraction=selected["pool_inlier_fraction"],
                inlier_fraction_basis="pooled_inner_polarity_edges",
                supporting_fragments=selected["supporting_fragments"],
                arc_coverage_deg=selected["arc_coverage_deg"],
                lip_support_fraction=selected["red_support_fraction"],
                lip_weakest_quadrant=selected["weakest_red_quadrant"],
                edge_support_fraction=selected["edge_support_fraction"],
                bright_outside_fraction=selected["bright_outside_fraction"],
                detection_elapsed_s=time.monotonic() - started,
                score_meaning="edge evidence quality, not center accuracy probability",
            )
            return TubeCenter(
                np.asarray(ellipse[0]), max(1.01, min(.3 * pitch_px, .25 * sum(ellipse[1]))),
                frame.number, frame.captured_at, "pale_rim_ransac", confidence, diagnostics,
            )
        except (RuntimeError, ValueError, cv2.error) as error:
            diagnostics.update(error=str(error), detection_elapsed_s=time.monotonic() - started)
            raise TaskError("recognition", "mouth_rim_missing", str(error),
                            frame_number=frame.number, roi=roi) from error
