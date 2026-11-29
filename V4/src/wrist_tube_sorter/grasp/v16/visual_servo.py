"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from dataclasses import dataclass

from typing import Mapping, Sequence

import cv2

import numpy as np

from .perception import _refine_dark_hole_center, detect_local_tube_center

def _vector(value: Sequence[float], size: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite values")
    return result


class OnlineImageJacobian:
    """Fit target_pixel_delta = J * TCP_XY_delta from current motion."""

    def __init__(self, condition_max: float = 50.0, ridge: float = 1e-8) -> None:
        self.condition_max = float(condition_max)
        self.ridge = float(ridge)
        self.motion_samples: list[np.ndarray] = []
        self.visual_samples: list[np.ndarray] = []
        self.matrix: np.ndarray | None = None
        self.condition_number: float | None = None

    def add(self, motion_xy_m, target_delta_px) -> bool:
        """Add one measured response and refit the 2 by 2 matrix."""
        motion = _vector(motion_xy_m, 2, "motion sample")
        visual = _vector(target_delta_px, 2, "visual sample")
        if float(np.linalg.norm(motion)) < 1e-5:
            # A sub-deadband correction carries no useful information for
            # refitting, but it is normal near visual convergence. Preserve
            # the last valid estimate instead of failing the servo run.
            return self.valid
        had_valid_matrix = self.valid
        previous_motion = list(self.motion_samples)
        previous_visual = list(self.visual_samples)
        previous_matrix = None if self.matrix is None else self.matrix.copy()
        previous_condition = self.condition_number
        self.motion_samples.append(motion)
        self.visual_samples.append(visual)
        self.motion_samples = self.motion_samples[-16:]
        self.visual_samples = self.visual_samples[-16:]
        fitted = self.fit()
        if had_valid_matrix and not fitted:
            # A quantized, held, or mismatched visual observation must not
            # destroy a calibration that was already usable. Restore the
            # previous model and discard only this rejected sample.
            self.motion_samples = previous_motion
            self.visual_samples = previous_visual
            self.matrix = previous_matrix
            self.condition_number = previous_condition
            return True
        return fitted

    def fit(self) -> bool:
        """Fit the current matrix with ridge least squares."""
        if len(self.motion_samples) < 2:
            self.matrix = None
            self.condition_number = None
            return False
        motion = np.stack(self.motion_samples, axis=1)
        visual = np.stack(self.visual_samples, axis=1)
        gram = motion @ motion.T + self.ridge * np.eye(2)
        try:
            matrix = visual @ motion.T @ np.linalg.inv(gram)
        except np.linalg.LinAlgError:
            self.matrix = None
            self.condition_number = float("inf")
            return False
        singular = np.linalg.svd(matrix, compute_uv=False)
        condition = (
            float("inf")
            if singular[-1] <= 1e-9
            else float(singular[0] / singular[-1])
        )
        self.matrix = matrix
        self.condition_number = condition
        return bool(np.isfinite(condition) and condition <= self.condition_max)

    def set_matrix(self, matrix) -> bool:
        """Load a previously validated 2-by-2 image Jacobian."""
        candidate = np.asarray(matrix, dtype=np.float64)
        if candidate.shape != (2, 2) or not np.isfinite(candidate).all():
            raise ValueError("image Jacobian matrix must be finite and 2 by 2")
        singular = np.linalg.svd(candidate, compute_uv=False)
        condition = (
            float("inf")
            if singular[-1] <= 1e-9
            else float(singular[0] / singular[-1])
        )
        if not np.isfinite(condition) or condition > self.condition_max:
            raise ValueError(
                "fixed image Jacobian is ill-conditioned: "
                f"{condition} > {self.condition_max}"
            )
        self.motion_samples.clear()
        self.visual_samples.clear()
        self.matrix = candidate.copy()
        self.condition_number = condition
        return True

    @property
    def valid(self) -> bool:
        return bool(
            self.matrix is not None
            and self.condition_number is not None
            and np.isfinite(self.condition_number)
            and self.condition_number <= self.condition_max
        )

    def motion_for_target_shift(
        self,
        desired_target_delta_px,
        damping: float,
        step_max_m: float,
        axis_aligned: bool = False,
    ) -> np.ndarray:
        """Return a damped and norm-clipped TCP XY step."""
        if not self.valid or self.matrix is None:
            raise RuntimeError("image Jacobian is unavailable or ill-conditioned")
        desired = _vector(desired_target_delta_px, 2, "desired target shift")
        left, singular, right_transpose = np.linalg.svd(
            self.matrix, full_matrices=False
        )
        gains = singular / (singular * singular + float(damping) ** 2)
        step = right_transpose.T @ (gains * (left.T @ desired))
        norm = float(np.linalg.norm(step))
        if norm > float(step_max_m):
            step *= float(step_max_m) / norm
        if axis_aligned:
            step = self._ordered_axis_candidates(step, desired)[0]
        return step

    def axis_aligned_motion_candidates(
        self,
        desired_target_delta_px,
        damping: float,
        step_max_m: float,
    ) -> tuple[np.ndarray, ...]:
        """Return usable X/Y-only steps ordered by predicted pixel benefit."""
        desired = _vector(desired_target_delta_px, 2, "desired target shift")
        full_step = self.motion_for_target_shift(
            desired,
            damping,
            step_max_m,
            axis_aligned=False,
        )
        return self._ordered_axis_candidates(full_step, desired)

    def _ordered_axis_candidates(
        self,
        full_step: np.ndarray,
        desired: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        if self.matrix is None:
            raise RuntimeError("image Jacobian is unavailable")
        candidates = (
            np.asarray([full_step[0], 0.0]),
            np.asarray([0.0, full_step[1]]),
        )
        usable = tuple(
            candidate
            for candidate in candidates
            if float(np.linalg.norm(candidate)) >= 1e-5
        )
        if not usable:
            raise RuntimeError("axis-aligned visual step is too small")
        return tuple(
            sorted(
                usable,
                key=lambda candidate: float(
                    np.linalg.norm(desired - self.matrix @ candidate)
                ),
            )
        )


@dataclass(frozen=True)
class TargetTrack:
    """One local target tracking update."""

    center: np.ndarray
    delta: np.ndarray
    points: int


@dataclass(frozen=True)
class PlanarGridTrack:
    """One frame-to-frame update of a semantic grid on the rack plane."""

    centers: dict[str, np.ndarray]
    quadrilateral: np.ndarray
    homography: np.ndarray
    points: int


def track_planar_grid(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    centers: Mapping[str, Sequence[float]],
    quadrilateral: np.ndarray,
    minimum_points: int,
    lk_error_max: float,
    reprojection_error_px: float,
) -> PlanarGridTrack:
    """Track the rack plane and transform every semantic slot together.

    Unlike local tube tracking, this estimates one robust projective transform
    from features distributed over the complete visible rack. Consequently an
    individual slot cannot silently jump to a neighbouring tube.
    """
    before = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)
    quad = np.asarray(quadrilateral, dtype=np.float32).reshape(4, 2)
    mask = np.zeros(before.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    points = cv2.goodFeaturesToTrack(
        before,
        maxCorners=300,
        qualityLevel=0.005,
        minDistance=3,
        mask=mask,
        blockSize=5,
    )
    if points is None or len(points) < int(minimum_points):
        count = 0 if points is None else len(points)
        raise RuntimeError(
            f"rack-plane optical flow found only {count} initial features"
        )
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        40,
        0.01,
    )
    tracked, status, errors = cv2.calcOpticalFlowPyrLK(
        before,
        after,
        points,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=criteria,
    )
    if tracked is None or status is None or errors is None:
        raise RuntimeError("rack-plane optical flow returned no result")
    backtracked, back_status, back_errors = cv2.calcOpticalFlowPyrLK(
        after,
        before,
        tracked,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=criteria,
    )
    if backtracked is None or back_status is None or back_errors is None:
        raise RuntimeError("rack-plane backward optical flow returned no result")
    valid = status.reshape(-1).astype(bool)
    valid &= errors.reshape(-1) <= float(lk_error_max)
    valid &= back_status.reshape(-1).astype(bool)
    valid &= back_errors.reshape(-1) <= float(lk_error_max)
    forward_backward = np.linalg.norm(
        backtracked.reshape(-1, 2) - points.reshape(-1, 2), axis=1
    )
    valid &= forward_backward <= 2.0
    source = points.reshape(-1, 2)[valid]
    destination = tracked.reshape(-1, 2)[valid]
    if len(source) < int(minimum_points):
        raise RuntimeError(
            f"rack-plane optical flow retained only {len(source)} features"
        )
    homography, inlier_mask = cv2.findHomography(
        source,
        destination,
        cv2.RANSAC,
        float(reprojection_error_px),
        maxIters=2000,
        confidence=0.995,
    )
    if homography is None or inlier_mask is None:
        raise RuntimeError("rack-plane homography estimation failed")
    inliers = int(np.count_nonzero(inlier_mask))
    if inliers < int(minimum_points):
        raise RuntimeError(
            f"rack-plane homography retained only {inliers} inliers"
        )
    transformed_quad = cv2.perspectiveTransform(
        quad.reshape(-1, 1, 2), homography
    ).reshape(4, 2)
    previous_area = abs(float(cv2.contourArea(quad)))
    current_area = abs(float(cv2.contourArea(transformed_quad)))
    area_ratio = current_area / max(previous_area, 1.0)
    if not 0.65 <= area_ratio <= 1.55:
        raise RuntimeError(
            f"rack-plane homography changed area implausibly: {area_ratio:.3f}"
        )
    names = list(centers)
    values = np.asarray([centers[name] for name in names], np.float32)
    transformed = cv2.perspectiveTransform(
        values.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    return PlanarGridTrack(
        centers={
            name: point.astype(np.float64)
            for name, point in zip(names, transformed)
        },
        quadrilateral=transformed_quad.astype(np.float64),
        homography=homography.astype(np.float64),
        points=inliers,
    )


def track_target_center(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    center_px,
    roi_radius_px: int,
    minimum_points: int,
    maximum_jump_px: float,
    lk_error_max: float,
    refine_center: bool = True,
    *,
    expected_center_px=None,
) -> TargetTrack:
    """Track local texture independently and bound its position residual.

    With expected_center_px, maximum_jump_px bounds disagreement with the
    rack prediction in the new image. Without it, retain the original bound
    on absolute displacement. The prediction never seeds the optical flow.
    """
    before = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)
    center = _vector(center_px, 2, "target center")
    reference = (
        center if expected_center_px is None
        else _vector(expected_center_px, 2, "expected target center")
    )
    mask = np.zeros(before.shape, dtype=np.uint8)
    cv2.circle(
        mask,
        tuple(np.round(center).astype(int)),
        int(roi_radius_px),
        255,
        -1,
    )
    points = cv2.goodFeaturesToTrack(
        before,
        maxCorners=50,
        qualityLevel=0.01,
        minDistance=2,
        mask=mask,
        blockSize=3,
    )
    if points is None or len(points) < minimum_points:
        raise RuntimeError("target optical flow has too few initial features")
    tracked, status, errors = cv2.calcOpticalFlowPyrLK(
        before,
        after,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if tracked is None or status is None or errors is None:
        raise RuntimeError("target optical flow returned no result")
    backtracked, back_status, back_errors = cv2.calcOpticalFlowPyrLK(
        after,
        before,
        tracked,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if backtracked is None or back_status is None or back_errors is None:
        raise RuntimeError("target backward optical flow returned no result")
    valid = status.reshape(-1).astype(bool)
    valid &= errors.reshape(-1) <= float(lk_error_max)
    valid &= back_status.reshape(-1).astype(bool)
    valid &= back_errors.reshape(-1) <= float(lk_error_max)
    forward_backward = np.linalg.norm(
        backtracked.reshape(-1, 2) - points.reshape(-1, 2),
        axis=1,
    )
    valid &= forward_backward <= 1.5
    source = points.reshape(-1, 2)[valid]
    destination = tracked.reshape(-1, 2)[valid]
    if len(source) < minimum_points:
        raise RuntimeError(
            f"target optical flow retained only {len(source)} features"
        )
    affine, affine_inliers = cv2.estimateAffinePartial2D(
        source,
        destination,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=1000,
        confidence=0.99,
        refineIters=10,
    )
    if affine is not None and affine_inliers is not None:
        inlier_count = int(np.count_nonzero(affine_inliers))
    else:
        inlier_count = 0
    if affine is not None and inlier_count >= minimum_points:
        predicted = affine @ np.asarray([center[0], center[1], 1.0])
        flow_delta = predicted.astype(np.float64) - center
    else:
        displacements = destination - source
        median = np.median(displacements, axis=0)
        residual = np.linalg.norm(displacements - median, axis=1)
        threshold = max(0.75, 2.5 * float(np.median(residual)))
        inliers = residual <= threshold
        inlier_count = int(inliers.sum())
        if inlier_count < minimum_points:
            raise RuntimeError(
                f"target optical flow retained only {inlier_count} inliers"
            )
        flow_delta = np.median(displacements[inliers], axis=0).astype(np.float64)
    predicted = center + flow_delta
    position_error = float(np.linalg.norm(predicted - reference))
    if position_error > maximum_jump_px:
        if expected_center_px is not None:
            raise RuntimeError(
                "target optical flow differs from rack prediction: "
                f"{position_error:.2f}/{maximum_jump_px:.2f}px"
            )
        raise RuntimeError(
            f"target optical flow jumped {np.linalg.norm(flow_delta):.2f} px"
        )
    if not bool(refine_center):
        # Motion-consensus callers need an independent displacement estimate.
        # Dark-hole/Hough recentering contains appearance bias even between
        # identical frames and must not be fed back into the semantic grid.
        return TargetTrack(predicted, flow_delta, inlier_count)
    refined, confidence = _refine_dark_hole_center(
        after,
        (float(predicted[0]), float(predicted[1])),
        max(4, int(round(roi_radius_px * 0.38))),
        maximum_shift_px=max(1.5, 0.20 * roi_radius_px),
    )
    refined_value = np.asarray(refined, dtype=np.float64)
    refinement_distance = float(np.linalg.norm(refined_value - predicted))
    current = (
        refined_value
        if confidence > 0.0 and refinement_distance <= 1.0
        else predicted
    )
    # Optical flow follows texture, not necessarily the tube axis.  Once the
    # motion prediction is available, perform a small red-opening reacquisition
    # around it.  The semantic identity still comes from the tracked ROI; this
    # step only improves the subpixel centre used by the servo.
    try:
        local = detect_local_tube_center(
            after_bgr,
            (float(predicted[0]), float(predicted[1])),
            search_radius_px=max(8, min(18, int(round(0.75 * roi_radius_px)))),
            hue_ranges=((0, 15), (165, 179)),
            minimum_saturation=100,
            hough_param1=70.0,
            hough_param2=7.0,
            minimum_radius_px=3,
            maximum_radius_px=14,
        )
        reacquired = np.asarray(local.center, dtype=np.float64)
        # Reject Hough-only detections on grayscale/background texture.  A
        # real tube opening must contain a measurable red annulus.
        hsv_patch = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2HSV)
        px, py = np.round(predicted).astype(int)
        rr = max(4, min(14, int(round(0.45 * roi_radius_px))))
        yy, xx = np.ogrid[:hsv_patch.shape[0], :hsv_patch.shape[1]]
        disk = (xx - px) ** 2 + (yy - py) ** 2 <= rr**2
        hue = hsv_patch[..., 0]
        red_mask = (((hue <= 15) | (hue >= 165)) & (hsv_patch[..., 1] >= 100))
        red_fraction = float(np.mean(red_mask[disk])) if np.any(disk) else 0.0
        if float(np.linalg.norm(reacquired - predicted)) <= max(
            4.0, 0.45 * roi_radius_px
        ) and local.confidence >= 0.20 and red_fraction >= 0.08:
            current = 0.35 * current + 0.65 * reacquired
    except RuntimeError:
        # Non-red synthetic targets and partially occluded openings retain the
        # flow/dark-hole estimate above.
        pass
    delta = current - center
    position_error = float(np.linalg.norm(current - reference))
    if position_error > maximum_jump_px:
        if expected_center_px is not None:
            raise RuntimeError(
                "refined target center differs from rack prediction: "
                f"{position_error:.2f}/{maximum_jump_px:.2f}px"
            )
        raise RuntimeError(
            f"refined target center jumped {np.linalg.norm(delta):.2f} px"
        )
    return TargetTrack(current, delta, inlier_count)


