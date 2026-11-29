"""Original ring-only pyramidal LK, promoted unchanged from the offline experiment."""

import time

import cv2
import numpy as np

from .inner_rim import InnerRimCenter
from .rim_detection import _ellipse_point_residuals


def ring_points(image, measurement, band_px=1.6):
    """Select actual image corners only in a thin band about the detected rim."""
    center = np.asarray(measurement["center_px"], float)
    axes = np.asarray(measurement["ellipse_axes_px"], float)
    ellipse = (tuple(center), tuple(axes), float(measurement["ellipse_angle_deg"]))
    radius = int(np.ceil(max(axes) / 2 + band_px + 2))
    x0, y0 = np.maximum(0, np.floor(center - radius).astype(int))
    x1, y1 = np.minimum(image.shape[1::-1], np.ceil(center + radius + 1).astype(int))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    positions = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    residuals, _ = _ellipse_point_residuals(positions, ellipse)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = (residuals.reshape(yy.shape) <= band_px).astype(np.uint8) * 255
    points = cv2.goodFeaturesToTrack(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), maxCorners=50,
        qualityLevel=.01, minDistance=2, mask=mask, blockSize=3,
    )
    return np.empty((0, 1, 2), np.float32) if points is None else points


def compact(data):
    return {key: data[key] for key in (
        "center_px", "ellipse_axes_px", "ellipse_angle_deg", "arc_coverage_deg",
        "edge_support_fraction", "lip_support_fraction", "confidence",
        "detection_elapsed_s") if key in data}


class _RingSeed:
    def __init__(self, options, *, window=21, levels=3):
        self.options = dict(options)
        self.detector = InnerRimCenter(options)
        self.window, self.levels = window, levels
        self.previous = self.points = self.measurement = None
        self.scale_px = None

    def seed(self, frame, measurement, scale_px):
        self.previous = frame
        self.measurement = measurement
        self.scale_px = float(scale_px)
        self.points = ring_points(frame.color, measurement, self.options["inlier_threshold_px"])
        if len(self.points) < 4:
            raise RuntimeError(f"Only {len(self.points)} ring features at initialization; need 4")


class FlowOnlyLK(_RingSeed):
    """No detector calls, corner refresh, point replenishment or resets in advance."""

    method = "lk"

    def __init__(self, options, *, window=21, levels=3, prediction=False, transform="similarity"):
        super().__init__(options, window=window, levels=levels)
        if transform not in ("similarity", "affine"):
            raise ValueError("Unknown point transformation")
        self.prediction = prediction
        self.transform = transform

    def seed(self, frame, measurement, scale_px):
        super().seed(frame, measurement, scale_px)
        self.velocity = None

    def advance(self, frame):
        if frame.captured_at <= self.previous.captured_at:
            raise ValueError("Capture time must increase")
        start = time.perf_counter()
        before = cv2.cvtColor(self.previous.color, cv2.COLOR_BGR2GRAY)
        after = cv2.cvtColor(frame.color, cv2.COLOR_BGR2GRAY)
        source = self.points.reshape(-1, 2)
        dt = frame.captured_at-self.previous.captured_at
        use_prediction = False
        if self.method == "lk":
            params = dict(winSize=(self.window, self.window), maxLevel=self.levels,
                          criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01))
            velocity = getattr(self, "velocity", None)
            use_prediction = getattr(self, "prediction", False) and velocity is not None
            initial = (source+velocity*dt).astype(np.float32).reshape(-1, 1, 2) if use_prediction else None
            if use_prediction:
                params["flags"] = cv2.OPTFLOW_USE_INITIAL_FLOW
            moved, status, errors = cv2.calcOpticalFlowPyrLK(before, after, self.points, initial, **params)
            if moved is None or status is None:
                raise RuntimeError("No forward LK result")
            reverse_initial = (moved.reshape(-1, 2)-velocity*dt).astype(np.float32).reshape(-1, 1, 2) if use_prediction else None
            back, bs, be = cv2.calcOpticalFlowPyrLK(after, before, moved, reverse_initial, **params)
            if back is None or bs is None:
                raise RuntimeError("No backward LK result")
            destination, returned = moved.reshape(-1, 2), back.reshape(-1, 2)
            valid = (status.ravel().astype(bool) & bs.ravel().astype(bool)
                     & (errors.ravel() <= 40) & (be.ravel() <= 40))
        fb = np.linalg.norm(returned-source, axis=1)
        height, width = after.shape
        valid &= ((fb <= 1.5) & np.isfinite(destination).all(axis=1)
                  & (destination[:, 0] >= 0) & (destination[:, 0] < width-1)
                  & (destination[:, 1] >= 0) & (destination[:, 1] < height-1))
        flow_ms = 1000*(time.perf_counter()-start)
        result = {"flow_ms": flow_ms, f"{self.method}_ms": flow_ms,
                  "initial_points": len(source), "fb_points": int(valid.sum()),
                  "fb_median_px": float(np.median(fb[valid])) if valid.any() else None,
                  "flow_only": True, "center_source": "flow_prediction", "detector_called": False,
                  "prediction_used": use_prediction}
        result["point_quality"] = {"source_px": source, "destination_px": destination,
                                   "fb_error_px": fb, "valid": valid}

        def reject(message):
            return {**result, "accepted": False, "error": message,
                    "total_ms": 1000*(time.perf_counter()-start)}

        if valid.sum() < 4:
            return reject(f"{self.method.upper()} retained {valid.sum()}/{len(source)} original points; need 4")
        cv2.setRNGSeed(0)
        model = getattr(self, "transform", "similarity")
        estimate = cv2.estimateAffine2D if model == "affine" else cv2.estimateAffinePartial2D
        affine, inliers = estimate(
            source[valid], destination[valid], method=cv2.RANSAC,
            ransacReprojThreshold=2.5, maxIters=1000, confidence=.99, refineIters=10)
        if affine is None or inliers is None or inliers.sum() < 4:
            return reject("Fewer than 4 affine-consistent original points")
        determinant = np.linalg.det(affine[:, :2])
        if model == "affine" and determinant <= 0:
            return reject("Nonpositive affine determinant")
        scale = (float(np.sqrt(determinant)) if model == "affine" else
                 float(np.hypot(affine[0, 0], affine[1, 0])))
        center = affine @ np.r_[self.measurement["center_px"], 1.]
        if not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
            return reject("Invalid flow transform")
        if not (0 <= center[0] < width and 0 <= center[1] < height):
            return reject("Flow center left the original image")
        kept = inliers.ravel().astype(bool)
        result.update(prediction_px=center, center_px=center, flow_scale=scale,
                      point_transform=affine,
                      inlier_points=int(inliers.sum()), scale_px=self.scale_px*scale,
                      from_points_px=source[valid][kept], to_points_px=destination[valid][kept])
        # Propagate the ellipse for visualization only; never measure/refit it.
        if model == "affine":
            theta = np.deg2rad(self.measurement["ellipse_angle_deg"])
            rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            shape = rotation @ np.diag((np.asarray(self.measurement["ellipse_axes_px"])/2)**2) @ rotation.T
            shape = affine[:, :2] @ shape @ affine[:, :2].T
            values, vectors = np.linalg.eigh(shape)
            if values.min() <= 0:
                return reject("Degenerate propagated ellipse")
            axes = 2*np.sqrt(values)
            angle = float(np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0])))
        else:
            axes = np.asarray(self.measurement["ellipse_axes_px"])*scale
            angle = self.measurement["ellipse_angle_deg"]+np.degrees(np.arctan2(affine[1, 0], affine[0, 0]))
        self.measurement = {**self.measurement, "center_px": center,
                            "ellipse_axes_px": axes, "ellipse_angle_deg": angle}
        self.previous = frame
        self.points = destination[valid][kept].astype(np.float32).reshape(-1, 1, 2)
        self.velocity = ((destination-source)/dt)[valid][kept]
        self.scale_px *= scale
        return {**result, "accepted": True, "next_points": len(self.points),
                "flow_ellipse": {key: self.measurement[key] for key in
                                 ("center_px", "ellipse_axes_px", "ellipse_angle_deg")},
                "total_ms": 1000*(time.perf_counter()-start)}
