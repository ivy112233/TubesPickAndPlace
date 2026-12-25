"""Classical pale mouth-center measurement in original color-image pixels."""

import cv2
import numpy as np

from .rim_detection import detect_identity_bounded_ransac_ellipse
from tube_sorting.common.workflow.errors import TaskError
from tube_sorting.common.workflow.types import TubeCenter, finite_vector


def validate_options(options):
    """Reject invalid geometry or detector gates before any hardware startup."""
    for key in ("roi_pitch_fraction", "identity_radius_pitch_fraction",
                "minimum_radius_pitch_fraction", "maximum_radius_pitch_fraction",
                "inlier_threshold_px"):
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"detector.{key} must be finite and positive")
    if not (0 < options["identity_radius_pitch_fraction"] < .5
            and 0 < options["minimum_radius_pitch_fraction"]
            < options["maximum_radius_pitch_fraction"] <= .5):
        raise ValueError("Detector size/identity gates must stay within one slot")
    for key, minimum in (("roi_min_px", 18), ("roi_max_px", 18),
                         ("ransac_iterations", 20), ("minimum_inliers", 5),
                         ("save_every_frames", 1)):
        if type(options[key]) is not int or options[key] < minimum:
            raise ValueError(f"Invalid integer detector.{key}")
    if options["roi_min_px"] > options["roi_max_px"]:
        raise ValueError("Detector minimum ROI exceeds maximum")
    for key, low, high in (("minimum_arc_coverage_deg", 90, 360),
                           ("minimum_axis_ratio", .2, 1),
                           ("minimum_confidence", 0, 1),
                           ("minimum_red_support", 0, 1),
                           ("minimum_red_quadrant_support", 0, 1),
                           ("pale_neutral_ratio", 0, 1),
                           ("pale_minimum_value", 0, 255)):
        if not np.isfinite(options[key]) or not low <= options[key] <= high:
            raise ValueError(f"Invalid detector.{key}")


def red_support(image, center, axes, angle, *, hsv=None):
    """Look for red lip outside the pale ellipse in all four angular quadrants."""
    if hsv is None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    local = np.c_[np.cos(theta), np.sin(theta)][:, None, :] * axes
    local = local * np.linspace(1.05, 1.60, 9)[None, :, None]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.rint(local @ rotation.T + center).astype(int)
    inside = ((points[..., 0] >= 0) & (points[..., 0] < image.shape[1])
              & (points[..., 1] >= 0) & (points[..., 1] < image.shape[0]))
    pixels = hsv[np.clip(points[..., 1], 0, image.shape[0] - 1),
                 np.clip(points[..., 0], 0, image.shape[1] - 1)]
    red = (((pixels[..., 0] <= 12) | (pixels[..., 0] >= 168))
           & (pixels[..., 1] >= 80) & (pixels[..., 2] >= 40) & inside)
    rays = np.any(red[:, :-1] & red[:, 1:], axis=1)
    return float(rays.mean()), min(float(part.mean()) for part in np.array_split(rays, 4))


class RimCenter:
    """Use tracking only as a search prior, never as a measured-center fallback."""

    def __init__(self, options):
        validate_options(options)
        self.options = dict(options)
        self.last_diagnostics = None

    def estimate(self, frame, hint, pitch_px):
        """Fit pale rim edges; pitch and ROI grow with the TAPIR scale."""
        hint = finite_vector(hint, 2, "mouth hint")
        if not np.isfinite(pitch_px) or pitch_px < 4:
            raise TaskError("recognition", "rim_scale_invalid", "Invalid mouth-plane pitch")
        o = self.options
        identity = pitch_px * o["identity_radius_pitch_fraction"]
        minimum = max(2., pitch_px * o["minimum_radius_pitch_fraction"])
        maximum = pitch_px * o["maximum_radius_pitch_fraction"]
        # Include a complete rim even when the tracking prior is off-centre.
        side = max(o["roi_min_px"], pitch_px * o["roi_pitch_fraction"],
                   2 * (maximum + identity + 2))
        if side > o["roi_max_px"]:
            raise TaskError("recognition", "rim_roi_budget", "Complete mouth exceeds configured ROI budget")
        radius = int(np.ceil(side / 2))
        height, width = frame.color.shape[:2]
        roi = [max(0, int(round(hint[0])) - radius),
               max(0, int(round(hint[1])) - radius),
               min(width, int(round(hint[0])) + radius + 1),
               min(height, int(round(hint[1])) + radius + 1)]
        diagnostics = {"roi": roi, "hint_px": hint, "pitch_px": pitch_px,
                       "center_semantics": "pale_mouth_rim_ellipse"}
        self.last_diagnostics = (frame, diagnostics)
        try:
            found = detect_identity_bounded_ransac_ellipse(
                frame.color, hint, radius, identity, minimum, maximum,
                diagnostics=diagnostics,
                **{key: o[key] for key in (
                    "pale_minimum_value", "pale_neutral_ratio", "ransac_iterations",
                    "inlier_threshold_px", "minimum_inliers", "minimum_arc_coverage_deg",
                    "minimum_axis_ratio", "minimum_confidence")})
            center = np.asarray(found.center)
            axes = np.asarray(found.ellipse_axes_px) / 2
            angle = np.deg2rad(found.ellipse_angle_deg)
            if max(axes) > maximum:
                raise RuntimeError("Refined mouth exceeds the configured size gate")
            support, weakest = red_support(frame.color, center, axes, angle)
            diagnostics.update(lip_support_fraction=support, lip_weakest_quadrant=weakest)
            if support < o["minimum_red_support"] or weakest < o["minimum_red_quadrant_support"]:
                raise RuntimeError("Pale ellipse lacks surrounding red mouth support")
            extent = np.sqrt([(axes[0] * np.cos(angle)) ** 2 + (axes[1] * np.sin(angle)) ** 2,
                              (axes[0] * np.sin(angle)) ** 2 + (axes[1] * np.cos(angle)) ** 2])
            x0, y0, x1, y1 = found.diagnostics["roi"]
            if (np.any(center - extent < [x0 + 1, y0 + 1])
                    or np.any(center + extent > [x1 - 2, y1 - 2])):
                raise RuntimeError("Fitted mouth is clipped by the ROI or image")
            diagnostics.update(found.diagnostics)
            diagnostics.update(center_px=center, ellipse_axes_px=found.ellipse_axes_px,
                               ellipse_angle_deg=found.ellipse_angle_deg,
                               arc_coverage_deg=found.arc_coverage_deg,
                               inlier_fraction=found.inlier_fraction,
                               confidence=found.confidence)
            self.last_diagnostics = (frame, diagnostics)
            return TubeCenter(center, max(1.01, min(.3 * pitch_px, found.radius_px)),
                              frame.number, frame.captured_at, "pale_rim_ransac",
                              found.confidence, diagnostics)
        except (RuntimeError, cv2.error) as error:
            diagnostics["error"] = str(error)
            raise TaskError("recognition", "mouth_rim_missing", str(error),
                            frame_number=frame.number, roi=roi) from error


def draw_measurement(frame, diagnostics, setpoint=None):
    """Render only coordinates belonging to this exact source frame."""
    image = frame.color.copy()
    if diagnostics.get("tracking", {}).get("backend") == "periodic_lk":
        axes = diagnostics.get("ellipse_axes_px")
        if axes is not None:
            cv2.ellipse(image, (tuple(diagnostics["center_px"]), tuple(axes), diagnostics["ellipse_angle_deg"]), (255, 255, 0), 1)
        for point in diagnostics.get("points_px", []):
            cv2.circle(image, tuple(np.rint(point).astype(int)), 2, (0, 255, 255), -1)
        cv2.drawMarker(image, tuple(np.rint(diagnostics["center_px"]).astype(int)), (255, 255, 0), cv2.MARKER_CROSS, 14, 1)
        if setpoint is not None:
            cv2.drawMarker(image, tuple(np.rint(setpoint).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 14, 1)
        cv2.rectangle(image, (0, 0), (image.shape[1], 45), (18, 18, 18), -1)
        cv2.putText(image, f'LK + periodic rim | HW {frame.number} | points={len(diagnostics.get("points_px", []))}',
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 0), 1)
        cv2.putText(image, f'age={diagnostics.get("output_age_ms", 0):.1f}ms | cyan: flow / yellow: points',
                    (8, 37), cv2.FONT_HERSHEY_SIMPLEX, .45, (230, 230, 230), 1)
        return image
    if diagnostics.get("center_semantics") == "geometric_projection":
        pixel = diagnostics.get("projected_px")
        status = diagnostics["projection_status"]
        if status == "in_frame":
            point = tuple(np.rint(pixel).astype(int))
            cv2.drawMarker(image, point, (255, 255, 0), cv2.MARKER_CROSS, 26, 2)
            cv2.circle(image, point, 9, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.rectangle(image, (0, 0), (image.shape[1]-1, 47), (15, 15, 15), -1)
        cv2.putText(image, f"BOX1 {diagnostics['slot']} | MOUTH rack Z=15mm | {status}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 0), 1, cv2.LINE_AA)
        label = "Projected=(%.1f, %.1f)" % tuple(pixel) if pixel is not None else "Behind camera"
        cv2.putText(image, label + " | measured flange pose", (8, 39),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 0), 1, cv2.LINE_AA)
        return image
    tracking_label = ("V1.6 FLOW" if diagnostics.get("tracking", {}).get("backend") == "v1_6_optical_flow"
                      else "TAPIR")
    mouth_seed = diagnostics.get("center_semantics") == "mouth_projection_seed"
    prediction_only = diagnostics.get("center_semantics") in {"tapir_prediction", "slot_projection_seed", "mouth_projection_seed"}
    if "roi" in diagnostics:
        x0, y0, x1, y1 = diagnostics["roi"]
        cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), (255, 180, 0), 1)
    if "hint_px" in diagnostics:
        hint = tuple(np.rint(diagnostics["hint_px"]).astype(int))
        cv2.drawMarker(image, hint, (0, 255, 255), cv2.MARKER_DIAMOND, 20, 1)
        if prediction_only:
            cv2.drawMarker(image, hint, (0, 255, 255), cv2.MARKER_CROSS, 26, 2)
            cv2.putText(image, tracking_label if "tracking" in diagnostics else "TOP SEED" if mouth_seed else "SEED",
                        (max(0, hint[0]-18), max(58, hint[1]-17)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1, cv2.LINE_AA)
    if "center_px" in diagnostics:
        center = tuple(np.rint(diagnostics["center_px"]).astype(int))
        ellipse = (tuple(map(float, diagnostics["center_px"])),
                   tuple(map(float, diagnostics["ellipse_axes_px"])),
                   float(diagnostics["ellipse_angle_deg"]))
        inner = diagnostics.get("center_semantics") == "inner_mouth_rim_ellipse"
        cv2.ellipse(image, ellipse, (255, 255, 0) if inner else (255, 0, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(image, center, (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
        cv2.circle(image, center, 4, (0, 255, 0), 1, cv2.LINE_AA)
        label = ("INNER RIM" if inner else "AMS RESEED"
                 if diagnostics.get("center_semantics") == "ams_contour_reseed" else "RIM")
        cv2.putText(image, label, (max(0, center[0]-12), max(58, center[1]-15)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1, cv2.LINE_AA)
    if setpoint is not None and not prediction_only:
        cv2.drawMarker(image, tuple(np.rint(setpoint).astype(int)),
                       (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 1)
    cv2.rectangle(image, (0, 0), (image.shape[1]-1, 47), (15, 15, 15), -1)
    measured = diagnostics.get("center_px")
    predicted = diagnostics.get("hint_px")
    rim_text = ("RIM measured=(%.1f, %.1f)" % tuple(measured)
                if measured is not None else "RIM: no valid measurement")
    if prediction_only:
        rim_text = f"{tracking_label} tracking only" if "tracking" in diagnostics else "Projected tracking seed"
        if mouth_seed:
            ids = diagnostics.get("seed_pose_marker_ids")
            pose_label = " ID4+ID3" if ids is not None and set(ids) == {4, 3} else ""
            rim_text = f"TUBE TOP seed{pose_label} | rack Z=15mm"
    cv2.putText(image, f"frame={frame.number}  {rim_text}", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255) if prediction_only else (0, 255, 0), 1, cv2.LINE_AA)
    if predicted is not None:
        label = f"{tracking_label} predicted" if "tracking" in diagnostics else "ROI hint"
        if diagnostics.get("tracking", {}).get("backend") == "disabled_after_rim_handoff":
            label = "Previous rim ROI hint"
        if mouth_seed:
            label = "Tube top projected"
        cv2.putText(image, label + "=(%.1f, %.1f)" % tuple(predicted), (8, 39),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255), 1, cv2.LINE_AA)
    if diagnostics.get("center_semantics") in {"tapir_failure", "tapir_occluded"}:
        cv2.rectangle(image, (0, 0), (image.shape[1]-1, 47), (15, 15, 15), -1)
        state = "OCCLUDED / jaw recovery" if diagnostics["center_semantics"] == "tapir_occluded" else "FAILED"
        cv2.putText(image, f"frame={frame.number} {tracking_label} {state}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(image, str(diagnostics.get("error", ""))[:95], (8, 39),
                    cv2.FONT_HERSHEY_SIMPLEX, .36, (0, 0, 255), 1, cv2.LINE_AA)
    from .query_overlay import draw_queries
    return draw_queries(image, frame.color, diagnostics)
