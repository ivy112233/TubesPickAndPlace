"""Build close-view geometry and detect the selected slot's lower-edge midpoint."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from tube_sorting.common.recording.storage import atomic_json
from .slot_boundary import BoundaryOptions
from .slot_global_sides import draw_global_sides, extract_global_side_intersections
from .slot_endpoint_sides import extract_endpoint_side, method2_side
from .slot_tracked_lower import extract_tracked_lower, lower_method


TRACKING_HALF_PITCH = .25


def slot_plane_homography(centre, slot_pitch_m, transform, camera, pitch_px):
    """Map raw color pixels to a four-slot-wide grid plane around one slot."""
    pitch_row, pitch_col = slot_pitch_m
    points = np.array([np.asarray(centre) + [row * pitch_row, col * pitch_col, 0]
                       for row, col in [(-2, -2), (-2, 2), (2, 2), (2, -2)]])
    transform = np.asarray(transform)
    points = points @ transform[:3, :3].T + transform[:3, 3]
    if np.any(points[:, 2] <= 0):
        raise ValueError("Rectification neighbourhood crosses camera plane")
    pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), np.asarray(camera["matrix"], float),
                               np.asarray(camera["distortion"], float))[0].reshape(4, 2)
    size = pitch_px * 4
    destination = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    return cv2.getPerspectiveTransform(pixels.astype(np.float32), destination)


def saved_inputs(run, options, row_offset):
    view = run / "target_view" if (run / "target_view").is_dir() else run
    projection_path = view / "projection/projection.json"
    projection = json.loads(projection_path.read_text())
    prior_path = view / "projection/target_prior.json"
    prior = json.loads(prior_path.read_text())
    if (projection.get("kind") != "single_slot_current_projection"
            or projection.get("status") != "in_frame"
            or projection["box_id"] != 2 or prior["box_id"] != 2
            or projection["slot"] != prior["slot"] or prior["units"] != "metres"
            or projection["plane"] != "grid_upper_surface"):
        raise ValueError("Expected matching box-2 grid-surface prior and in-frame projection")
    frame_path = checked_reference(projection["frame"], projection_path.parent)
    frame = json.loads(frame_path.read_text())
    image_path = checked_reference(frame["image"], frame_path.parent)
    camera_path = checked_reference(frame["camera"], frame_path.parent)
    geometry_path = checked_reference(prior["sources"]["geometry"], prior_path.parent)
    camera = json.loads(camera_path.read_text())
    if np.any(camera["distortion"]):
        raise ValueError("Initial offline experiment requires zero-distortion color intrinsics")
    image = cv2.imread(str(image_path))
    if image is None or (image.shape[1], image.shape[0]) != (camera["width"], camera["height"]):
        raise ValueError("Unreadable image or resolution mismatch")
    rack = json.loads(geometry_path.read_text())["racks"]["2"]
    size = options.pitch_px * 4
    homography = slot_plane_homography(prior["rack_xyz_m"], rack["slot_pitch_m"],
                                      projection["T_camera_rack"], camera, options.pitch_px)
    anchor = [size / 2, size / 2 + row_offset * options.pitch_px]
    return image, homography, anchor, rack["slot_clear_width_m"] / rack["slot_pitch_m"][1], {
        "run": str(run), "box_id": 2, "slot": prior["slot"],
        "coarse_centre_pixel_uv": projection["pixel_uv"],
        "sources": {"image": file_reference(image_path), "frame": file_reference(frame_path),
                    "camera": file_reference(camera_path), "geometry": file_reference(geometry_path),
                    "projection": file_reference(projection_path), "prior": file_reference(prior_path)},
    }



def detect_target_boundary(run, output, *, row_offset=0., lower_anchor_uv=None,
                           previous_boundary=None, maximum_tracking_jump_px=None, expand_side_search=False,
                           endpoint_low_gradient_ratio=None):
    """Reuse paired arrival pixels; report candidates without commanding correction."""
    options = BoundaryOptions()
    lower_options = replace(options, maximum_fit_rms_px=2.0)
    image, homography, anchor, width, source = saved_inputs(Path(run), options, row_offset)
    tracking = None
    if previous_boundary is not None:
        if maximum_tracking_jump_px is None or not 0 < maximum_tracking_jump_px < np.inf:
            raise ValueError("A positive finite tracking jump limit is required")
        # Both rectifications describe the same rack plane, each from its
        # image's measured flange pose. Transfer the observed feature on that
        # plane, so a fixed error in the coarse slot centre is not reapplied.
        previous_homography = np.asarray(previous_boundary["image_to_rectified"], float)
        previous_uv = np.asarray(previous_boundary["midpoint_uv"], float)
        projected = previous_homography @ np.r_[previous_uv, 1.]
        raw = np.linalg.solve(homography, projected)
        if abs(raw[2]) < 1e-9:
            raise ValueError("Tracked lower boundary crosses the camera horizon")
        lower_anchor_uv = (raw[:2] / raw[2]).tolist()
        # Keep the search inside the previous row even when a neighbouring
        # divider has stronger gradients.
        lower_options = replace(lower_options, lower_search_half_pitch=TRACKING_HALF_PITCH)
        tracking = {"reference_uv": previous_uv.tolist(), "predicted_uv": lower_anchor_uv,
                    "maximum_jump_px": maximum_tracking_jump_px}
    if lower_anchor_uv is not None:
        raw = np.asarray(lower_anchor_uv, float)
        if raw.shape != (2,) or not np.isfinite(raw).all():
            raise ValueError("Invalid transferred lower-boundary search hint")
        projected = homography @ np.r_[raw, 1.]
        if abs(projected[2]) < 1e-9:
            raise ValueError("Lower boundary hint crosses rectification horizon")
        rectified = (projected[:2] / projected[2]).tolist()
        if tracking is None:
            anchor = rectified
        else:
            # Keep the slot's coarse column hint for the independent side fits.
            anchor[1] = rectified[1]
    tracking_band_px = options.pitch_px * TRACKING_HALF_PITCH
    outer_side = method2_side(source["slot"])
    lower_name = lower_method(source["slot"])
    lower_override = (extract_tracked_lower(
        image, homography, anchor, width, source["slot"], lower_options,
        endpoint_band_px=tracking_band_px if tracking is not None else None,
        previous_divider_lines=previous_boundary.get("divider_lines") if tracking is not None else None)
                      if lower_name == "scheme2_tracked_column_endpoints" else None)
    def outer_side_override():
        return {outer_side: extract_endpoint_side(
            image, homography, anchor, width, source["slot"], options,
            excluded_rows=("K",) if lower_override is not None else (),
            low_gradient_ratio=endpoint_low_gradient_ratio)}

    overrides = outer_side_override if outer_side else None
    result, stages = extract_global_side_intersections(
        image, homography, lower_anchor_rectified=anchor,
        clear_width_pitch=width, options=lower_options, side_overrides=overrides,
        lower_override=lower_override, expand_side_search=expand_side_search)
    if tracking is not None:
        midpoint = result["diagnostic_midpoint_uv"]
        if midpoint is not None:
            row_error = abs(np.mean(result["intersections_rectified"], axis=0)[1] - anchor[1])
            jump = float(np.linalg.norm(np.asarray(midpoint) - lower_anchor_uv))
            tracking.update(jump_px=jump, row_error_rectified_px=float(row_error))
            if row_error > tracking_band_px or jump > maximum_tracking_jump_px:
                result["rejection_reasons"].append("lower_edge_outside_tracking_window")
                result.update(status="rejected", midpoint_uv=None, endpoints_uv=None)
        result["tracking"] = tracking
    result["lower_method"] = lower_name
    result["lower_detection"] = lower_override
    result["detection_dependencies"] = {
        "lower": "tracked internal divider endpoints" if lower_override is not None else "local horizontal gradient",
        "outer_side": ("row-divider endpoints; row K excluded" if lower_override is not None else
                       "row-divider endpoints") if outer_side else None,
        "final": "intersect independent lower/side fits, then midpoint in rectified plane",
    }
    result["side_methods"] = {name: ("method2_row_endpoints" if name == outer_side
                                     else "method1_vertical_ridges") for name in ("left", "right")}
    result.update(source)
    result.update(kind="slot_approach_lower_boundary", motion_commands_sent=False)
    result["selection_prior"] = {
        "row_offset_from_coarse_centre_pitch": row_offset,
        "transferred_lower_anchor_uv": lower_anchor_uv,
        "meaning": ("Search near the previous accepted edge projected into the current frame."
                    if tracking is not None else
                    "Search near the coarse prior; slot identity and physical edge remain unverified."),
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "boundary.json", result)
    overlay = draw_global_sides(image, result)
    hint = tuple(np.rint(source["coarse_centre_pixel_uv"]).astype(int))
    cv2.drawMarker(overlay, hint, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
    if tracking is not None:
        predicted = tuple(np.rint(tracking["predicted_uv"]).astype(int))
        cv2.drawMarker(overlay, predicted, (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
    left_label = "M2" if outer_side == "left" else "M1"
    right_label = "M2" if outer_side == "right" else "M1"
    for y, text, color in (
        (40, f"LEFT {left_label}", (255, 255, 0)),
        (58, f"RIGHT {right_label}", (255, 0, 255)),
        (76, f"LOWER S{2 if lower_override is not None else 1}: blue; CLIPPED: yellow", (255, 160, 0)),
        (94, "CENTER: green +; PROJECTED SLOT: yellow X" + ("; TRACK: white +" if tracking else ""),
         (0, 255, 255)),
    ):
        cv2.putText(overlay, text, (7, y), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
    for name, pixels in (
        ("overlay.png", overlay),
        ("support_points.png", draw_global_sides(image, result, show_support=True, show_lines=False)),
        ("rectified.png", stages["global_rgb"]),
        ("processed_signal.png", stages["global_signal"]),
    ):
        if not cv2.imwrite(str(output / name), pixels):
            raise OSError(f"Could not save {name}")
    summary = {key: result[key] for key in (
        "status", "slot", "midpoint_uv", "endpoints_uv", "rejection_reasons",
        "diagnostic_midpoint_uv", "servo_ready", "slot_identity_verified", "plane_verified",
        "lower_method", "side_methods", "image_to_rectified")}
    if tracking is not None:
        summary["tracking"] = tracking
    if lower_override is not None and result["status"] == "candidate":
        summary["divider_lines"] = {
            column["divider"]: {key: column["line"][key] for key in ("intercept", "slope", "origin")}
            for column in lower_override["columns"] if "selected_endpoint" in column
        }
    return summary
