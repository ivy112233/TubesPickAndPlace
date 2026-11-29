"""Build close-view geometry and detect the selected slot's lower-edge midpoint."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..calibration.records import checked_reference, file_reference
from ..recording.storage import atomic_json
from .slot_boundary import BoundaryOptions
from .slot_global_sides import draw_global_sides, extract_global_side_intersections
from .slot_endpoint_sides import extract_endpoint_side, method2_side
from .slot_tracked_lower import extract_tracked_lower, lower_method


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
    centre = np.array(prior["rack_xyz_m"], float)
    pitch_row, pitch_col = rack["slot_pitch_m"]
    transform = np.array(projection["T_camera_rack"], float)
    points = np.array([centre + [row * pitch_row, col * pitch_col, 0]
                       for row, col in [(-2, -2), (-2, 2), (2, 2), (2, -2)]])
    points = points @ transform[:3, :3].T + transform[:3, 3]
    if np.any(points[:, 2] <= 0):
        raise ValueError("Rectification neighbourhood crosses camera plane")
    pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3),
                               np.array(camera["matrix"]), np.zeros(5))[0].reshape(4, 2)
    size = options.pitch_px * 4
    destination = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    homography = cv2.getPerspectiveTransform(pixels.astype(np.float32), destination)
    anchor = [size / 2, size / 2 + row_offset * options.pitch_px]
    return image, homography, anchor, rack["slot_clear_width_m"] / pitch_col, {
        "run": str(run), "box_id": 2, "slot": prior["slot"],
        "coarse_centre_pixel_uv": projection["pixel_uv"],
        "sources": {"image": file_reference(image_path), "frame": file_reference(frame_path),
                    "camera": file_reference(camera_path), "geometry": file_reference(geometry_path),
                    "projection": file_reference(projection_path), "prior": file_reference(prior_path)},
    }



def detect_target_boundary(run, output, *, row_offset=0., lower_anchor_uv=None):
    """Reuse paired arrival pixels; report candidates without commanding correction."""
    options = BoundaryOptions()
    lower_options = replace(options, maximum_fit_rms_px=2.0)
    image, homography, anchor, width, source = saved_inputs(Path(run), options, row_offset)
    if lower_anchor_uv is not None:
        raw = np.asarray(lower_anchor_uv, float)
        if raw.shape != (2,) or not np.isfinite(raw).all():
            raise ValueError("Invalid transferred lower-boundary search hint")
        projected = homography @ np.r_[raw, 1.]
        if abs(projected[2]) < 1e-9:
            raise ValueError("Lower boundary hint crosses rectification horizon")
        anchor = (projected[:2] / projected[2]).tolist()
    outer_side = method2_side(source["slot"])
    lower_name = lower_method(source["slot"])
    lower_override = (extract_tracked_lower(image, homography, anchor, width, source["slot"], lower_options)
                      if lower_name == "scheme2_tracked_column_endpoints" else None)
    def outer_side_override():
        return {outer_side: extract_endpoint_side(
            image, homography, anchor, width, source["slot"], options,
            excluded_rows=("K",) if lower_override is not None else ())}

    overrides = outer_side_override if outer_side else None
    result, stages = extract_global_side_intersections(
        image, homography, lower_anchor_rectified=anchor,
        clear_width_pitch=width, options=lower_options, side_overrides=overrides,
        lower_override=lower_override)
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
        "meaning": "Search near the transferred coarse prior; slot identity and physical edge remain unverified.",
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "boundary.json", result)
    overlay = draw_global_sides(image, result)
    hint = tuple(np.rint(source["coarse_centre_pixel_uv"]).astype(int))
    cv2.drawMarker(overlay, hint, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
    left_label = "M2" if outer_side == "left" else "M1"
    right_label = "M2" if outer_side == "right" else "M1"
    for y, text, color in (
        (40, f"LEFT {left_label}", (255, 255, 0)),
        (58, f"RIGHT {right_label}", (255, 0, 255)),
        (76, f"LOWER S{2 if lower_override is not None else 1}: blue; CLIPPED: yellow", (255, 160, 0)),
        (94, "CENTER: green +; PROJECTED SLOT: yellow X", (0, 255, 255)),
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
    return {key: result[key] for key in (
        "status", "slot", "midpoint_uv", "endpoints_uv", "rejection_reasons",
        "diagnostic_midpoint_uv", "servo_ready", "slot_identity_verified", "plane_verified",
        "lower_method", "side_methods")}
