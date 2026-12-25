"""Convert measured rack and color-camera inputs to V4's metric contract."""

from copy import deepcopy

import numpy as np

from .geometry import RackGeometry


def _measured_marker(marker):
    """Validate a marker without changing its decoded corner order."""
    corners = np.asarray(marker["object_points_opencv_mm"], dtype=float)
    if corners.shape != (4, 3) or not np.isfinite(corners).all():
        raise ValueError("ArUco needs four finite corners in detector order")
    order = marker.get("opencv_order_physical_corner_names")
    physical = marker.get("corners_rack_frame_mm")
    if order is not None and physical is not None:
        if len(order) != 4 or set(order) != set(physical):
            raise ValueError("ArUco physical corner order is incomplete")
        if not np.allclose(corners, [physical[name] for name in order]):
            raise ValueError("ArUco detector and physical corner order disagree")
    size = float(marker["marker_size_mm"])
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if not np.isfinite(size) or size <= 0 or not np.allclose(edges, size):
        raise ValueError("ArUco corner edge lengths differ from marker_size_mm")
    return corners, order


def normalize_rack(data, *, box_id=None):
    """Accept native V4 data or the measured millimetre/ArUco rack format."""
    result = deepcopy(data)
    if "slots_m" not in data:
        if data.get("units") != "mm" or "aruco" not in data:
            raise ValueError("Expected V4 slots_m or measured mm/aruco geometry")
        if box_id is None:
            raise ValueError("Measured rack import requires --box 1 or --box 2")
        slots = data["slots"]
        names = [item["slot_id"] for item in slots]
        if len(names) != len(set(names)):
            raise ValueError("Measured rack contains duplicate slot identities")
        marker = data["aruco"]
        markers = [marker, *data.get("additional_aruco_markers", [])]
        tags, conventions = {}, {}
        for item in markers:
            key = str(item["marker_id"])
            if key in tags:
                raise ValueError("Measured rack contains duplicate marker IDs")
            if item["dictionary"] != marker["dictionary"]:
                raise ValueError("All rack markers must use the same dictionary")
            corners, order = _measured_marker(item)
            tags[key] = {"corners_m": (corners / 1000).tolist()}
            conventions[key] = {
                "opencv_order_physical_corner_names": order,
                "opencv_order_note": item.get("opencv_order_note"),
                "physically_attached_to_box_id": item.get("physically_attached_to_box_id"),
            }
        dimensions = data["rack"]
        result = {
            "rack_id": data["rack_id"],
            "box_id": box_id,
            "slots_m": {
                item["slot_id"]: (np.asarray(item["center_mm"], float) / 1000).tolist()
                for item in slots
            },
            "tags": tags,
            "primary_marker_id": int(marker["marker_id"]),
            "marker_dictionary": marker["dictionary"],
            "slot_clear_width_m": float(dimensions["slot_width_mm"]) / 1000,
            "slot_pitch_m": [
                float(dimensions["slot_pitch_x_mm"]) / 1000,
                float(dimensions["slot_pitch_y_mm"]) / 1000,
            ],
            "measurement_conventions": {
                "coordinate_frame": deepcopy(data["coordinate_frame"]),
                "opencv_order_physical_corner_names": marker.get("opencv_order_physical_corner_names"),
                "opencv_order_note": marker.get("opencv_order_note"),
                "markers": conventions,
            },
        }
        if "tube_mouth_height_mm" in dimensions:
            result["tube_mouth_height_m"] = float(dimensions["tube_mouth_height_mm"]) / 1000
    elif box_id is not None and int(data["box_id"]) != box_id:
        raise ValueError("--box disagrees with the rack's stored box_id")
    RackGeometry(result)
    return result


def normalize_camera(data, *, serial=None, image_size=None):
    """Validate color intrinsics, including the existing V3 export format."""
    camera = deepcopy(data)
    matrix = np.asarray(camera["matrix"], dtype=float)
    distortion = np.asarray(
        camera.get("distortion", camera.get("coefficients", np.zeros(5))),
        dtype=float,
    ).reshape(-1)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1])):
        raise ValueError("Invalid color camera matrix")
    if len(distortion) not in {4, 5, 8, 12, 14} or not np.isfinite(distortion).all():
        raise ValueError("Invalid OpenCV distortion coefficients")
    if camera.get("stream", "color") != "color":
        raise ValueError("Rack projection requires color-stream intrinsics")
    model = camera.get("distortion_model", "brown_conrady")
    if model not in {"none", "brown_conrady", "modified_brown_conrady"} and np.any(distortion):
        raise ValueError("Nonzero distortion model is not compatible with OpenCV projection")
    if serial is not None and str(camera.get("serial")) != str(serial):
        raise ValueError("Camera intrinsics serial does not match the wrist camera")
    if image_size is not None:
        size = (camera.get("width"), camera.get("height"))
        if size != tuple(image_size):
            raise ValueError("Camera intrinsics resolution does not match the image")
    camera["matrix"] = matrix.tolist()
    camera["distortion"] = distortion.tolist()
    return camera
