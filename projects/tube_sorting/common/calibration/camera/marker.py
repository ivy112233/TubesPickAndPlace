"""Metric ArUco pose with explicit planar ambiguity and installation mapping."""

import cv2
import numpy as np

from .transforms import inverse, pose_distance, rigid, transform_points
from tube_sorting.common.vision.observation.inputs import normalize_camera
from tube_sorting.common.vision.observation.service import ArucoLocator


def square_points(side_length_m):
    """OpenCV IPPE_SQUARE order: TL, TR, BR, BL in decoded marker axes."""
    side = float(side_length_m)
    if not np.isfinite(side) or not 0 < side < 1:
        raise ValueError("Marker black-square side must be in metres, between 0 and 1")
    h = side / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def rack_marker(rack, marker_id=4):
    """Recover T_rack_marker from the measured, decoded four-corner order."""
    corners = np.asarray(rack["tags"][str(marker_id)]["corners_m"], float)
    if corners.shape != (4, 3) or not np.isfinite(corners).all():
        raise ValueError("Marker geometry requires four finite measured corners")
    side = float(np.linalg.norm(corners[1] - corners[0]))
    canonical = square_points(side)
    x_axis = (corners[1] - corners[0]) / side
    y_axis = (corners[0] - corners[3]) / side
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((x_axis, y_axis, np.cross(x_axis, y_axis)))
    transform[:3, 3] = corners.mean(axis=0)
    rigid(transform)
    if not np.allclose(transform_points(transform, canonical), corners, atol=1e-7):
        raise ValueError("Measured ArUco corners do not form an ordered square")
    return {"dictionary": rack["marker_dictionary"], "id": int(marker_id),
            "side_length_m": side}, transform


def solve_marker_pose(corners, camera, target, *, max_reprojection_px=1.0):
    """Estimate T_camera_marker; reject materially different near-tied poses."""
    camera = normalize_camera(camera)
    corners = np.asarray(corners, dtype=float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("ArUco corners must be four finite decoded image points")
    if abs(cv2.contourArea(corners.astype(np.float32))) < 100:
        raise ValueError("ArUco is too small for a useful metric pose")
    obj = square_points(target["side_length_m"])
    matrix, distortion = np.asarray(camera["matrix"]), np.asarray(camera["distortion"])
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        obj, corners, matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    candidates = []
    if ok:
        for rvec, tvec in zip(rotations, translations):
            transform = np.eye(4)
            transform[:3, :3] = cv2.Rodrigues(rvec)[0]
            transform[:3, 3] = tvec.ravel()
            if not np.isfinite(transform).all():
                continue
            if np.any(transform_points(transform, obj)[:, 2] <= 0):
                continue
            # Printed front-face +Z must point towards the camera.
            if np.dot(transform[:3, 2], transform[:3, 3]) >= 0:
                continue
            projected = cv2.projectPoints(obj, rvec, tvec, matrix, distortion)[0].reshape(4, 2)
            error = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=1))))
            candidates.append((error, transform))
    candidates.sort(key=lambda value: value[0])
    if not candidates or candidates[0][0] > max_reprojection_px:
        raise ValueError("ArUco PnP failed or reprojection RMS exceeds 1 px")
    if len(candidates) > 1:
        position, angle = pose_distance(candidates[0][1], candidates[1][1])
        if candidates[1][0] - candidates[0][0] < .1 and (position > .005 or angle > np.deg2rad(5)):
            raise ValueError("Ambiguous planar ArUco pose; capture a more oblique view")
    return {
        "target": target, "T_camera_marker": candidates[0][1].tolist(),
        "corners_px": corners.tolist(), "reprojection_rms_px": candidates[0][0],
        "candidate_errors_px": [value[0] for value in candidates],
    }


def detect_marker_corners(image, target, *, roi=None):
    """Select exactly one configured ID; never use enumeration order."""
    locator = ArucoLocator(target["dictionary"])
    if roi is not None:
        # Central ID4 at observation 2 has only ~5 px of white margin.
        # Keep subpixel refinement inside it, away from the dark mounting plate.
        locator.parameters.cornerRefinementWinSize = 3
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners, ids, _ = cv2.aruco.ArucoDetector(
            locator.dictionary, locator.parameters,
        ).detectMarkers(image)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(
            image, locator.dictionary, parameters=locator.parameters,
        )
    indices = [] if ids is None else np.flatnonzero(ids.ravel() == target["id"])
    if roi is not None:
        x, y, width, height = roi
        if min(x, y) < 0 or min(width, height) <= 0 or x + width > image.shape[1] or y + height > image.shape[0]:
            raise ValueError("Central marker ROI must lie inside the original image")
        indices = [i for i in indices if np.all(corners[i] >= (x, y))
                   and np.all(corners[i] < (x + width, y + height))]
    if len(indices) != 1:
        raise ValueError(f"Expected exactly one complete ArUco ID {target['id']} in the selected image region")
    return corners[indices[0]].reshape(4, 2)


def detect_marker(image, camera, target):
    normalize_camera(camera, image_size=(image.shape[1], image.shape[0]))
    return solve_marker_pose(detect_marker_corners(image, target), camera, target)


def draw_marker_axes(image, camera, marker):
    """Return an overlay; preserve the original RGB used for calibration."""
    overlay = image.copy()
    if marker is None:
        return overlay
    transform = rigid(marker["T_camera_marker"])
    cv2.polylines(overlay, [np.rint(marker["corners_px"]).astype(np.int32)],
                  True, (0, 255, 255), 2)
    cv2.drawFrameAxes(
        overlay, np.asarray(camera["matrix"], float),
        np.asarray(camera["distortion"], float),
        cv2.Rodrigues(transform[:3, :3])[0], transform[:3, 3],
        marker["target"]["side_length_m"] * .6, 2,
    )
    return overlay


def camera_rack(marker_pose, rack):
    target, rack_from_marker = rack_marker(rack, marker_pose["target"]["id"])
    actual = marker_pose["target"]
    if (actual["dictionary"] != target["dictionary"]
            or not np.isclose(actual["side_length_m"], target["side_length_m"], atol=1e-8)):
        raise ValueError("Observed marker identity/size differs from measured rack")
    return rigid(marker_pose["T_camera_marker"]) @ inverse(rack_from_marker)
