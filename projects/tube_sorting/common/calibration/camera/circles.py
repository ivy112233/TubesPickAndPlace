"""The independent 4 x 11 asymmetric circle board used for hand-eye capture."""

import cv2
import numpy as np

from .transforms import pose_distance, rigid, transform_points
from tube_sorting.common.vision.observation.inputs import normalize_camera


def validate_target(target):
    """Require the supplied odd-row staggered grid and explicit metric dimensions."""
    if (target.get("type") != "asymmetric_circles"
            or target.get("columns") != 4 or target.get("rows") != 11):
        raise ValueError("Hand-eye target must be a 4 x 11 asymmetric circle grid")
    dimensions = np.asarray([target[key] for key in (
        "row_spacing_m", "column_spacing_m", "row_offset_m", "circle_diameter_m",
    )], float)
    if not np.isfinite(dimensions).all() or np.any(dimensions <= 0) or np.any(dimensions >= 1):
        raise ValueError("Circle-board dimensions must be positive lengths in metres")
    pitch, column, offset, diameter = dimensions
    if not np.isclose(column, 2 * pitch) or not np.isclose(offset, pitch):
        raise ValueError("Asymmetric grid requires column spacing = 2 * row spacing and offset = row spacing")
    if diameter >= np.sqrt(2) * pitch:
        raise ValueError("Circle diameter must be smaller than nearest-centre spacing")
    size = np.asarray(target.get("board_size_m"), float)
    if (size.shape != (2,) or not np.isfinite(size).all()
            or np.any(size >= 1) or np.any(size <= [3 * column + offset + diameter, 10 * pitch + diameter])):
        raise ValueError("Board size must contain the full 4 x 11 grid, in metres")
    return target


def object_points(target):
    """Point 0 is the canonical first centre; +X along a row, +Y to next row.

    OpenCV's asymmetric ordering is (2*c + r%2, r). On the supplied portrait
    photo point 0 is the bottom-right circle, +X points left and +Y points up.
    Never re-sort points by image x/y: rotating the camera must keep identities.
    """
    validate_target(target)
    return np.array([[column * target["column_spacing_m"] + (row % 2) * target["row_offset_m"],
                      row * target["row_spacing_m"], 0.]
                     for row in range(target["rows"]) for column in range(target["columns"])])


def _blob_detector(image_size):
    parameters = cv2.SimpleBlobDetector_Params()
    parameters.filterByColor, parameters.blobColor = True, 0
    parameters.filterByArea = True
    parameters.minArea, parameters.maxArea = 12., float(image_size * .03)
    parameters.filterByCircularity, parameters.minCircularity = True, .5
    parameters.filterByConvexity, parameters.minConvexity = True, .8
    parameters.filterByInertia, parameters.minInertiaRatio = True, .2
    return cv2.SimpleBlobDetector_create(parameters)


def _white_board_regions(image, gray):
    """Propose bright neutral quadrilaterals; circle geometry still decides validity.

    Red/yellow rack grids can look like circles after grayscale conversion.
    Color is used only to propose the board outline, never to alter its dots.
    """
    _, white = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if image.ndim == 3:
        saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        white[saturation > 90] = 0
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if not max(1000., gray.size * .02) < cv2.contourArea(contour) < gray.size * .95:
            continue
        outline = cv2.approxPolyDP(contour, .02 * cv2.arcLength(contour, True), True)
        if len(outline) == 4 and cv2.isContourConvex(outline):
            regions.append(outline)
        if len(regions) == 3:
            break
    return regions


def _ordered_grid(gray, target, detector, *, clustering=True):
    flags = cv2.CALIB_CB_ASYMMETRIC_GRID
    if clustering:
        flags |= cv2.CALIB_CB_CLUSTERING
    found, centres = cv2.findCirclesGrid(
        gray, (target["columns"], target["rows"]), flags=flags, blobDetector=detector,
    )
    if found and centres is not None and len(centres) == target["columns"] * target["rows"]:
        return centres.reshape(-1, 2).astype(float)
    return None


def _find_grid(image, target):
    validate_target(target)
    if image is None or image.size == 0:
        raise ValueError("Circle-board image is empty")
    height, width = image.shape[:2]
    scale = min(1., 1280 / max(height, width))
    resized = cv2.resize(image, (round(width * scale), round(height * scale))) if scale < 1 else image
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
    detector = _blob_detector(gray.size)
    centres = _ordered_grid(gray, target, detector)
    method, outline = "full_frame", None
    if centres is None:
        # Keep original pixels inside the board and original image coordinates.
        # No warp, synthetic centres, reduced point count, or intrinsics change.
        for region in _white_board_regions(resized, gray):
            mask = np.zeros_like(gray)
            cv2.fillConvexPoly(mask, region, 255)
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
            isolated = np.where(mask != 0, gray, 255).astype(np.uint8)
            centres = _ordered_grid(isolated, target, detector)
            if centres is not None:
                method, outline = "board_region", region.reshape(-1, 2).astype(float)
                break
    if centres is None:
        # The graph-based finder tolerates clutter better than CLUSTERING.
        # Bound this slower fallback to frames containing enough candidate blobs.
        candidate_count = len(detector.detect(gray))
        if candidate_count >= target["columns"] * target["rows"]:
            centres = _ordered_grid(gray, target, detector, clustering=False)
            method = "full_frame_graph"
        if centres is None:
            raise ValueError(f"Need all 44 circles (4 x 11) in one ordered grid; "
                             f"{candidate_count} dark candidates include possible background. "
                             "Keep the board/white border visible; reduce background clutter or blur.")
    # OpenCV resize maps pixel centres, including the half-pixel offset.
    factors = np.array([width / resized.shape[1], height / resized.shape[0]])
    details = {"method": method}
    if outline is not None:
        details["board_outline_px"] = ((outline + .5) * factors - .5).tolist()
    return (centres + .5) * factors - .5, details


def find_centres(image, target):
    """Detect all circles in canonical order, suppressing clutter if necessary."""
    return _find_grid(image, target)[0]


def solve_circles_pose(centres, camera, target, *, max_reprojection_px=1.):
    """Estimate target -> color camera; reject a near-tied planar alternative."""
    camera = normalize_camera(camera)
    obj = object_points(target)
    centres = np.asarray(centres, float)
    if centres.shape != (len(obj), 2) or not np.isfinite(centres).all():
        raise ValueError("Circle grid requires 44 finite ordered image centres")
    if (np.any(centres < 1) or np.any(centres >= [camera["width"] - 1, camera["height"] - 1])
            or cv2.contourArea(cv2.convexHull(centres.astype(np.float32))) < 1000):
        raise ValueError("Circle grid is clipped or too small for a metric pose")
    matrix, distortion = np.asarray(camera["matrix"], float), np.asarray(camera["distortion"], float)
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        obj, centres, matrix, distortion, flags=cv2.SOLVEPNP_IPPE,
    )
    candidates = []
    if ok:
        for rvec, tvec in zip(rotations, translations):
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
            if not np.isfinite(transform).all() or np.any(transform_points(transform, obj)[:, 2] <= 0):
                continue
            # X along columns and Y along rows makes +Z point into the front face.
            if np.dot(transform[:3, 2], transform[:3, 3]) <= 0:
                continue
            projected = cv2.projectPoints(obj, rvec, tvec, matrix, distortion)[0].reshape(-1, 2)
            error = float(np.sqrt(np.mean(np.sum((projected - centres) ** 2, axis=1))))
            candidates.append((error, transform))
    candidates.sort(key=lambda item: item[0])
    if not candidates or candidates[0][0] > max_reprojection_px:
        raise ValueError("Circle-board PnP failed or reprojection RMS exceeds 1 px")
    if len(candidates) > 1:
        position, angle = pose_distance(candidates[0][1], candidates[1][1])
        if candidates[1][0] - candidates[0][0] < .1 and (position > .005 or angle > np.deg2rad(5)):
            raise ValueError("Ambiguous planar circle-board pose; use a more oblique view")
    return {"target": target, "T_camera_target": candidates[0][1].tolist(),
            "centres_px": centres.tolist(), "reprojection_rms_px": candidates[0][0],
            "candidate_errors_px": [item[0] for item in candidates]}


def detect_circles(image, camera, target):
    normalize_camera(camera, image_size=(image.shape[1], image.shape[0]))
    centres, details = _find_grid(image, target)
    observation = solve_circles_pose(centres, camera, target)
    observation["detection"] = details
    return observation


def draw_circles(image, centres, target):
    """Visualize ordered detections without inventing camera intrinsics."""
    overlay = image.copy()
    centres = np.asarray(centres, np.float32).reshape(-1, 1, 2)
    cv2.drawChessboardCorners(overlay, (target["columns"], target["rows"]), centres, True)
    origin = tuple(np.rint(centres[0, 0]).astype(int))
    cv2.putText(overlay, "0", (origin[0] + 8, origin[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 160, 255), 2, cv2.LINE_AA)
    return overlay


def draw_circles_axes(image, camera, observation):
    if observation is None:
        return image.copy()
    target = observation["target"]
    overlay = draw_circles(image, observation["centres_px"], target)
    outline = observation.get("detection", {}).get("board_outline_px")
    if outline is not None:
        cv2.polylines(overlay, [np.rint(outline).astype(np.int32)], True, (255, 255, 0), 1)
    transform = rigid(observation["T_camera_target"])
    cv2.drawFrameAxes(overlay, np.asarray(camera["matrix"], float),
                      np.asarray(camera["distortion"], float),
                      cv2.Rodrigues(transform[:3, :3])[0], transform[:3, 3],
                      target["column_spacing_m"], 2)
    return overlay
