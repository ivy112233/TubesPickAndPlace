"""Refine a central marker pose from distributed red rims and exposed grid junctions."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from tube_sorting.common.calibration.camera.transforms import pose_distance, transform_points
from tube_sorting.common.workflow.types import ROW_LABELS
from .red_occupancy import RedOccupancyOptions, estimate_occupancy, red_mask
from .slot_points import slot_samples


# V8 uses BE4 for registration only. Its 1.5 mm height tolerance leaves
# 0.5 mm beyond the normal 1 mm agreement bound. Never apply this to a grasp.
REFERENCE_Z_ALLOWANCE_MM = .5


def _project(points, transform, camera):
    return cv2.projectPoints(
        points, cv2.Rodrigues(transform[:3, :3])[0], transform[:3, 3],
        np.asarray(camera["matrix"]), np.asarray(camera["distortion"]),
    )[0].reshape(-1, 2)


def placement_agreement(image, camera, geometry, first, second, target_slot, occupancy, *,
                        source_slot: str | None = None, reference_only: bool = False) -> dict:
    """Compare both planes, gating only the task slots unless this is a full survey."""
    # Euclidean distances and relative rotation are invariant under the common
    # camera-to-base transform. Avoid requiring a robot pose to reload a survey.
    angle = float(np.degrees(pose_distance(first, second)[1]))
    result = dict(target_slot=target_slot, source_slot=source_slot, occupancy_options=occupancy,
                  max_allowed_mm=1., max_allowed_deg=.5, rotation_deg=angle,
                  max_point_delta_mm=0., points_compared=0, occupancy_mismatches=[],
                  unknown_slots=[], rejection_reasons=[])
    reasons = result["rejection_reasons"]
    if reference_only:
        if (source_slot, target_slot) != ("G4", "E4"):
            raise ValueError("Reference-only survey requires AG4 and BE4")
        result.update(reference_only=True, target_max_allowed_mm=result["max_allowed_mm"] + REFERENCE_Z_ALLOWANCE_MM)
    if angle > result["max_allowed_deg"]:
        reasons.append("rotation")
    for box in ("1", "2"):
        rack = geometry["racks"][box]
        names = list(rack["slots_m"])
        if len(names) != 100:
            raise ValueError("Expected both complete 10 x 10 racks")
        grid = np.array(list(rack["slots_m"].values()), float)
        mouths = grid + [0., 0., rack["tube_mouth_height_m"]]
        points = np.vstack((grid, mouths))
        displacement_mm = (transform_points(first, points) - transform_points(second, points)) * 1000
        delta = np.linalg.norm(displacement_mm, axis=1)
        result["max_point_delta_mm"] = max(result["max_point_delta_mm"], float(delta.max()))
        result["points_compared"] += len(points)
        role, slot = ("source", source_slot) if box == "1" else ("target", target_slot)
        if slot is not None:
            index = names.index(slot)
            grid_mm, mouth_mm = map(float, delta[[index, index + len(names)]])
            # Preserve the reported placement surface. The source is the tube mouth.
            result[f"{role}_delta_mm"] = mouth_mm if box == "1" else grid_mm
            result[f"{role}_max_delta_mm"] = max(grid_mm, mouth_mm)
            if reference_only and role == "target":
                # Use both candidate rack planes. Camera XY would mix in depth
                # when the wrist looks at the rack obliquely.
                offsets = displacement_mm[[index, index + len(names)]]
                planar_mm = max(float(np.linalg.norm(offsets @ t[:3, :2], axis=1).max())
                                for t in (first, second))
                result["target_planar_mm"] = planar_mm
                if planar_mm > result["max_allowed_mm"]:
                    reasons.append("target_planar")
            if max(grid_mm, mouth_mm) > result.get(f"{role}_max_allowed_mm", result["max_allowed_mm"]):
                reasons.append(f"{role}_position")
        options = RedOccupancyOptions(**occupancy[box])
        options.validate()
        states = []
        for transform in (first, second):
            pixels = dict(zip(names, _project(mouths, transform, camera)))
            samples = slot_samples(pixels, image.shape)
            _, records = estimate_occupancy(image, *samples, options)
            states.append({row["slot"]: row["occupied"] for row in records})
        for name in names:
            a, b = states[0][name], states[1][name]
            if a is None or b is None:
                result["unknown_slots"].append(f"{box}/{name}")
            elif a != b:
                result["occupancy_mismatches"].append(f"{box}/{name}")
    if target_slot is None and result["max_point_delta_mm"] > result["max_allowed_mm"]:
        reasons.append("rack_position")
    if result["unknown_slots"] or result["occupancy_mismatches"]:
        reasons.append("occupancy")
    return result


def _model(geometry):
    """Use measured slot positions. Junctions lie midway between four adjacent slots."""
    mouths, junctions, boxes = [], [], []
    for box in ("1", "2"):
        rack = geometry["racks"][box]
        grid = np.asarray([[rack["slots_m"][f"{row}{col}"] for col in range(1, 11)]
                           for row in ROW_LABELS], dtype=float)
        mouths.extend(grid.reshape(-1, 3) + [0., 0., rack["tube_mouth_height_m"]])
        junctions.extend(((grid[1:, 1:] + grid[:-1, :-1]) / 2).reshape(-1, 3))
        boxes.extend([box] * 100)
    return np.vstack((mouths, junctions)), np.array(boxes + ["1"] * 81 + ["2"] * 81)


def _peaks(channel, template, mask, threshold, *, alternatives=()):
    """Find image features independently of the nearest projected slot."""
    channel = channel.astype(np.float32)
    half = len(template) // 2

    def correlate(pattern):
        scores = cv2.matchTemplate(channel, pattern.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        return np.pad(scores, half)

    response = correlate(template)
    for other in alternatives:
        mask = mask & (response > correlate(other))
    top = cv2.dilate(response, np.ones_like(template, dtype=np.uint8))
    y, x = np.where(mask & (response >= threshold) & (response == top))

    def offset(dx, dy):
        left = response[y - dy, x - dx]
        right = response[y + dy, x + dx]
        return .5 * (right - left) / np.maximum(2 * response[y, x] - left - right, 1e-7)

    return np.column_stack((x + offset(1, 0), y + offset(0, 1)))


def _features(image, pitch):
    red = red_mask(image, RedOccupancyOptions())
    half = round(pitch / 2)
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    # In the global wrist view the bright rim radius is about 1/3 of the
    # pitch. On global_20261213_152616 ring NCC was .43-.77 vs <=.32 in gaps.
    radius = pitch / 3
    ring = np.exp(-.5 * ((np.hypot(x, y) - radius) / (pitch / 20)) ** 2)
    rims = _peaks(image[:, :, 2], ring, red, .38)
    # White separator junctions appear in all channels. On the same frame
    # NCC >= .50 retained seven exposed crossings on the partially empty box.
    # Reject box walls and lid edges better explained by a single line.
    arms = [np.exp(-.5 * (axis / (pitch / 20)) ** 2) for axis in (x, y)]
    grid = _peaks(image.min(axis=2), np.maximum(*arms), ~red, .50, alternatives=arms)
    return rims, grid


def _matches(predicted, trees):
    distances, points = [], []
    for tree, pixels in zip(trees, (predicted[..., :200, :], predicted[..., 200:, :])):
        distance, index = tree.query(pixels)
        distances.append(distance)
        points.append(tree.data[index] if tree.n else np.zeros_like(pixels))
    return np.concatenate(distances, axis=-1), np.concatenate(points, axis=-2)


def _fit(points, pixels, initial, camera):
    rvec, tvec = cv2.solvePnPRefineLM(
        points, pixels, np.asarray(camera["matrix"]), np.asarray(camera["distortion"]),
        cv2.Rodrigues(initial[:3, :3])[0], initial[:3, 3].copy())
    fitted = np.eye(4)
    fitted[:3, :3] = cv2.Rodrigues(rvec)[0]
    fitted[:3, 3] = tvec.ravel()
    return fitted


def _fit_at_marker_center(points, pixels, initial, camera):
    """Keep the tag centre on its observed ray while fitting rotation and depth."""
    from scipy.optimize import least_squares

    # The first four correspondences are the decoded square. Its diagonals
    # intersect at the physical centre, even in an oblique view.
    matrix = np.asarray(camera["matrix"], float)
    distortion = np.asarray(camera["distortion"], float)
    corners = cv2.undistortPoints(pixels[:4].copy(), matrix, distortion).reshape(4, 2)
    xy = np.column_stack((corners, np.ones(4)))
    center = np.cross(np.cross(xy[0], xy[2]), np.cross(xy[1], xy[3]))
    if not np.isfinite(center).all() or center[2] == 0:
        raise ValueError("Invalid central marker diagonals")
    ray = center / center[2]
    origin = points[:4].mean(axis=0)
    depth = (initial[:3, :3] @ origin + initial[:3, 3])[2]

    def transform(x):
        fitted = np.eye(4)
        fitted[:3, :3] = cv2.Rodrigues(x[:3])[0]
        fitted[:3, 3] = x[3] * ray - fitted[:3, :3] @ origin
        return fitted

    def residual(x):
        return (_project(points, transform(x), camera) - pixels).ravel()

    start = np.r_[cv2.Rodrigues(initial[:3, :3])[0].ravel(), depth]
    result = least_squares(residual, start, method="lm")
    if not result.success or not np.isfinite(result.x).all() or result.x[3] <= 0:
        raise ValueError("Central marker constrained fit failed")
    return transform(result.x)


def _valid_pose(fitted, model):
    return (np.isfinite(fitted).all() and (transform_points(fitted, model)[:, 2] > 0).all()
            and fitted[:3, 2] @ fitted[:3, 3] < 0)


def _rms(residual):
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def refine_rack_pose(image: np.ndarray, camera: dict, geometry: dict, initial: dict, *,
                     fix_marker_center: bool = False) -> tuple[np.ndarray, dict]:
    """Estimate a shared rigid pose, retaining the PnP seed if evidence is insufficient."""
    seed = np.asarray(initial["T_camera_rack"])
    key = str(initial["marker_ids"][0])
    tag = np.asarray(geometry["racks"]["1"]["tags"][key]["corners_m"])
    corners = np.asarray(initial["corners_px"][key])
    model, boxes = _model(geometry)
    # Split by row + column parity on each plane before fitting. One half
    # selects the scale and fits the pose, the other checks generalization.
    train = np.concatenate([np.tile((np.indices((n, n)).sum(axis=0) % 2 == 0).ravel(), 2)
                            for n in (10, 9)])
    original = _project(model, seed, camera)
    report = {"status": "marker_only"}
    fit = _fit_at_marker_center if fix_marker_center else _fit
    if fix_marker_center:
        report["fixed_marker_center"] = True

    def fallback(reason):
        return seed, dict(report, reason=reason)

    def spacing(pixels):
        return np.concatenate([cKDTree(group).query(group, k=2)[0][:, 1]
                               for group in (pixels[:200], pixels[200:])])

    pitches = spacing(original)
    pitch = np.median(pitches)
    if pitches.min() <= 0 or pitch < 4 or pitch >= min(image.shape[:2]) - 1:
        return fallback("unresolved_pitch")
    rims, grid = _features(image, pitch)
    trees = cKDTree(rims), cKDTree(grid)
    report.update(rim_candidates=len(rims), grid_candidates=len(grid))
    if len(rims) + len(grid) < 4:
        return fallback("insufficient_features")

    # Search the complete lattice first. Nearest-slot matching at the raw
    # pose can swap edge tubes when the accumulated error exceeds half a pitch.
    center = corners.mean(axis=0)
    rays = original - center
    extent = np.max(np.linalg.norm(rays, axis=1))
    shifts = np.arange(-np.ceil(pitch), np.ceil(pitch) + 1)
    scales = 1 + shifts / extent
    trial = center + scales[:, None, None] * rays
    distances, _ = _matches(trial, trees)
    scores = np.sum(np.exp(-.5 * (distances[:, train] / (pitches[train] / 6)) ** 2), axis=1)
    best = np.argmax(scores)
    report["initial_search_scale"] = float(scales[best])
    predicted = trial[best]
    # Freeze held-out correspondences before any pose optimization.
    initial_distance, validation_pixels = _matches(predicted, trees)
    check = ~train & (initial_distance < spacing(predicted) / 2)
    fitted = seed
    for _ in range(3):
        distance, detected = _matches(predicted, trees)
        # A match must be unique within half a local slot spacing.
        valid = train & (distance < spacing(predicted) / 2)
        if valid.sum() < 4:
            return fallback("insufficient_matches")
        median = np.median(distance[valid])
        mad = np.median(abs(distance[valid] - median))
        valid &= distance <= median + max(1., 3 * 1.4826 * mad)
        report.update(rim_matches=int(valid[:200].sum()), grid_matches=int(valid[200:].sum()))
        if valid.sum() < 4 or np.linalg.matrix_rank(model[valid, :2] - model[valid, :2].mean(0)) < 2:
            return fallback("insufficient_spatial_support")
        fitted = fit(np.vstack((tag, model[valid])), np.vstack((corners, detected[valid])), fitted, camera)
        if not _valid_pose(fitted, model):
            return fallback("invalid_pose")
        predicted = _project(model, fitted, camera)

    # At least one rack center must be enclosed by the supporting features.
    # A few neighboring rims cannot constrain extrapolation across two boxes.
    centers = model[:200, :2].reshape(2, 100, 2).mean(axis=1)
    supported = []
    for box, center_xy in zip(("1", "2"), centers):
        points = model[valid & (boxes == box), :2].astype(np.float32)
        if len(points) >= 4 and cv2.pointPolygonTest(cv2.convexHull(points), tuple(center_xy), False) > 0:
            supported.append(box)
    report["supported_boxes"] = supported
    if not supported:
        return fallback("localized_support")
    distance, detected = _matches(predicted, trees)
    matched = distance < spacing(predicted) / 2
    if not check.any():
        return fallback("no_validation_matches")
    report["validation"] = {
        "matches": int(check.sum()),
        "before_rms_px": _rms((original - validation_pixels)[check]),
        "after_rms_px": _rms((predicted - validation_pixels)[check]),
    }
    if report["validation"]["after_rms_px"] >= report["validation"]["before_rms_px"]:
        return fallback("no_validation_improvement")
    # Exclude outliers on both halves from the final fit.
    valid = matched & (distance <= median + max(1., 3 * 1.4826 * mad))
    if valid.sum() < 4:
        return fallback("insufficient_matches")
    # Refit all supported points only after checking the held-out matches.
    fitted = fit(np.vstack((tag, model[valid])), np.vstack((corners, detected[valid])), fitted, camera)
    if not _valid_pose(fitted, model):
        return fallback("invalid_pose")
    predicted = _project(model, fitted, camera)
    report.update(rim_matches=int(valid[:200].sum()), grid_matches=int(valid[200:].sum()))
    report["marker_rms_px"] = _rms(_project(tag, fitted, camera) - corners)
    if report["marker_rms_px"] > initial["max_reprojection_px"]:
        return fallback("marker_inconsistent")
    report["boxes"] = {}
    for box in ("1", "2"):
        selected = valid & (boxes == box)
        if selected.any():
            report["boxes"][box] = {
                "matches": int(selected.sum()),
                "before_rms_px": _rms((original - detected)[selected]),
                "after_rms_px": _rms((predicted - detected)[selected]),
            }
    report["before_rms_px"] = _rms((original - detected)[valid])
    report["after_rms_px"] = _rms((predicted - detected)[valid])
    if any(box["after_rms_px"] >= box["before_rms_px"] for box in report["boxes"].values()):
        return fallback("no_improvement")
    report["status"] = "refined"
    return fitted, report
