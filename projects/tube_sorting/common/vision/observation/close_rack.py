"""Box-2 inspection: recover slot identity from the occupied pattern in a close view."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from tube_sorting.common.calibration.camera.records import camera_signature, checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import rigid, transform_points
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.types import ROW_LABELS
from .geometry import RackGeometry
from .empty_slots import empty_candidates
from .rack_refinement import _features, _fit, _model, _project, _rms, _valid_pose


def _match_rims(predicted, spacing, occupied, rims):
    """Vote over translations, not nearest slots at the uncorrected pose.

    Half nearest-neighbour spacing makes the acceptance disks disjoint.
    Rank hypotheses by distinct occupied slots first. A neighbouring column
    can have lower pixel residuals on a smaller, incorrect subset.
    """
    expected = predicted[occupied]
    offsets = (rims[:, None] - expected).reshape(-1, 2)
    distance, indices = cKDTree(rims).query(expected + offsets[:, None])
    valid = distance < spacing[occupied] / 2
    counts = valid.sum(axis=1)
    winners = np.flatnonzero(counts == counts.max())
    if counts.max() < 4:
        raise ValueError("Insufficient matching occupied slots")
    best = winners[np.argmin(np.sum(np.where(valid, distance ** 2, 0.), axis=1)[winners])]
    # A tie that relabels a rim is not evidence of a particular row/column.
    assignment = np.full(len(rims), -1, int)
    assignment[indices[best, valid[best]]] = np.flatnonzero(valid[best])
    alternatives = assignment[indices[winners]]
    conflict = (alternatives != np.arange(len(expected))) & (alternatives >= 0)
    if np.any(valid[winners] & conflict):
        raise ValueError("Ambiguous close-view rim correspondences")
    matched = np.flatnonzero(occupied)[valid[best]]
    return matched, rims[indices[best, valid[best]]], offsets[best]


def _unique_pattern(indices, occupied):
    """A periodic patch alone cannot establish absolute row and column."""
    rc = np.column_stack(np.unravel_index(indices, (10, 10)))
    for row, col in np.argwhere(occupied.reshape(10, 10)):
        delta = np.array([row, col]) - rc[0]
        shifted = rc + delta
        if not delta.any() or shifted.min() < 0 or shifted.max() >= 10:
            continue
        if occupied.reshape(10, 10)[tuple(shifted.T)].all():
            return False
    return True


def _spacing(points):
    return cKDTree(points).query(points, k=2)[0][:, 1]


def refine_close_rack(image, camera, geometry, occupancy, slot, initial):
    """Return a camera-only pose. Never change the surveyed robot target."""
    rack = RackGeometry(geometry["racks"]["2"])
    if slot not in empty_candidates(occupancy, rack):
        raise ValueError("Close-view target must be an unflagged empty slot")
    labels = np.array([f"{row}{col}" for row in ROW_LABELS for col in range(1, 11)])
    occupied = np.array([occupancy["occupancy"][k] is True for k in labels])
    model, boxes = _model(geometry)
    model = model[boxes == "2"]
    seed = rigid(initial)
    if not _valid_pose(seed, model):
        raise ValueError("Invalid close-view seed pose")
    original = _project(model, seed, camera)
    # Estimate the rim diameter from horizontal pitch, avoiding row foreshortening.
    pitch = np.median(np.linalg.norm(np.diff(original[:100].reshape(10, 10, 2), axis=1), axis=2))
    if not 4 <= pitch < min(image.shape[:2]) - 1:
        raise ValueError("Unresolved close-view pitch")
    rims, grid = _features(image, pitch)
    if len(rims) < 4 or occupied.sum() < 4:
        raise ValueError("Insufficient visible occupied rims for close-view registration")
    ids, pixels, shift = _match_rims(original[:100], _spacing(original[:100]), occupied, rims)
    # The two feature types are on different planes. Keep matches fixed
    # while validating, so an incorrect pose cannot recruit another row.
    junctions = original[100:]
    if len(grid):
        dist, nearest = cKDTree(grid).query(junctions + shift)
        good = dist < _spacing(junctions) / 2
        ids = np.r_[ids, 100 + np.flatnonzero(good)]
        pixels = np.vstack((pixels, grid[nearest[good]]))

    def solve(selection, guess):
        points = model[ids[selection]]
        if len(points) < 4 or np.linalg.matrix_rank(points[:, :2] - points[:, :2].mean(0)) < 2:
            raise ValueError("Insufficient distributed close-view features")
        pose = _fit(points, pixels[selection], guess, camera)
        if not _valid_pose(pose, model):
            raise ValueError("Invalid close-view fitted pose")
        return pose

    # Use the same median/MAD outlier policy as global rack refinement.
    fitted = solve(slice(None), seed)
    projected = _project(model, fitted, camera)
    residual = np.linalg.norm(projected[ids] - pixels, axis=1)
    median = np.median(residual)
    limit = median + max(1., 3 * 1.4826 * np.median(abs(residual - median)))
    spacing = np.r_[_spacing(projected[:100]), _spacing(projected[100:])]
    keep = (residual <= limit) & (residual < spacing[ids] / 2)
    ids, pixels = ids[keep], pixels[keep]
    tubes = ids[ids < 100]
    if len(tubes) < 4 or not _unique_pattern(tubes, occupied):
        raise ValueError("Insufficient or ambiguous occupied pattern in close view")
    target = rack.slots[slot]
    hull = cv2.convexHull(model[ids, :2].astype(np.float32))
    if cv2.pointPolygonTest(hull, tuple(target[:2]), False) < 0:
        raise ValueError("Target is outside close-view feature support")
    # Check the rim-derived pose against independent grid junctions. When
    # dividers are occluded, hold back alternating rim correspondences.
    check = ids >= 100
    if not check.any():
        check = (ids // 10 + ids % 10) % 2 == 1
    if not check.any():
        raise ValueError("No independent close-view validation points")
    trial = solve(~check, seed)
    test_error = _project(model[ids[check]], trial, camera) - pixels[check]
    if np.any(np.linalg.norm(test_error, axis=1) >= spacing[ids[check]] / 2):
        raise ValueError("Close-view validation crosses a slot boundary")
    fitted = solve(slice(None), trial)
    projected = _project(model, fitted, camera)
    residual = projected[ids] - pixels
    if np.any(np.linalg.norm(residual, axis=1) >= spacing[ids] / 2):
        raise ValueError("Inconsistent close-view correspondences")
    centre = _project(target[None], fitted, camera)[0]
    if not (0 <= centre[0] < image.shape[1] and 0 <= centre[1] < image.shape[0]):
        raise ValueError("Refined slot outside close view")
    return {
        "status": "refined", "box_id": 2, "slot": slot, "pixel_uv": centre.tolist(),
        "T_camera_rack": fitted.tolist(), "initial_shift_px": shift.tolist(),
        "rim_candidates": len(rims), "grid_candidates": len(grid),
        "rim_matches": len(tubes), "grid_matches": len(ids) - len(tubes),
        "before_rms_px": _rms(original[ids] - pixels), "after_rms_px": _rms(residual),
        "validation": {"matches": int(check.sum()), "after_rms_px": _rms(test_error),
                       "before_rms_px": _rms(original[ids[check]] - pixels[check])},
        "rim_pixels": dict(zip(labels[tubes].tolist(), pixels[ids < 100].tolist())),
        "grid_pixels": pixels[ids >= 100].tolist(),
    }


def refine_target_view(view):
    """Keep the uncorrected projection immutable. Export a new detector input."""
    view = Path(view)
    raw = view / "projection"
    out = view / "refined"
    out.mkdir(exist_ok=False)
    projection = json.loads((raw / "projection.json").read_text())
    prior = json.loads((raw / "target_prior.json").read_text())
    frame_path = checked_reference(projection["frame"], raw)
    frame = json.loads(frame_path.read_text())
    image = cv2.imread(str(checked_reference(frame["image"], frame_path.parent)))
    camera = json.loads(checked_reference(frame["camera"], frame_path.parent).read_text())
    geometry = json.loads(checked_reference(prior["sources"]["geometry"], raw).read_text())
    source = checked_reference(prior["sources"]["localization"], raw)
    survey = json.loads(source.read_text())
    occ_path = checked_reference(survey["sources"]["occupancy"], source.parent)
    occupancy = json.loads(occ_path.read_text())
    if (image is None or camera_signature(camera) != prior["camera_signature"]
            or survey["selected"]["slot"] != prior["slot"] or projection["slot"] != prior["slot"]
            or survey["sources"]["image"]["sha256"] != occupancy["image"]["sha256"]
            or survey["sources"]["geometry"]["sha256"] != prior["sources"]["geometry"]["sha256"]
            or not np.allclose(geometry["racks"]["2"]["slots_m"][prior["slot"]], prior["rack_xyz_m"])):
        raise ValueError("Close-view input does not match the selected survey slot")
    result = refine_close_rack(image, camera, geometry, occupancy, prior["slot"], projection["T_camera_rack"])
    result.update(original_pixel_uv=projection["pixel_uv"], occupancy=file_reference(occ_path),
                  original_projection=file_reference(raw / "projection.json"))
    atomic_json(out / "refinement.json", result)
    corrected = dict(projection, T_camera_rack=result["T_camera_rack"], pixel_uv=result["pixel_uv"],
                     camera_xyz_m=transform_points(result["T_camera_rack"], prior["rack_xyz_m"]).tolist(),
                     refinement=file_reference(out / "refinement.json"),
                     meaning="Close-view visual prior only. Survey base coordinates remain unchanged.")
    destination = out / "projection"
    atomic_json(destination / "projection.json", corrected)
    atomic_json(destination / "target_prior.json", prior)
    overlay = image.copy()
    for label, point in result["rim_pixels"].items():
        xy = tuple(np.rint(point).astype(int))
        cv2.circle(overlay, xy, 3, (255, 235, 90), 1, cv2.LINE_AA)
        cv2.putText(overlay, label, (xy[0]+4, xy[1]-4), cv2.FONT_HERSHEY_SIMPLEX, .38,
                    (255, 245, 180), 1, cv2.LINE_AA)
    for point in result["grid_pixels"]:
        cv2.circle(overlay, tuple(np.rint(point).astype(int)), 4, (235, 80, 255), 2)
    cv2.drawMarker(overlay, tuple(np.rint(projection["pixel_uv"]).astype(int)), (0, 170, 255),
                   cv2.MARKER_TILTED_CROSS, 14, 2)
    cv2.drawMarker(overlay, tuple(np.rint(result["pixel_uv"]).astype(int)), (65, 255, 65),
                   cv2.MARKER_CROSS, 18, 2)
    cv2.putText(overlay, f"Box 2 {prior['slot']}   + refined   x transferred   |   inspection only",
                (9, 23), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(destination / "target_overlay.png"), overlay):
        raise OSError("Could not save close-view feature overlay")
    return corrected, {key: value for key, value in result.items()
                       if key not in ("rim_pixels", "grid_pixels", "T_camera_rack")}
