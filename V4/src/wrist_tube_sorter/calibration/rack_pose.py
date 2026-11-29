"""One shared rack pose from all required ArUco corners, with input provenance."""

import json
from pathlib import Path

import cv2
import numpy as np

from .marker import camera_rack, rack_marker
from .records import (
    BASE_FRAME, CAMERA_FRAME, END_FRAME, camera_signature, checked_reference,
    file_reference, load_sample, stationary_pair,
)
from .transforms import pose_distance, rigid, transform_points
from ..observation.inputs import normalize_camera
from ..observation.service import ArucoLocator
from ..recording.storage import atomic_json


def _marker_model(geometry, required_ids, *, single=False):
    """Require both boxes to describe the same metric markers in the shared frame."""
    ids = [int(value) for value in required_ids]
    if ((single and len(ids) != 1) or (not single and len(ids) < 2)
            or len(set(ids)) != len(ids)):
        raise ValueError("Single rack pose requires one marker ID" if single else
                         "Joint rack pose requires at least two distinct marker IDs")
    racks = [geometry["racks"][key] for key in ("1", "2")]
    dictionary = racks[0]["marker_dictionary"]
    points = {}
    for identifier in ids:
        key = str(identifier)
        for rack in racks:
            if rack["marker_dictionary"] != dictionary or key not in rack["tags"]:
                raise ValueError(f"Both boxes must share dictionary and marker ID {identifier}")
            rack_marker(rack, identifier)  # Validate square and decoded corner order.
        first = np.asarray(racks[0]["tags"][key]["corners_m"], float)
        if not np.allclose(first, racks[1]["tags"][key]["corners_m"], atol=1e-9, rtol=0):
            raise ValueError(f"Marker ID {identifier} differs between the two rack frames")
        points[key] = first
    if np.ptp(np.concatenate(list(points.values()))[:, 2]) > 1e-8:
        raise ValueError("Joint IPPE rack pose requires coplanar marker corners")
    return dictionary, ids, points


def rack_model(geometry, required_ids):
    """Keep the production occupancy model strictly dual-marker."""
    return _marker_model(geometry, required_ids)


def solve_rack_pose(corners, camera, geometry, required_ids=(4, 3), *, max_reprojection_px=1.):
    """Fit the required dual-marker corners for occupancy."""
    return _solve_pose(corners, camera, geometry, required_ids,
                       max_reprojection_px=max_reprojection_px)


def solve_single_rack_pose(corners, camera, geometry, marker_id=4, *, max_reprojection_px=1.):
    """Independently fit one marker's four decoded corners for slot projection."""
    return _solve_pose(corners, camera, geometry, (marker_id,), single=True,
                       max_reprojection_px=max_reprojection_px)


def _solve_pose(corners, camera, geometry, required_ids, *, max_reprojection_px, single=False):
    """Fit the selected measured corners together without averaging independent poses."""
    camera = normalize_camera(camera)
    dictionary, ids, metric = _marker_model(geometry, required_ids, single=single)
    if not np.isfinite(max_reprojection_px) or max_reprojection_px <= 0:
        raise ValueError("Rack reprojection limit must be finite and positive")
    pixels = {}
    for identifier in ids:
        key = str(identifier)
        point = np.asarray(corners.get(key), float)
        if (point.shape != (4, 2) or not np.isfinite(point).all()
                or abs(cv2.contourArea(point.astype(np.float32))) < 100):
            raise ValueError(f"Need four clear corners of ArUco ID {identifier}")
        pixels[key] = point
    obj = np.concatenate([metric[str(i)] for i in ids]).astype(np.float64)
    img = np.concatenate([pixels[str(i)] for i in ids]).astype(np.float64)
    matrix, distortion = np.asarray(camera["matrix"]), np.asarray(camera["distortion"])
    # OpenCV 4.5 IPPE can return invalid seeds for an offset plane at
    # near-180-degree rotations. Fit a centred Z=0 plane, then convert its
    # translation back to the unchanged shared rack frame before validation.
    origin = obj.mean(axis=0)
    local_obj = obj - origin
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        local_obj, img, matrix, distortion, flags=cv2.SOLVEPNP_IPPE,
    )
    candidates = []
    if ok:
        for rvec, tvec in zip(rotations, translations):
            rvec, tvec = cv2.solvePnPRefineLM(local_obj, img, matrix, distortion, rvec.copy(), tvec.copy())
            tvec = (tvec.ravel() - cv2.Rodrigues(rvec)[0] @ origin).reshape(3, 1)
            transform = np.eye(4)
            transform[:3, :3] = cv2.Rodrigues(rvec)[0]
            transform[:3, 3] = tvec.ravel()
            if not np.isfinite(transform).all():
                continue
            camera_points = transform_points(transform, obj)
            if (np.any(camera_points[:, 2] <= 0)
                    or np.dot(transform[:3, 2], camera_points.mean(axis=0)) >= 0):
                continue
            projected = cv2.projectPoints(obj, rvec, tvec, matrix, distortion)[0].reshape(-1, 2)
            errors = np.linalg.norm(projected - img, axis=1).reshape(len(ids), 4)
            rms = float(np.sqrt(np.mean(errors ** 2)))
            per_marker = {str(i): float(np.sqrt(np.mean(row ** 2))) for i, row in zip(ids, errors)}
            candidates.append((rms, transform, per_marker))
    candidates.sort(key=lambda value: value[0])
    if (not candidates or candidates[0][0] > max_reprojection_px
            or max(candidates[0][2].values()) > max_reprojection_px):
        raise ValueError("Joint ArUco PnP failed or per-marker reprojection RMS exceeds "
                         f"{max_reprojection_px:g} px; check both marker sizes/corner order/layout")
    if len(candidates) > 1:
        position, angle = pose_distance(candidates[0][1], candidates[1][1])
        if candidates[1][0] - candidates[0][0] < .1 and (position > .005 or angle > np.deg2rad(5)):
            raise ValueError("Ambiguous joint ArUco pose; use a clearer, slightly oblique observation")
    return {
        "kind": "single_marker_rack_pose" if single else "joint_rack_pose", "schema_version": 1,
        "dictionary": dictionary, "marker_ids": ids, "corner_count": len(obj),
        "corners_px": {key: value.tolist() for key, value in pixels.items()},
        "T_camera_rack": candidates[0][1].tolist(),
        "reprojection_rms_px": candidates[0][0],
        "per_marker_rms_px": candidates[0][2],
        "candidate_errors_px": [value[0] for value in candidates],
        "max_reprojection_px": float(max_reprojection_px),
        "solver": "IPPE + single-marker LM" if single else "IPPE + joint LM",
    }


def detect_rack_pose(image, camera, geometry, required_ids=(4, 3), **kwargs):
    """Require exactly one detection of each configured ID; no silent fallback."""
    normalize_camera(camera, image_size=(image.shape[1], image.shape[0]))
    dictionary, ids, _ = rack_model(geometry, required_ids)
    detector = ArucoLocator(dictionary)
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners, detected, _ = cv2.aruco.ArucoDetector(detector.dictionary, detector.parameters).detectMarkers(image)
    else:
        corners, detected, _ = cv2.aruco.detectMarkers(image, detector.dictionary, parameters=detector.parameters)
    found = {}
    for identifier in ids:
        matches = [] if detected is None else np.flatnonzero(detected.ravel() == identifier)
        if len(matches) != 1:
            raise ValueError(f"Joint rack pose needs exactly one visible ArUco ID {identifier}; "
                             f"detected {len(matches)}. Keep both IDs {ids} fully in view.")
        found[str(identifier)] = corners[matches[0]].reshape(4, 2)
    return solve_rack_pose(found, camera, geometry, ids, **kwargs)


def draw_rack_axes(image, camera, pose):
    """Draw both decoded corner outlines and shared rack axes on a copy."""
    overlay = image.copy()
    for identifier, corners in pose["corners_px"].items():
        points = np.rint(corners).astype(np.int32)
        cv2.polylines(overlay, [points], True, (0, 255, 0), 2)
        cv2.putText(overlay, f"ID {identifier}", tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 255, 255), 1, cv2.LINE_AA)
    transform = np.asarray(pose["T_camera_rack"])
    cv2.drawFrameAxes(overlay, np.asarray(camera["matrix"]), np.asarray(camera["distortion"]),
                      cv2.Rodrigues(transform[:3, :3])[0], transform[:3, 3], .04)
    return overlay


def save_pose_estimate(path, pose, image, camera, geometry):
    """Bind either pose solution to the exact image, intrinsics and layout."""
    if Path(path).exists():
        raise FileExistsError(f"Use a new rack pose estimate: {path}")
    atomic_json(path, {**pose, "image": file_reference(image), "camera": file_reference(camera),
                       "geometry": file_reference(geometry)})


def checked_pose(pose, camera, geometry):
    """Recompute the joint solution and reject a changed transform or model."""
    if pose.get("kind") == "single_marker_rack_pose" and len(pose["marker_ids"]) == 1:
        recomputed = solve_single_rack_pose(pose["corners_px"], camera, geometry, pose["marker_ids"][0],
                                            max_reprojection_px=pose["max_reprojection_px"])
    else:
        recomputed = solve_rack_pose(pose["corners_px"], camera, geometry, pose["marker_ids"],
                                     max_reprojection_px=pose["max_reprojection_px"])
    if (pose.get("kind") != recomputed["kind"] or pose.get("schema_version") != 1
            or pose.get("dictionary") != recomputed["dictionary"]
            or not np.allclose(recomputed["T_camera_rack"], rigid(pose["T_camera_rack"]), atol=1e-7)):
        raise ValueError("Saved joint rack pose differs from its PnP inputs")
    return recomputed


def load_pose_estimate(path, *, image=None, camera=None, geometry=None):
    """Check source hashes and bind the pose to optional exact pipeline inputs."""
    path = Path(path).resolve()
    record = json.loads(path.read_text())
    paths = {key: checked_reference(record[key], path.parent) for key in ("image", "camera", "geometry")}
    for key, expected in (("image", image), ("camera", camera), ("geometry", geometry)):
        if expected is not None and file_reference(expected)["sha256"] != record[key]["sha256"]:
            raise ValueError(f"Joint rack pose uses different {key} from this observation")
    pose = checked_pose(record, json.loads(paths["camera"].read_text()), json.loads(paths["geometry"].read_text()))
    return {**record, **pose}


def load_observation(path):
    """Read new joint-rack observations and preserve legacy hand-eye sample loading."""
    path = Path(path).resolve()
    sample = json.loads(path.read_text())
    if sample.get("kind") != "rack_observation":
        return load_sample(path)
    if (sample.get("schema_version") != 1
            or sample.get("frames") != {"base": BASE_FRAME, "end": END_FRAME, "camera": CAMERA_FRAME}
            or sample.get("arm", {}).get("model") != "piper_x"
            or sample.get("arm", {}).get("firmware") != "v189"):
        raise ValueError("Rack observation requires actual Piper X/v189 flange feedback")
    image_path = checked_reference(sample["image"], path.parent)
    camera_path = checked_reference(sample["camera"], path.parent)
    geometry_path = checked_reference(sample["geometry"], path.parent)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unreadable rack observation image")
    camera = normalize_camera(json.loads(camera_path.read_text()), image_size=(image.shape[1], image.shape[0]))
    robot, quality = stationary_pair(sample["feedback"], sample["image_host_monotonic_s"])
    if not np.allclose(robot, rigid(sample["T_base_flange"]), atol=1e-8):
        raise ValueError("Saved flange transform differs from paired actual feedback")
    pose = checked_pose(sample["rack_pose"], camera, json.loads(geometry_path.read_text()))
    if pose["kind"] != "joint_rack_pose":
        raise ValueError("Captured rack observation must retain the dual-marker occupancy pose")
    return dict(sample, rack_pose=pose, quality=quality, camera_data=camera,
                camera_signature=camera_signature(camera), source=file_reference(path))


def observation_rack_transform(sample, rack):
    """Expose the shared transform while retaining archived single-marker inputs."""
    if "rack_pose" in sample:
        return rigid(sample["rack_pose"]["T_camera_rack"])
    return camera_rack(sample["marker"], rack)


def validate_slot_projection_pose(pose, observation_pose):
    """Bind the independent left-marker solve to the same captured ID-4 corners."""
    if (pose.get("kind") != "single_marker_rack_pose" or pose.get("marker_ids") != [4]
            or observation_pose.get("kind") != "joint_rack_pose"
            or "4" not in observation_pose["corners_px"]
            or not np.allclose(pose["corners_px"]["4"], observation_pose["corners_px"]["4"], atol=1e-9, rtol=0)):
        raise ValueError("Slot projection requires ID 4 corners from the same dual-marker observation")
