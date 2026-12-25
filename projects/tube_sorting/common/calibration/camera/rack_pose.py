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
from tube_sorting.common.vision.observation.inputs import normalize_camera
from tube_sorting.common.vision.observation.service import ArucoLocator
from tube_sorting.common.recording.storage import atomic_json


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
    seeds = _pose_seeds(corners, camera, geometry, required_ids, single=single,
                        max_reprojection_px=max_reprojection_px)
    if len(seeds) != 1:
        raise ValueError("Ambiguous joint ArUco pose; use a clearer, slightly oblique observation")
    return seeds[0]


def _pose_seeds(corners, camera, geometry, required_ids, *, max_reprojection_px, single=False):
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
    if single and not candidates:
        raise ValueError(f"ArUco ID {ids[0]} PnP found no valid front-facing pose")
    if single and candidates[0][0] > max_reprojection_px:
        raise ValueError(f"ArUco ID {ids[0]} reprojection RMS {candidates[0][0]:.3f} px exceeds "
                         f"{max_reprojection_px:g} px; check the four black-square corners")
    if (not candidates or candidates[0][0] > max_reprojection_px
            or max(candidates[0][2].values()) > max_reprojection_px):
        raise ValueError("Joint ArUco PnP failed or per-marker reprojection RMS exceeds "
                         f"{max_reprojection_px:g} px; check both marker sizes/corner order/layout")
    ambiguous = False
    if len(candidates) > 1:
        position, angle = pose_distance(candidates[0][1], candidates[1][1])
        ambiguous = (candidates[1][0] - candidates[0][0] < .1
                     and (position > .005 or angle > np.deg2rad(5)))
    common = {
        "kind": "single_marker_rack_pose" if single else "joint_rack_pose", "schema_version": 1,
        "dictionary": dictionary, "marker_ids": ids, "corner_count": len(obj),
        "corners_px": {key: value.tolist() for key, value in pixels.items()},
        "candidate_errors_px": [value[0] for value in candidates],
        "max_reprojection_px": float(max_reprojection_px),
        "solver": "IPPE + single-marker LM" if single else "IPPE + joint LM",
    }
    return [dict(common, T_camera_rack=transform.tolist(), reprojection_rms_px=rms,
                 per_marker_rms_px=per_marker)
            for rms, transform, per_marker in candidates[:2 if ambiguous else 1]]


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


def refine_center_pose(image: np.ndarray, camera: dict, geometry: dict, seed: dict, *,
                       fix_marker_center: bool = False) -> dict:
    """Keep marker-only diagnostics separate from the verified visual solution."""
    from tube_sorting.common.vision.observation.rack_refinement import refine_rack_pose

    if fix_marker_center:
        transform, report = refine_rack_pose(image, camera, geometry, seed, fix_marker_center=True)
    else:
        transform, report = refine_rack_pose(image, camera, geometry, seed)
    pose = dict(seed, refinement=report)
    if report["status"] == "refined":
        pose.update(kind="visual_rack_pose", solver="central IPPE + rack features LM",
                    T_camera_rack=transform.tolist(), T_camera_rack_marker=seed["T_camera_rack"],
                    reprojection_rms_px=report["marker_rms_px"],
                    per_marker_rms_px={str(seed["marker_ids"][0]): report["marker_rms_px"]})
        pose["marker_candidate_errors_px"] = pose.pop("candidate_errors_px")
        if fix_marker_center:
            pose["solver"] += " (fixed marker centre)"
    return pose


class UnresolvedPlacementPose(ValueError):
    """No unique or demonstrably equivalent global rack pose."""

    def __init__(self, decision: dict):
        self.decision = decision
        count = sum(item["accepted"] for item in decision["candidates"])
        if len(decision["candidates"]) == 1:
            item = decision["candidates"][0]
            super().__init__(f"中央码单解未通过双盒精定位，原因 {item.get('reason', 'unknown')}，"
                             f"支持盒 {item.get('supported_boxes', [])}，停止本次定位")
            return
        agreement = decision.get("agreement", {})
        reasons = list(decision.get("rejection_reasons", agreement.get("rejection_reasons", [])))
        if "rack_position" in reasons:
            reasons.append(f"全架最大位置差 {agreement['max_point_delta_mm']:.3f} mm"
                           f" > {agreement['max_allowed_mm']:g} mm")
        target_label = "参照" if agreement.get("reference_only") else "放置"
        for role, label in (("source", "抓取"), ("target", target_label)):
            if f"{role}_position" in reasons:
                slot = agreement[f"{role}_slot"]
                delta_mm = agreement[f"{role}_max_delta_mm"]
                limit_mm = agreement.get(f"{role}_max_allowed_mm", agreement["max_allowed_mm"])
                reasons.append(f"{label}槽 {slot} 最大位置差 {delta_mm:.3f} mm > {limit_mm:g} mm")
        if "target_planar" in reasons:
            reasons.append(f"参照槽 {agreement['target_slot']} 平面位置差 {agreement['target_planar_mm']:.3f} mm"
                           f" > {agreement['max_allowed_mm']:g} mm")
        if "rotation" in reasons:
            reasons.append(f"姿态角差 {agreement['rotation_deg']:.3f}°"
                           f" > {agreement['max_allowed_deg']:g}°")
        detail = f"（{', '.join(reasons)}）" if reasons else ""
        super().__init__(f"中央码双解中有 {count} 个通过盒 2 视觉精定位，无法唯一定位{detail}，停止本次定位")


def solve_placement_poses(image: np.ndarray, camera: dict, geometry: dict, corners: dict,
                          marker_id: int, *, max_reprojection_px: float, target_slot: str | None = None,
                          source_slot: str | None = None, occupancy: dict | None = None,
                          allow_center_refit: bool = False, reference_only: bool = False,
                          validation_only: bool = False, report_pose_differences: bool = False) -> tuple[dict, dict]:
    """Resolve central-marker candidates for global observation or placement."""
    if validation_only and (not reference_only or (source_slot, target_slot) != ("G4", "E4")):
        raise ValueError("Validation-only selection requires AG4 and reference BE4")
    if report_pose_differences and (reference_only or (source_slot, target_slot) != ("G4", "E4")):
        raise ValueError("Pose reporting requires AG4 to BE4 placement")
    rank_fits = validation_only or report_pose_differences
    seeds = _pose_seeds(corners, camera, geometry, (marker_id,), single=True,
                        max_reprojection_px=max_reprojection_px)
    if len(seeds) == 1 and not allow_center_refit and not rank_fits:
        return seeds[0], refine_center_pose(image, camera, geometry, seeds[0])

    decision = {"selected_candidate": None, "candidates": []}
    if rank_fits:
        decision.update(reference_only=reference_only, source_slot=source_slot, target_slot=target_slot)
    if report_pose_differences:
        decision["report_pose_differences"] = True
    if len(seeds) == 1:
        # IPPE branches can converge to a single pose after LM. This still
        # needs the same visual verification and centre refit as either branch.
        decision["selection_method"] = "single_visual_fit"
    # Apply the V8 two-box requirement before counting or ranking candidates.
    passed = _refine_candidates(image, camera, geometry, seeds, decision,
                                require_both=rank_fits or len(seeds) == 1)
    # A dense rack fit can pull the central tag off its measured centre.
    # Refit every distinct branch on the same frame only for this specific failure.
    # Never substitute the unrefined IPPE transform for a visual solution.
    if allow_center_refit and not passed and all(
            item.get("reason") == "marker_inconsistent"
            and set(item.get("supported_boxes", ())) == {"1", "2"}
            for item in decision["candidates"]):
        decision["initial_candidates"] = decision["candidates"]
        decision["fixed_marker_center"] = True
        decision["candidates"] = []
        passed = _refine_candidates(image, camera, geometry, seeds, decision, require_both=True)
        if not rank_fits and len(passed) != len(seeds):
            raise UnresolvedPlacementPose(decision)
    if not passed:
        raise UnresolvedPlacementPose(decision)
    if len(passed) == 1 and rank_fits:
        decision["selection_method"] = "single_visual_fit"
    elif len(passed) == 2:
        if validation_only:
            # V8 checks actual occupancy and drift after selecting the visual fit.
            decision["rejection_reasons"] = []
            reasons = decision["rejection_reasons"]
        else:
            from tube_sorting.common.vision.observation.rack_refinement import placement_agreement
            transforms = [rigid(value[2]["T_camera_rack"]) for value in passed]
            options = {"1": {}, "2": {}} if occupancy is None else occupancy
            try:
                agreement = placement_agreement(image, camera, geometry, *transforms, target_slot, options,
                                                source_slot=source_slot, reference_only=reference_only)
            except ValueError as error:
                decision["agreement"] = dict(rejection_reasons=["invalid_projection"], error=str(error))
                raise UnresolvedPlacementPose(decision) from error
            decision["agreement"] = agreement
            reasons = agreement["rejection_reasons"]
            if report_pose_differences:
                # Keep both solutions' deviations for analysis. Never resolve a
                # conflict over the actual pickup or destination by RMS alone.
                advisory = {"rotation", "source_position", "target_position"}
                uncertain = set(agreement["unknown_slots"]) | set(agreement["occupancy_mismatches"])
                if uncertain.isdisjoint({"1/G4", "2/E4"}):
                    advisory.add("occupancy")
                decision["reported_differences"] = [r for r in reasons if r in advisory]
                reasons = decision["rejection_reasons"] = [r for r in reasons if r not in advisory]
        # Never break a tie by IPPE output order.
        errors = [item.get("validation", {}).get("after_rms_px") for item in decision["candidates"]]
        if any(e is None or not np.isfinite(e) or e < 0 for e in errors):
            reasons.append("missing_validation")
        elif errors[0] == errors[1]:
            reasons.append("validation_tie")
        if reasons:
            raise UnresolvedPlacementPose(decision)
        decision["selection_method"] = ("lower_validation_rms" if rank_fits
                                        else "agreement_then_lower_validation_rms")
        passed = [passed[int(np.argmin(errors))]]
    index, seed, visual = passed[0]
    decision["selected_candidate"] = index
    seed["ippe_resolution"] = visual["ippe_resolution"] = decision
    return seed, visual


def _refine_candidates(image, camera, geometry, seeds, decision, *, require_both: bool):
    passed = []
    fixed = decision.get("fixed_marker_center", False)
    for index, seed in enumerate(seeds, 1):
        rms = seed["reprojection_rms_px"]
        item = {"candidate": index, "seed_rms_px": rms, "accepted": False}
        decision["candidates"].append(item)
        if rms > seed["max_reprojection_px"]:
            item.update(status="rejected", reason="seed_reprojection_limit")
            continue
        visual = refine_center_pose(image, camera, geometry, seed, fix_marker_center=fixed)
        report = visual["refinement"]
        for key in ("status", "reason", "supported_boxes", "rim_matches", "grid_matches",
                    "validation", "marker_rms_px"):
            if key in report:
                item[key] = report[key]
        if report["status"] == "refined":
            if "2" in report["supported_boxes"] and (not require_both or "1" in report["supported_boxes"]):
                item["accepted"] = True
                passed.append((index, seed, visual))
            else:
                item["reason"] = "unsupported_box_2" if "2" not in report["supported_boxes"] else "unsupported_box_1"
    return passed


def checked_pose(pose, camera, geometry, *, image_path=None, reference_only: bool = False,
                 report_pose_differences: bool = False):
    """Recompute the joint solution and reject a changed transform or model."""
    if pose.get("kind") in ("single_marker_rack_pose", "visual_rack_pose") and len(pose["marker_ids"]) == 1:
        visual = pose["kind"] == "visual_rack_pose"
        if visual or "ippe_resolution" in pose:
            image = cv2.imread(str(image_path)) if image_path is not None else None
            if image is None:
                raise ValueError("Visual rack pose requires its original image and marker solution")
        if "ippe_resolution" in pose:
            decision = pose["ippe_resolution"]
            agreement = decision.get("agreement", {})
            validation_only = reference_only and decision.get("reference_only") is True
            selection = decision if validation_only or report_pose_differences else agreement
            seed, refined = solve_placement_poses(
                image, camera, geometry, pose["corners_px"], pose["marker_ids"][0],
                max_reprojection_px=pose["max_reprojection_px"], target_slot=selection.get("target_slot"),
                source_slot=selection.get("source_slot"), occupancy=agreement.get("occupancy_options"),
                allow_center_refit=(decision.get("fixed_marker_center", False)
                                    or decision.get("selection_method") == "single_visual_fit"),
                reference_only=reference_only and selection.get("reference_only") is True,
                validation_only=validation_only, report_pose_differences=report_pose_differences)
            if ("ippe_resolution" not in seed or seed["ippe_resolution"]["selected_candidate"]
                    != pose["ippe_resolution"]["selected_candidate"]
                    or seed["ippe_resolution"].get("fixed_marker_center")
                    != pose["ippe_resolution"].get("fixed_marker_center")
                    or seed["ippe_resolution"].get("selection_method") != pose["ippe_resolution"].get("selection_method")
                    or bool(agreement) != ("agreement" in seed["ippe_resolution"])):
                raise ValueError("Saved IPPE selection differs from rack evidence")
            recomputed = refined if visual else seed
        else:
            seed = solve_single_rack_pose(pose["corners_px"], camera, geometry, pose["marker_ids"][0],
                                          max_reprojection_px=pose["max_reprojection_px"])
            recomputed = refine_center_pose(image, camera, geometry, seed) if visual else seed
        if visual and not np.allclose(rigid(pose["T_camera_rack_marker"]), seed["T_camera_rack"], atol=1e-7):
            raise ValueError("Visual rack pose requires its original image and marker solution")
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
    pose = checked_pose(record, json.loads(paths["camera"].read_text()), json.loads(paths["geometry"].read_text()),
                        image_path=paths["image"])
    return {**record, **pose}


def load_observation(path, *, allow_projection_frame=False):
    """Projection frames require a separately verified rack pose for slot transfer."""
    path = Path(path).resolve()
    sample = json.loads(path.read_text())
    paired = allow_projection_frame and sample.get("kind") == "slot_projection_frame"
    if not paired and sample.get("kind") != "rack_observation":
        return load_sample(path)
    if (sample.get("schema_version") != 1
            or sample.get("frames") != {"base": BASE_FRAME, "end": END_FRAME, "camera": CAMERA_FRAME}
            or sample.get("arm", {}).get("model") != "piper_x"
            or sample.get("arm", {}).get("firmware") != "v189"):
        raise ValueError("Rack observation requires actual Piper X/v189 flange feedback")
    image_path = checked_reference(sample["image"], path.parent)
    camera_path = checked_reference(sample["camera"], path.parent)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unreadable rack observation image")
    camera = normalize_camera(json.loads(camera_path.read_text()), image_size=(image.shape[1], image.shape[0]))
    robot, quality = stationary_pair(sample["feedback"], sample["image_host_monotonic_s"])
    if not np.allclose(robot, rigid(sample["T_base_flange"]), atol=1e-8):
        raise ValueError("Saved flange transform differs from paired actual feedback")
    if paired:
        return dict(sample, quality=quality, camera_data=camera,
                    camera_signature=camera_signature(camera), source=file_reference(path))
    geometry_path = checked_reference(sample["geometry"], path.parent)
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
