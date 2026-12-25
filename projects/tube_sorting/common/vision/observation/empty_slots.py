"""Export box-2 empty slot centres in rack, camera and calibrated base frames."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import RackGeometry
from .saved_pose import load_saved_observation_pose
from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.marker import camera_rack, detect_marker, rack_marker
from tube_sorting.common.calibration.camera.rack_pose import (
    load_observation, load_pose_estimate, validate_slot_projection_pose,
)
from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import rigid, transform_points
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.types import slot_indices


def empty_candidates(occupancy, rack):
    """Never select occupied, unknown, incomplete or flagged-for-review slots."""
    if occupancy["points"].get("box_id") != 2 or rack.box_id != 2:
        raise ValueError("Target placement requires box 2 occupancy and geometry")
    rows = occupancy["slots"]
    identities = [item["slot"] for item in rows]
    if len(set(identities)) != len(identities) or set(identities) != set(rack.slots):
        raise ValueError("Occupancy must contain each of the 100 box-2 slots exactly once")
    candidates = []
    for item in rows:
        value = item["occupied"]
        expected_status = "unknown" if value is None else "occupied" if value is True else "empty"
        if (value is not None and type(value) is not bool
                or occupancy["occupancy"].get(item["slot"], "missing") is not value
                or item["status"] != expected_status):
            raise ValueError("Occupancy booleans, status and slot table disagree")
        if value is False and not item["review_reasons"]:
            candidates.append(item["slot"])
    return sorted(candidates, key=slot_indices)


def locate_empty_slots(occupancy_path, output, *, observation=None, handeye=None,
                       slot=None, saved_observation_pose=None, slot_pose_path=None):
    """Use exact image inputs and either paired feedback or an assigned saved pose."""
    if observation is not None and saved_observation_pose is not None:
        raise ValueError("Choose either paired observation or saved observation pose")
    has_pose = observation is not None or saved_observation_pose is not None
    if has_pose != (handeye is not None):
        raise ValueError("Base coordinates require --handeye and either --observation "
                         "or --saved-observation-pose")
    occupancy_path, output = Path(occupancy_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new localization output directory: {output}")
    occupancy = json.loads(occupancy_path.read_text())
    image_path = checked_reference(occupancy["image"], occupancy_path.parent)
    points_path = checked_reference(occupancy["points"], occupancy_path.parent)
    points = json.loads(points_path.read_text())
    if (points.get("kind") != "dual_box_projection" or points.get("plane") != "mouth"
            or points["image"]["sha256"] != occupancy["image"]["sha256"]):
        raise ValueError("Occupancy needs the matching dual-box tube-mouth projection")
    camera_path = checked_reference(points["camera"], points_path.parent)
    geometry_path = checked_reference(points["geometry"], points_path.parent)
    geometry = json.loads(geometry_path.read_text())["racks"]["2"]
    rack = RackGeometry(geometry)
    candidates = empty_candidates(occupancy, rack)
    if not candidates:
        raise ValueError("No unflagged empty box-2 slot is available")
    selected = slot or candidates[0]
    if selected not in candidates:
        raise ValueError(f"Requested slot {selected} is occupied, unknown or needs review")
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unreadable original occupancy image")
    camera = json.loads(camera_path.read_text())
    joint_pose = None
    if "rack_pose" in points:
        pose_path = checked_reference(points["rack_pose"], points_path.parent)
        joint_pose = load_pose_estimate(pose_path, image=image_path, camera=camera_path,
                                        geometry=geometry_path)
        camera_from_rack = rigid(joint_pose["T_camera_rack"])
        marker = None
    else:
        target, _ = rack_marker(geometry)
        marker = detect_marker(image, camera, target)
        camera_from_rack = camera_rack(marker, geometry)
    occupancy_pose = joint_pose
    if slot_pose_path is not None:
        if observation is None or occupancy_pose is None:
            raise ValueError("Independent slot pose requires a paired dual-marker observation")
        slot_pose_path = Path(slot_pose_path).resolve()
        joint_pose = load_pose_estimate(slot_pose_path, image=image_path, camera=camera_path,
                                        geometry=geometry_path)
        validate_slot_projection_pose(joint_pose, occupancy_pose)
        occupancy_pose_path = pose_path
        pose_path = slot_pose_path
        camera_from_rack = rigid(joint_pose["T_camera_rack"])
    base_from_rack = None
    robot_pose = None
    sources = {"occupancy": file_reference(occupancy_path), "image": file_reference(image_path),
               "camera": file_reference(camera_path), "geometry": file_reference(geometry_path),
               "projection": file_reference(points_path)}
    if joint_pose is not None:
        sources["rack_pose"] = file_reference(pose_path)
    if slot_pose_path is not None:
        sources["occupancy_rack_pose"] = file_reference(occupancy_pose_path)
    if has_pose:
        visual = joint_pose is not None and joint_pose["kind"] == "visual_rack_pose"
        sample = (load_observation(observation, allow_projection_frame=visual) if observation is not None
                  else load_saved_observation_pose(saved_observation_pose))
        if visual and "2" not in joint_pose["refinement"]["supported_boxes"]:
            raise ValueError("Visual rack refinement does not support box 2")
        if sample["image"]["sha256"] != occupancy["image"]["sha256"]:
            raise ValueError("Observation and occupancy use different images; rerun "
                             "project-boxes and detect-occupancy on the paired image")
        if sample["camera"]["sha256"] != points["camera"]["sha256"]:
            raise ValueError("Observation and projection use different intrinsics files")
        if "rack_pose" in sample:
            if (occupancy_pose is None or occupancy_pose["kind"] != "joint_rack_pose"
                    or occupancy_pose["marker_ids"] != sample["rack_pose"]["marker_ids"]
                    or sample["geometry"]["sha256"] != points["geometry"]["sha256"]
                    or not np.allclose(sample["rack_pose"]["T_camera_rack"], occupancy_pose["T_camera_rack"], atol=1e-7)):
                raise ValueError("Observation and projections use different joint rack poses")
        calibration = json.loads(Path(handeye).read_text())
        # The fixed calibration board and the rack marker are different targets.
        flange_from_camera = validate_calibration(calibration, sample, require_same_target=False)
        base_from_rack = rigid(sample["T_base_flange"]) @ flange_from_camera @ camera_from_rack
        sources["handeye"] = file_reference(handeye)
        robot_pose = {"T_base_flange": sample["T_base_flange"],
                      "T_flange_camera": flange_from_camera.tolist(),
                      "synchronized_capture": observation is not None}
        if observation is not None:
            sources["observation"] = file_reference(observation)
            robot_pose["source_type"] = "paired_robot_feedback"
        else:
            sources["saved_observation_pose"] = sample["source"]
            robot_pose.update(source_type="saved_observation_pose",
                              image_pose_association=sample["image_pose_association"])
    rows = []
    for name in candidates:
        point = rack.slots[name]  # Grid TOP, never the +15 mm tube-mouth sampling plane.
        camera_xyz = transform_points(camera_from_rack, point)
        if camera_xyz[2] <= 0:
            raise ValueError("Estimated slot lies behind camera")
        base_xyz = None if base_from_rack is None else transform_points(base_from_rack, point)
        rows.append({"slot": name, "box_id": 2, "rack_xyz_m": point.tolist(),
                     "camera_xyz_m": camera_xyz.tolist(),
                     "base_xyz_m": None if base_xyz is None else base_xyz.tolist()})
    result = {
        "schema_version": 1, "kind": "empty_slot_coarse_positions", "box_id": 2,
        "status": ("base_positions_available" if base_from_rack is not None
                   else "needs_handeye_and_paired_robot_pose"),
        "base_frame": "piper_base", "camera_frame": "wrist_color_optical", "units": "metres",
        "position_semantics": "Measured slot centre at grid upper surface; not a TCP placement command.",
        "selection_rule": "explicit slot" if slot else "first unflagged empty slot in physical row/column order",
        "selected": next(row for row in rows if row["slot"] == selected),
        "empty_count": len(rows), "slots": rows, "marker": marker,
        "T_camera_rack": camera_from_rack.tolist(),
        "T_base_rack": None if base_from_rack is None else base_from_rack.tolist(),
        "robot_pose": robot_pose,
        "sources": sources,
        "notes": ["Occupancy is a red-color estimate at this image time, not verified live inventory.",
                  "Box 2 remains fixed relative to marker-bearing box 1; update geometry if moved.",
                  "A small marker reprojection residual does not certify distant slot accuracy.",
                  "No IK, reachability, collision check or robot motion is performed."],
    }
    if joint_pose is not None:
        result["rack_pose"] = joint_pose
    overlay = image.copy()
    rotation = cv2.Rodrigues(camera_from_rack[:3, :3])[0]
    pixels = cv2.projectPoints(np.array([rack.slots[name] for name in candidates]),
                               rotation, camera_from_rack[:3, 3],
                               np.array(camera["matrix"]), np.array(camera["distortion"]))[0].reshape(-1, 2)
    for name, pixel in zip(candidates, pixels):
        if not (0 <= pixel[0] < image.shape[1] and 0 <= pixel[1] < image.shape[0]):
            continue
        point = tuple(np.rint(pixel).astype(int))
        cv2.circle(overlay, point, 4, (255, 200, 0), 1)
        if name == selected:
            cv2.circle(overlay, point, 9, (0, 255, 255), 2)
            cv2.putText(overlay, f"BOX2 {name}", (point[0] + 10, point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1, cv2.LINE_AA)
    grid_z_mm = 1000 * rack.slots[selected][2]
    cv2.putText(overlay, f"BOX2 empty: {len(rows)} | GRID TOP Z={grid_z_mm:g}mm | coarse only", (8, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1, cv2.LINE_AA)
    output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(output / "box2_empty_slots_overlay.png"), overlay):
        raise OSError("Could not save target slot overlay")
    with (output / "box2_empty_slots.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        frames = ("rack", "camera", "base")
        writer.writerow(["slot"] + [f"{frame}_{axis}_mm" for frame in frames for axis in "xyz"])
        for row in rows:
            values = [row["slot"]]
            for frame in frames:
                point = row[f"{frame}_xyz_m"]
                values.extend([""] * 3 if point is None else np.array(point) * 1000)
            writer.writerow(values)
    atomic_json(output / "box2_empty_slots.json", result)
    return {"output": str(output), "status": result["status"], "empty_count": len(rows),
            "selected": result["selected"], "robot_pose": robot_pose}
