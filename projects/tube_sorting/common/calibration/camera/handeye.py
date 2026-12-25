"""OpenCV eye-in-hand AX=XB with withheld observations and residual reports."""

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .records import BASE_FRAME, CAMERA_FRAME, END_FRAME, load_session
from .targets import sample_observation
from .transforms import mean_transform, pose_distance, rigid
from tube_sorting.common.recording.storage import atomic_json

METHODS = {"park": cv2.CALIB_HAND_EYE_PARK, "tsai": cv2.CALIB_HAND_EYE_TSAI,
           "horaud": cv2.CALIB_HAND_EYE_HORAUD}


def excitation(poses):
    """Require appreciable rotations about at least two independent axes."""
    vectors, equations = [], []
    for i, first in enumerate(poses):
        for second in poses[i + 1:]:
            rotation = first[:3, :3].T @ second[:3, :3]
            vector = Rotation.from_matrix(rotation).as_rotvec()
            if np.linalg.norm(vector) >= np.deg2rad(3):
                vectors.append(vector)
                equations.append(rotation - np.eye(3))
    if len(vectors) < 3:
        raise ValueError("Insufficient rotation; pure translations/repeated poses cannot calibrate hand-eye")
    singular = np.linalg.svd(vectors, compute_uv=False)
    linear = np.linalg.svd(np.vstack(equations), compute_uv=False)
    maximum = float(np.linalg.norm(vectors, axis=1).max())
    if maximum < np.deg2rad(15) or singular[1] / singular[0] < .15 or linear[-1] / linear[0] < .05:
        raise ValueError("Degenerate hand-eye poses; use rotations around multiple axes with at least 15 deg span")
    return {"maximum_relative_rotation_deg": float(np.rad2deg(maximum)),
            "axis_singular_values": singular.tolist(),
            "translation_equation_condition": float(linear[0] / linear[-1])}


def residual_report(robots, cameras, transform, reference, indices):
    rows = []
    for i in indices:
        translation, rotation = pose_distance(reference, robots[i] @ transform @ cameras[i])
        rows.append({"sample_index": i, "translation_m": translation,
                     "rotation_deg": float(np.rad2deg(rotation))})
    return {"samples": rows,
            "max_translation_m": max(row["translation_m"] for row in rows),
            "rms_translation_m": float(np.sqrt(np.mean([row["translation_m"] ** 2 for row in rows]))),
            "max_rotation_deg": max(row["rotation_deg"] for row in rows)}


def solve_handeye(samples, *, method="park"):
    """Fit only training pairs; every fifth pair is reserved before fitting."""
    if len(samples) < 15:
        raise ValueError("Collect at least 15 distinct poses (recommended 20-30)")
    robots = [rigid(sample["T_base_flange"]) for sample in samples]
    observations = [sample_observation(sample) for sample in samples]
    target = observations[0]["target"]
    if any(item["target"] != target for item in observations):
        raise ValueError("Session mixes target identity/size")
    cameras = [rigid(item["T_camera_target"]) for item in observations]
    board = target.get("type") == "asymmetric_circles"
    for i, first in enumerate(robots):
        for second in robots[i + 1:]:
            translation, rotation = pose_distance(first, second)
            if translation < .002 and rotation < np.deg2rad(2):
                raise ValueError("Repeated poses within 2 mm / 2 deg do not add calibration information")
    validation = list(range(4, len(samples), 5))
    training = [i for i in range(len(samples)) if i not in validation]
    diversity = excitation([robots[i] for i in training])
    # OpenCV expects gripper -> base and target -> camera WITHOUT inversion.
    rotation, translation = cv2.calibrateHandEye(
        [robots[i][:3, :3] for i in training], [robots[i][:3, 3] for i in training],
        [cameras[i][:3, :3] for i in training], [cameras[i][:3, 3] for i in training],
        method=METHODS[method],
    )
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, translation.ravel()
    rigid(transform)
    reference = mean_transform([robots[i] @ transform @ cameras[i] for i in training])
    reports = {"training": residual_report(robots, cameras, transform, reference, training),
               "validation": residual_report(robots, cameras, transform, reference, validation)}
    # Engineering rejection limits, NOT a claim of absolute positioning accuracy.
    accepted = all(report["max_translation_m"] <= .005 and report["max_rotation_deg"] <= 2.
                   for report in reports.values())
    return {
        "schema_version": 2 if board else 1, "kind": "eye_in_hand_calibration", "accepted": accepted,
        "method": method, "opencv_version": cv2.__version__, "units": "metres",
        "frames": {"base": BASE_FRAME, "end": END_FRAME, "camera": CAMERA_FRAME},
        "T_flange_camera": transform.tolist(),
        ("T_base_target_reference" if board else "T_base_marker_reference"): reference.tolist(),
        "camera_signature": samples[0]["camera_signature"],
        "camera_serial": samples[0]["camera_data"]["serial"],
        "arm": samples[0]["arm"],
        "target": target,
        "excitation": diversity, "residuals": reports,
        "limits": {"max_translation_m": .005, "max_rotation_deg": 2.},
        "samples": [sample.get("source") for sample in samples],
        "sample_image_sha256": [sample["image"]["sha256"] for sample in samples if "image" in sample],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "meaning": "Static-target consistency only; absolute accuracy and hardware motion are unverified.",
    }


def solve_session(directory, output, *, method="park"):
    """Write a new calibration report, including accepted=false on bad residuals."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite calibration: {output}")
    result = solve_handeye(load_session(directory), method=method)
    atomic_json(output, result)
    return result


def validate_calibration(calibration, sample, *, require_same_target=True):
    """Extrinsics transfer to rack ArUco; fixed-board checks require the same target."""
    if (calibration.get("kind") != "eye_in_hand_calibration"
            or calibration.get("schema_version") not in (1, 2)
            or calibration.get("accepted") is not True
            or calibration.get("units") != "metres"
            or calibration.get("frames") != sample["frames"]):
        raise ValueError("Calibration is not accepted or uses different frames/units")
    if calibration["camera_signature"] != sample["camera_signature"]:
        raise ValueError("Calibration camera serial/intrinsics differ from this observation")
    if calibration["arm"] != sample["arm"]:
        raise ValueError("Calibration and observation use different robot configurations")
    if require_same_target and calibration["target"] != sample_observation(sample)["target"]:
        raise ValueError("Calibration and observation use different target identity/size")
    return rigid(calibration["T_flange_camera"])


def check_session(calibration, directory):
    """Check new poses against the original fixed target, without refitting."""
    samples = load_session(directory)
    if len(samples) < 5:
        raise ValueError("Independent validation needs at least five new poses")
    used_hashes = {item["sha256"] for item in calibration["samples"] if item}
    if any(sample["source"]["sha256"] in used_hashes for sample in samples):
        raise ValueError("Validation must use new observations, not calibration inputs")
    if any(sample["image"]["sha256"] in calibration["sample_image_sha256"] for sample in samples):
        raise ValueError("Validation must use new images, not calibration images")
    for sample in samples:
        validate_calibration(calibration, sample)
    report = residual_report(
        [rigid(s["T_base_flange"]) for s in samples],
        [rigid(sample_observation(s)["T_camera_target"]) for s in samples],
        rigid(calibration["T_flange_camera"]),
        rigid(calibration["T_base_target_reference" if calibration["schema_version"] == 2
                          else "T_base_marker_reference"]),
        list(range(len(samples))),
    )
    return {"kind": "independent_handeye_validation",
            "accepted": report["max_translation_m"] <= .005 and report["max_rotation_deg"] <= 2.,
            "residuals": report, "samples": [sample["source"] for sample in samples],
            "condition": "Calibration target and robot base must remain fixed since calibration."}
