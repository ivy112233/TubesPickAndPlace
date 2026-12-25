"""Self-contained image/feedback pairs and calibration input provenance."""

from hashlib import sha256
import json
from pathlib import Path
import re

import cv2
import numpy as np

from .targets import recompute_observation, sample_observation
from .transforms import from_pose, pose_distance, rigid
from tube_sorting.common.vision.observation.inputs import normalize_camera
from tube_sorting.common.recording.storage import fingerprint
from tube_sorting.common.workflow.config import DEFAULT_ROOT

BASE_FRAME = "piper_base"
END_FRAME = "piper_flange"
CAMERA_FRAME = "wrist_color_optical"


def file_reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def checked_reference(reference, directory):
    path = Path(reference["path"])
    # Frozen calibration records predate the move to projects/tube_sorting.
    # Relocate only this project's former paths, then verify the original hash.
    if path.is_absolute():
        for parent in path.parents:
            if parent.name == "V4" and parent.parent.name == "TubesPickAndPlace":
                path = DEFAULT_ROOT / path.relative_to(parent)
                break
    path = (Path(directory) / path).resolve()
    if sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError(f"Input hash mismatch: {path}")
    return path


def camera_signature(camera):
    camera = normalize_camera(camera)
    return fingerprint({key: camera[key] for key in (
        "serial", "width", "height", "matrix", "distortion",
    )} | {"distortion_model": camera.get("distortion_model", "brown_conrady")})


def stationary_pair(feedback, image_timestamp, *, minimum_duration_s=.6, minimum_samples=8,
                    max_joint_span_rad=.002):
    """Check the complete static window and select the nearest measured pose."""
    if (not np.isfinite(minimum_duration_s) or minimum_duration_s < .2
            or type(minimum_samples) is not int or minimum_samples < 4):
        raise ValueError("Stationary window requires at least 0.2 seconds and four samples")
    if not np.isfinite(max_joint_span_rad) or max_joint_span_rad <= 0:
        raise ValueError("Invalid stationary joint span limit")
    if len(feedback) < minimum_samples:
        raise ValueError(f"At least {minimum_samples} fresh feedback samples are required")
    times = np.array([item["host_monotonic_s"] for item in feedback], float)
    if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or times[-1] - times[0] < minimum_duration_s or np.max(np.diff(times)) > .15):
        raise ValueError(f"Stationary feedback must span at least {minimum_duration_s} seconds")
    if not times[0] < image_timestamp < times[-1]:
        raise ValueError("Image must be bracketed by the stationary feedback window")
    poses = [from_pose(item["flange_pose_m_rad"]) for item in feedback]
    joints = np.asarray([item["joint_rad"] for item in feedback], float)
    if joints.shape != (len(feedback), 6) or not np.isfinite(joints).all():
        raise ValueError("Invalid six-joint feedback")
    for key in ("joint_source_timestamp_s", "flange_source_timestamp_s"):
        stamps = np.array([item[key] for item in feedback], float)
        wall = np.array([item["host_unix_s"] for item in feedback], float)
        ages = wall - stamps
        if (not np.isfinite(stamps).all() or not np.isfinite(wall).all()
                or np.any(np.diff(stamps) <= 0)
                or np.any(ages < -.02) or np.any(ages > .25)):
            raise ValueError("Stale/regressing CAN feedback; source timestamps must be host Unix seconds")
    source_skew = max(abs(item["joint_source_timestamp_s"] - item["flange_source_timestamp_s"])
                      for item in feedback)
    if source_skew > .05:
        raise ValueError("Joint and flange feedback differ by more than 50 ms")
    # Pairwise spans catch excursions on both sides of the first sample.
    # The controller often repeats identical poses with fresh timestamps.
    # Deduplicate only the distance calculation, never the freshness checks.
    unique = np.unique(poses, axis=0)
    translation_span = rotation_span = 0.
    for i, first in enumerate(unique):
        for second in unique[i + 1:]:
            distance, angle = pose_distance(first, second)
            translation_span = max(translation_span, distance)
            rotation_span = max(rotation_span, angle)
    joint_span = float(np.ptp(joints, axis=0).max())
    if translation_span > .0005 or rotation_span > .005 or joint_span > max_joint_span_rad:
        raise ValueError("Robot moved during capture; stop and capture a new sample")
    index = int(np.argmin(abs(times - image_timestamp)))
    before = times[times <= image_timestamp][-1]
    after = times[times >= image_timestamp][0]
    if max(image_timestamp - before, after - image_timestamp) > .15:
        raise ValueError("Image/feedback bracket exceeds 150 ms")
    return poses[index], {
        "stationary": True, "samples": len(feedback),
        "duration_s": float(times[-1] - times[0]),
        "translation_span_m": translation_span, "rotation_span_rad": rotation_span,
        "joint_span_rad": joint_span,
        "image_feedback_skew_s": float(abs(times[index] - image_timestamp)),
    }


def load_sample(path):
    """Validate hashes and recompute pose from recorded target image points."""
    path = Path(path).resolve()
    sample = json.loads(path.read_text())
    if (sample.get("kind") != "eye_in_hand_sample" or sample.get("schema_version") not in (1, 2)
            or sample.get("frames") != {"base": BASE_FRAME, "end": END_FRAME, "camera": CAMERA_FRAME}):
        raise ValueError("Expected an eye-in-hand sample in base/flange/color-optical frames")
    if sample.get("arm", {}).get("model") != "piper_x" or sample.get("arm", {}).get("firmware") != "v189":
        raise ValueError("Sample requires Piper X / v189 actual feedback")
    image_path = checked_reference(sample["image"], path.parent)
    camera_path = checked_reference(sample["camera"], path.parent)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unreadable calibration image")
    camera = normalize_camera(json.loads(camera_path.read_text()),
                              image_size=(image.shape[1], image.shape[0]))
    robot, quality = stationary_pair(sample["feedback"], sample["image_host_monotonic_s"])
    if not np.allclose(robot, rigid(sample["T_base_flange"]), atol=1e-8):
        raise ValueError("Saved flange transform differs from paired actual feedback")
    key = "target_observation" if sample["schema_version"] == 2 else "marker"
    pose_key = "T_camera_target" if sample["schema_version"] == 2 else "T_camera_marker"
    observation = recompute_observation(sample[key], camera)
    if not np.allclose(observation[pose_key], rigid(sample[key][pose_key]), atol=1e-6):
        raise ValueError("Saved target pose differs from PnP input")
    return dict(sample, **{key: observation}, quality=quality, camera_data=camera,
                camera_signature=camera_signature(camera), source=file_reference(path))


def sample_paths(directory):
    """Read completed active groups in numeric order, excluding private staging."""
    def natural_key(path):
        return [(1, int(part)) if part.isdigit() else (0, part)
                for part in re.split(r"(\d+)", path.parent.name)]
    return sorted((path for path in Path(directory).glob("*/sample.json")
                   if not path.parent.name.startswith(".")), key=natural_key)


def load_session(directory):
    import fcntl

    lock_path = Path(directory) / ".capture.lock"
    lock = lock_path.open("r") if lock_path.exists() else None
    try:
        if lock is not None:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("Close the interactive capture window before "
                                 "solving/checking this session") from error
        if (Path(directory) / ".retake_transaction.json").exists():
            raise ValueError("Reopen handeye-capture-gui to recover an interrupted retake first")
        return _load_session(directory)
    finally:
        if lock is not None:
            lock.close()


def _load_session(directory):
    paths = sample_paths(directory)
    if not paths:
        raise ValueError("Session requires pose directories containing sample.json")
    samples = [load_sample(path) for path in paths]
    expected = (samples[0]["camera_signature"], fingerprint(sample_observation(samples[0])["target"]),
                samples[0]["arm"])
    images = set()
    for sample in samples:
        if (sample["camera_signature"], fingerprint(sample_observation(sample)["target"]), sample["arm"]) != expected:
            raise ValueError("Session mixes camera intrinsics/serial or target identity/size")
        if sample["image"]["sha256"] in images:
            raise ValueError("Duplicate images cannot count as independent calibration samples")
        images.add(sample["image"]["sha256"])
    return samples
