"""Independent hand-eye target configuration and legacy ArUco record adapters."""

from pathlib import Path

import yaml

from .circles import detect_circles, draw_circles_axes, solve_circles_pose, validate_target
from .marker import detect_marker, draw_marker_axes, solve_marker_pose

DEFAULT_TARGET_CONFIG = Path(__file__).resolve().parents[3] / "config/handeye_target.yaml"


def load_target(path=None):
    """Hand-eye capture never reads the rack marker configuration."""
    target = yaml.safe_load(Path(path or DEFAULT_TARGET_CONFIG).read_text())
    if not isinstance(target, dict):
        raise ValueError("Expected a circle-board target mapping")
    return validate_target(target)


def sample_observation(sample):
    """Expose v1 ArUco and v2 board samples through a common target-pose view."""
    if sample.get("schema_version") == 2:
        return sample["target_observation"]
    marker = sample["marker"]
    return dict(marker, T_camera_target=marker["T_camera_marker"])


def detect_target(image, camera, target):
    if target.get("type") == "asymmetric_circles":
        return detect_circles(image, camera, target)
    return detect_marker(image, camera, target)


def recompute_observation(observation, camera):
    if observation["target"].get("type") == "asymmetric_circles":
        return solve_circles_pose(observation["centres_px"], camera, observation["target"])
    return solve_marker_pose(observation["corners_px"], camera, observation["target"])


def draw_target_axes(image, camera, observation):
    if observation is None:
        return image.copy()
    if observation["target"].get("type") == "asymmetric_circles":
        return draw_circles_axes(image, camera, observation)
    return draw_marker_axes(image, camera, observation)
