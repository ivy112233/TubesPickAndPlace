"""Shared grasp parameters and validation. No control loop or camera ownership."""
from pathlib import Path

import numpy as np
import yaml

from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.calibration.camera.transforms import from_pose
from tube_sorting.common.vision.grasp.jaw_switch import DEFAULTS as JAW_SWITCH_DEFAULTS, validate_switch_options
from tube_sorting.common.vision.grasp.rim import validate_options
from .slot_approach_common import load_settings as load_observation_settings
from .servo_settings import validate_control_options
from .types import finite_vector


def load_settings(config, path):
    """Resolve the unchanged observation settings, then independent grasp values."""
    values = yaml.safe_load(Path(path).read_text())
    if values.get("schema_version") != 1:
        raise ValueError("Expected grasp-only settings schema 1")
    if set(values["approach"]) != {"target_flange_z_m", "gripper_width_m"}:
        raise ValueError("Grasp approach may override only flange height and jaw width")
    base_path = config.path(values["observation_settings_path"])
    settings = load_observation_settings(base_path)
    settings.update(values["approach"])
    settings["projection_flange_rpy_rad"] = list(settings["target_flange_rpy_rad"])
    # The source pixel reference belongs to the source grasp orientation,
    # not the independent right-box empty-slot/placement orientation.
    settings["target_flange_rpy_rad"] = list(config["rack_teaching"]["boxes"]["1"]["diagonal_rpy"])
    settings["source_rpy_source"] = "run_profile.rack_teaching.boxes.1.diagonal_rpy"
    # Placement options are never executed or used as an alignment reference.
    settings["servo"] = {"enabled": False, "capture_timeout_s": 10.}
    settings["placement_demo"] = {"enabled": False}
    settings["grasp"] = values["grasp"]
    settings["detector"] = values["detector"]
    settings["tracking_jaw_switch"] = values.get("tracking_jaw_switch", dict(JAW_SWITCH_DEFAULTS))
    settings["observation_settings_source"] = file_reference(base_path)
    validate_settings(settings)
    return settings


def validate_settings(settings):
    """Validate all new motion budgets before camera/CAN allocation."""
    validate_options(settings["detector"])
    validate_switch_options(settings["tracking_jaw_switch"])
    rpy = finite_vector(settings["target_flange_rpy_rad"], 3, "source grasp RPY")
    if from_pose([0, 0, 0, *rpy])[2, 2] > -.98:
        raise ValueError("Source teaching must keep the jaws approximately downward")
    if "center_marker_roi" in settings:
        if settings.get("rack_pose") is not None or settings.get("slot_projection_pose", {}).get("marker_id") != 4:
            raise ValueError("Central grasp uses only ID4")
    elif (settings.get("rack_pose", {}).get("required_ids") != [4, 3]
            or settings.get("slot_projection_pose", {}).get("marker_id") != 4):
        raise ValueError("Grasp uses the unchanged dual occupancy / left slot pose roles")
    if set(settings["grasp"]) - {
            "setpoint_px", "reference_status", "pixel_to_base_axes", "kp_m_per_px", "kd_m_s_per_px",
            "minimum_step_m", "consecutive_aligned", "minimum_response_m", "minimum_response_fraction",
            "response_scale", "maximum_no_response", "maximum_recoveries", "capture_timeout_s", "capture_window_s",
            "rollback_response_wait_s", "rollback_response_max_samples",
            "rollback_minimum_distance_m", "rollback_response_floor_m",
            "near_target_px", "near_target_max_step_m", "near_target_max_scale",
            "prealignment_tolerance_px", "tolerance_px", "align_width_m", "grip_width_m",
            "descent_m", "lift_m", "maximum_steps", "final_steps", "maximum_step_m",
            "fine_error_px", "fine_step_m", "final_maximum_step_m", "final_travel_m",
            "maximum_travel_m", "start_error_px", "speed_percent",
            "descent_speed_percent", "lift_speed_percent", "timeout_s", "live_preview",
            "tracking_startup_timeout_s", "tracking_warmup_frames",
            "tracking_high_above_approach_m", "high_speed_percent", "approach_speed_percent"}:
        raise ValueError("Unknown grasp setting")
    g = settings["grasp"]
    target = finite_vector(g["setpoint_px"], 2, "source pixel setpoint")
    if np.any(target < 0) or target[0] >= 640 or target[1] >= 480:
        raise ValueError("Source setpoint is outside 640x480")
    validate_control_options(g)
    window = g.get("capture_window_s", .8)
    if not np.isfinite(window) or not .2 <= window <= 2.:
        raise ValueError("Invalid grasp stationary capture window")
    if not np.array_equal(g["pixel_to_base_axes"], [[0, -1], [-1, 0]]):
        raise ValueError("Grasp PD must use box2 directions: X=-v, Y=-u")
    if not g["minimum_step_m"] <= min(g["fine_step_m"], g["final_maximum_step_m"]):
        raise ValueError("Grasp minimum step exceeds the fine-stage cap")
    for key in ("prealignment_tolerance_px", "tolerance_px", "descent_m", "lift_m",
                "maximum_step_m", "fine_step_m", "fine_error_px", "final_maximum_step_m",
                "final_travel_m", "maximum_travel_m", "start_error_px", "timeout_s",
                "tracking_startup_timeout_s", "tracking_high_above_approach_m", "capture_timeout_s"):
        if not np.isfinite(g[key]) or g[key] <= 0:
            raise ValueError(f"Invalid positive grasp.{key}")
    for key, maximum in (("maximum_steps", 1000), ("final_steps", 1000),
                         ("speed_percent", 100), ("descent_speed_percent", 100),
                         ("lift_speed_percent", 100), ("tracking_warmup_frames", 1000),
                         ("high_speed_percent", 100), ("approach_speed_percent", 100)):
        if type(g[key]) is not int or not 1 <= g[key] <= maximum:
            raise ValueError(f"Invalid integer grasp.{key}")
    widths = [settings["gripper_width_m"], g["align_width_m"], g["grip_width_m"]]
    valid_widths = (0 < widths[2] <= widths[1] <= .07 and 0 < widths[0] <= .07
                    if "tracking_preopen_width_m" in settings else 0 < widths[2] <= widths[1] < widths[0] <= .07)
    if not np.isfinite(widths).all() or not valid_widths:
        raise ValueError("Grasp widths must decrease within 0..70 mm")
    z = settings["target_flange_z_m"]
    if not z < z + g["tracking_high_above_approach_m"] < .6:
        raise ValueError("Grasp tracking high pose must be above alignment and below 0.6 m")
    if (not np.isfinite(z) or not 0 < g["descent_m"] < z
            or settings["transit_flange_z_m"] < z):
        raise ValueError("Invalid flange alignment/descent/transit heights")
    if g["tolerance_px"] > g["prealignment_tolerance_px"]:
        raise ValueError("Fine alignment tolerance exceeds prealignment")
    if settings.get("placement_demo", {}).get("enabled") or settings.get("servo", {}).get("enabled"):
        raise ValueError("Placement must be disabled in the grasp-only workflow")
