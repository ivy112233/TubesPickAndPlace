"""Build the station profile used by visual servoing and Grid02."""
from pathlib import Path

import numpy as np
import yaml

from ..recording.placement import recording_options
from .barcode_scan import scan_options
from .config import Config
from .grasp_settings import load_settings as load_grasp_settings, validate_settings


def load_settings(config: Config, path: Path, *, insertion_teaching: bool = False) -> dict:
    """Resolve independent cycle settings without changing existing grasp/placement profiles."""
    options = yaml.safe_load(Path(path).read_text())
    if options.get("schema_version") != 1:
        raise ValueError("Expected observation-2 cycle schema 1")
    central = config.values.get("central_grasp")
    if insertion_teaching or central:
        options["barcode_scan"] = {"enabled": False}
    settings = load_grasp_settings(config, config.path(options["grasp_settings_path"]))
    settings["cycle"] = options
    settings["speed_percent"] = settings["coarse_speed_percent"] = options["speed_percent"]
    settings["run_timeout_s"] = options["run_timeout_s"]
    # Tracking approach/resume and reseed return keep their independent speeds.
    settings["max_reprojection_px"] = settings["slot_projection_pose"]["max_reprojection_px"]
    settings["tracking_preopen_width_m"] = settings["gripper_width_m"]
    switch = settings["tracking_jaw_switch"]
    switch.update(reseed_visible_points=options["reseed"]["effective_points_threshold"],
                  maximum_reseeds=options["reseed"]["maximum_reseeds"],
                  clear_frames=options["reseed"]["confirm_frames"],
                  recovery_timeout_s=options["reseed"]["timeout_s"],
                  final_width_m=settings["gripper_width_m"])
    from .grasp_reference import grasp_context, load_grasp_reference
    from tube_sorting.common.vision.grasp.inner_rim import METHOD
    settings["mouth_detector_method"] = METHOD
    settings["target_flange_z_m"] = grasp_context(config)["flange_z_m"]
    if central:
        settings["base_rise_mm"] = central.get("base_rise_mm", 0)
        settings.pop("rack_pose")
        settings["center_marker_roi"] = central["roi"]
        # At observation 2 the central rack pitch is ~20 px. At level 3
        # adjacent rims are only ~2.5 px apart and LK can jump one slot.
        settings["lk_max_level"] = 2
        settings["grasp"]["align_width_m"] = central["align_width_m"]
        if "grip_width_m" in central:
            settings["grasp"]["grip_width_m"] = central["grip_width_m"]
        options["observation_2_path"] = central["observation_2_path"]
        options["placement_recording"]["enabled"] = False
        options["post_place_press"]["enabled"] = False
        settings["grip_flange_z_m"] = central.get("grip_flange_z_m")
        settings["grip_force_n"] = central.get("grip_force_n", settings["gripper_force_n"])
        if "grip_min_width_m" in central:
            settings["grip_min_width_m"] = central["grip_min_width_m"]
        if settings["grip_flange_z_m"] is not None:
            settings["grasp"]["descent_m"] = settings["target_flange_z_m"] - settings["grip_flange_z_m"]
    load_grasp_reference(config, settings)
    validate_settings(settings)
    place_z = options["placement_flange_z_m"]
    if (type(options["speed_percent"]) is not int or not 1 <= options["speed_percent"] <= 100
            or not np.isfinite(options["run_timeout_s"]) or options["run_timeout_s"] <= 0
            or place_z is not None and (not np.isfinite(place_z)
                                       or not 0 < place_z <= settings["transit_flange_z_m"])
            or not np.isfinite(options["release_width_m"]) or not 0 < options["release_width_m"] <= .07):
        raise ValueError("Invalid observation-2 cycle speed, timeout, placement height or release width")
    if switch["reseed_visible_points"] < config["tracking"]["minimum_visible_points"]:
        raise ValueError("Reseed threshold must cover TAPIR's minimum visible points")
    from ..pressing.placement_press import load_settings as load_press_settings
    load_press_settings(config, settings)
    for name in ("placement_descent_speed_percent", "placement_lift_speed_percent"):
        speed = options[name]
        if type(speed) is not int or not 1 <= speed <= 100:
            raise ValueError(f"Invalid {name}; expected 1..100 percent")
    above_z = options["placement_above_flange_z_m"]
    if not np.isfinite(above_z) or above_z <= 0:
        raise ValueError("Invalid placement-above flange height")
    scan_options(config, settings)
    recording_options(settings)
    return settings
