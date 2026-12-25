"""Check shared servo and placement settings without importing either controller."""
import numpy as np


def validate_control_options(options):
    """Validate gains, signed axes and bounded response recovery before IO."""
    for key in ("kp_m_per_px", "kd_m_s_per_px", "maximum_step_m", "minimum_step_m",
                "minimum_response_m", "response_scale"):
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"Invalid servo {key}")
    for key in ("maximum_no_response", "maximum_recoveries", "consecutive_aligned"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"Invalid servo {key}")
    if not 0 < options["minimum_response_fraction"] <= 1 or not 1 < options["response_scale"] <= 3:
        raise ValueError("Invalid response limits")
    if not options["minimum_response_m"] < options["minimum_step_m"] <= options["maximum_step_m"] <= .005:
        raise ValueError("Servo step bounds are invalid")
    if "rollback_response_wait_s" in options:
        wait = options["rollback_response_wait_s"]
        samples = options.get("rollback_response_max_samples")
        if (not np.isfinite(wait) or not 0 < wait <= 3.
                or type(samples) is not int or not 1 <= samples <= 10):
            raise ValueError("Invalid rollback response wait budget")
    if "rollback_minimum_distance_m" in options:
        minimum = options["rollback_minimum_distance_m"]
        floor = options.get("rollback_response_floor_m", np.nan)
        if (not np.isfinite(minimum) or not 0 < minimum <= options["minimum_step_m"]
                or not np.isfinite(floor) or not 0 < floor <= options["minimum_response_m"]
                or floor >= minimum):
            raise ValueError("Invalid small rollback response limits")
    if "near_target_min_step_m" in options:
        floor = options["near_target_min_step_m"]
        if ("near_target_px" not in options or type(floor) not in (int, float)
                or not options["minimum_response_m"] < floor <= options["minimum_step_m"]):
            raise ValueError("Invalid near_target_min_step_m")
    if "near_target_px" in options:
        for key in ("near_target_px", "near_target_max_step_m", "near_target_max_scale"):
            if not np.isfinite(options.get(key, np.nan)) or options[key] <= 0:
                raise ValueError(f"Invalid servo {key}")
        if (options["near_target_px"] < options.get("tolerance_px", 0)
                or not options["minimum_step_m"] <= options["near_target_max_step_m"] <= options["maximum_step_m"]
                or not 1 <= options["near_target_max_scale"] <= options["maximum_step_m"] / options["minimum_step_m"]):
            raise ValueError("Invalid near-target step limits")
    mapping = np.asarray(options["pixel_to_base_axes"], float)
    if (mapping.shape != (2, 2) or not np.isin(mapping, [-1., 0., 1.]).all()
            or not np.array_equal(abs(mapping).sum(axis=0), [1, 1])
            or not np.array_equal(abs(mapping).sum(axis=1), [1, 1])):
        raise ValueError("Expected a signed axis permutation, not a Jacobian")


def validate_options(options):
    """Reject nonfinite gains and unbounded recovery before enabling hardware."""
    validate_control_options(options)
    if type(options.get("central_geometric_first_step", False)) is not bool:
        raise ValueError("Invalid central_geometric_first_step")
    if options.get("central_geometric_first_step") and "near_target_px" not in options:
        raise ValueError("Geometric first step requires a near-target band")
    for key in ("maximum_travel_m", "timeout_s", "capture_timeout_s", "tolerance_px"):
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"Invalid servo {key}")
    for flag in ("reuse_arrival_view", "rolling_stationary", "consistent_recheck"):
        if type(options.get(flag, False)) is not bool:
            raise ValueError(f"Invalid {flag}")
    if "geometric_reserve_px" in options and not (
            options["tolerance_px"] <= options["geometric_reserve_px"] <= options["near_target_px"]):
        raise ValueError("Invalid geometric reserve")
    window = options.get("capture_window_s", .8)
    if not np.isfinite(window) or not .2 <= window <= 2.:
        raise ValueError("Invalid servo capture window")
    confirmation_window = options.get("confirmation_window_s", window)
    if not np.isfinite(confirmation_window) or not .2 <= confirmation_window <= window:
        raise ValueError("Invalid servo confirmation window")
    if options.get("rolling_stationary") and (
            "capture_joint_span_rad" not in options or window < .6 or confirmation_window >= window):
        raise ValueError("Rolling capture requires separate full and confirmation windows and a joint limit")
    joint_span = options.get("capture_joint_span_rad", .002)
    if not np.isfinite(joint_span) or joint_span <= 0:
        raise ValueError("Invalid servo capture joint span")
    if type(options["maximum_steps"]) is not int or options["maximum_steps"] < 1:
        raise ValueError("Invalid servo maximum_steps")
    if not .005 <= options["maximum_travel_m"] <= .03:
        raise ValueError("Servo displacement bounds are invalid")
    if type(options["speed_percent"]) is not int or not 1 <= options["speed_percent"] <= 100:
        raise ValueError("Invalid servo speed")
    stability = options.get("alignment_stability_px", 1.)
    if not np.isfinite(stability) or stability <= 0:
        raise ValueError("Invalid alignment stability limit")


def validate_demo(settings):
    demo = settings.get("placement_demo", {})
    if not demo.get("enabled", False):
        return
    if not settings.get("servo", {}).get("enabled", False):
        raise ValueError("Placement demo requires enabled alignment servo")
    widths = [demo["gripper_width_m"], demo["loading_gripper_width_m"]]
    if (not np.isfinite(widths).all() or not 0 <= widths[0] < widths[1] <= .07
            or not np.isfinite(demo["return_flange_z_m"])
            or not 0 < settings["target_flange_z_m"]
            <= demo["return_flange_z_m"] <= settings["transit_flange_z_m"]):
        raise ValueError("Invalid load-return demonstration settings")
