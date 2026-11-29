"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

import numpy as np

def fixed_setpoint_response(config, tcp_pose, image_shape, fixed_gripper):
    """Convert legacy gripper-minus-target response to target displacement."""
    binding = config.get("fixed_jacobian_setpoint_binding")
    if not binding or fixed_gripper is None:
        return None
    if config.get("runtime_camera_serial") != binding["camera_serial"]:
        return None
    if list(image_shape[:2]) != list(binding["image_shape_hw"]):
        return None
    if abs(config.get("runtime_gripper_width_m", -1) - binding["gripper_width_m"]) > 0.0001:
        return None
    rpy = np.asarray(tcp_pose[3:])
    delta = (rpy - np.asarray(binding["rpy_rad"]) + np.pi) % (2 * np.pi) - np.pi
    if np.linalg.norm(delta) > 0.015:
        return None
    if abs(float(tcp_pose[2]) - config["fixed_jacobian_reference_z_m"]) > config["fixed_jacobian_z_tolerance_m"]:
        return None
    # Legacy samples = delta(gripper - target). With a fixed gripper this
    # is minus the observed target displacement used by setpoint mode.
    return -np.asarray(config["fixed_jacobian_px_per_m"], dtype=np.float64)


