"""Central rack only. Fixed table, robot base raised relative to the old teaching."""
import numpy as np

from tube_sorting.common.kinematics.model import PiperModel
from tube_sorting.common.motion.service import Transport, linear_samples

BASE_RISE_MM = 13
# Candidate views for an arm base moved 75 mm towards the rack (+X).
SURVEY_X_SHIFT_MM = -50
GRASP_VIEW_X_SHIFT_MM = -65
# Raise the wrist 3 mm above the base-compensated grasp pose for tube clearance.
SERVO_Z_M = (250 - BASE_RISE_MM + 3) / 1000
GRIP_Z_MM = 233 - BASE_RISE_MM
ALIGN_Z_M = (270 - BASE_RISE_MM) / 1000
# Complete lateral compensation above the neighbouring mouths on the raised base.
XY_ALIGN_Z_M = .274
HOVER_Z_MM = 290 - BASE_RISE_MM
MIN_TRANSFER_Z_M = HOVER_Z_MM / 1000


def pixel_context_matches(saved, current, key, original_mm):
    """Only allow an old pixel reference at exactly the same camera-to-table height."""
    if saved == current:
        return True
    return (current[key] == (original_mm - BASE_RISE_MM) / 1000
            and saved == {**current, key: original_mm / 1000})


def observation_target(config, saved, pose_key, *, x_shift_mm: int = 0) -> dict:
    """Translate a validated legacy pose once and solve the joints on its original branch."""
    original = np.array(saved[pose_key], float)
    pose = original.copy()
    pose[0] += x_shift_mm / 1000
    pose[2] -= BASE_RISE_MM / 1000
    joints = saved["joint_rad"]
    ik = Transport(PiperModel(config), config).ik
    # Trace the IK branch offline. Only the final joint target is used by MoveJ.
    samples = linear_samples(original, pose, config["transport"]["path_step_m"]) if x_shift_mm else [pose]
    for point in samples:
        joints = ik.solve(point, [joints], continuity_seed=joints)
    return {pose_key: pose.tolist(), "joint_rad": joints.tolist(), "gripper_width_m": saved["gripper_width_m"]}


def grasp_observation_target(config, saved, path):
    # A newly supplied custom observation file already contains actual base coordinates.
    if "central_grasp" in config.values and path.resolve() == config.path("data/grasp_observation_2.json"):
        shift = config["central_grasp"].get("observation_x_shift_mm", 0)
        return observation_target(config, saved, "flange_pose_m_rad", x_shift_mm=shift)
    return saved
