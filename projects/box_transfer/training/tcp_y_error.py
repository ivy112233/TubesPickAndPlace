"""Signed remaining push distance in base_link, shared by V8-C training and inference."""
import torch

from relative_tcp import tcp_poses


def remaining_mm(qpos, goal_uv, coef_mm, contact_xyz_coef_mm=None):
    """Full-resolution D455 coordinates normalized to [0,1]. Coefficients absorb the contact offset."""
    if qpos.ndim != 2 or qpos.size(1) != 7 or goal_uv.shape != (len(qpos), 2) or coef_mm.shape != (3,):
        raise ValueError("Expected measured joints and width, D455 center and three affine coefficients")
    joints = qpos[:, :6].detach().cpu().numpy()
    actual = qpos.new_tensor(tcp_poses(joints)[0] * 1000)
    target = coef_mm[0] + (goal_uv * coef_mm[1:]).sum(-1)
    remaining = target - actual[:, 1]
    if contact_xyz_coef_mm is None:
        return remaining
    if contact_xyz_coef_mm.shape != (3, 3):
        raise ValueError("Expected affine D455 to contact XYZ calibration")
    # Elementwise to avoid TF32 rounding of millimetre coordinates.
    xyz = contact_xyz_coef_mm[0] + (goal_uv[:, :, None] * contact_xyz_coef_mm[1:]).sum(1)
    return torch.cat((remaining[:, None], xyz - actual), dim=1)


def error_feature(mm):
    # Keep the sign and a high resolution near zero without clipping long pushes.
    return torch.asinh(mm / 5.)
