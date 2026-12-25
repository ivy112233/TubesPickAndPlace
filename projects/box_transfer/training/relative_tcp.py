"""ACT action chunks anchored at the TCP of the current measured joint state."""
import numpy as np
from scipy.spatial.transform import Rotation

from tube_box_transfer.motion.relative_tcp import REPRESENTATION, SPEC, tcp_poses


def add_relative_chunks(episode, horizon, *, keep_tcp_x=False, first_offset=0):
    """Store all valid training labels and clip padded goals to the last command."""
    action = episode["action"]
    count = len(action)
    xyz, quat = tcp_poses(np.concatenate((episode["qpos"][:, :6], action[:, :6])))
    if keep_tcp_x:
        episode["tcp_x_m"] = xyz[:count, 0:1].astype(np.float32)
    anchor = Rotation.from_quat(quat[:count]).inv()
    future_rot = Rotation.from_quat(quat[count:])
    chunks = np.empty((count, horizon, 7), dtype=np.float32)
    for k in range(horizon):
        idx = np.clip(np.arange(count) + k + first_offset, 0, count - 1)
        chunks[:, k, :3] = xyz[count + idx] - xyz[:count]
        chunks[:, k, 3:6] = (anchor * future_rot[idx]).as_rotvec()
        chunks[:, k, 6] = action[idx, 6]
    if not np.isfinite(chunks).all():
        raise ValueError("Non-finite relative TCP training label")
    episode["relative_chunks"] = chunks
    episode["relative_first_offset"] = first_offset


def valid_labels(episode):
    chunks = episode["relative_chunks"]
    indices = np.arange(len(chunks))[:, None] + np.arange(chunks.shape[1]) + episode.get("relative_first_offset", 0)
    valid = (indices >= 0) & (indices < len(chunks))
    return chunks[valid]
