"""Pure modified-DH Piper model: no SDK, CAN factory or device allocation."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..recording.storage import fingerprint
from ..workflow.types import finite_vector


class PiperModel:
    backend = "physical"

    def __init__(self, config):
        self.mdh = np.asarray(config["arm"]["mdh"], dtype=float)
        if self.mdh.shape != (6, 4) or not np.isfinite(self.mdh).all():
            raise ValueError("Piper MDH must contain six [d, a, alpha, theta_offset] rows")
        self.model_hash = fingerprint(self.mdh)

    def fk(self, joints):
        q = finite_vector(joints, 6, "joints")
        result = np.eye(4)
        for angle, (d, a, alpha, offset) in zip(q, self.mdh):
            ca, sa = np.cos(alpha), np.sin(alpha)
            ct, st = np.cos(angle+offset), np.sin(angle+offset)
            link = np.array([[ct,-st,0,a], [ca*st,ca*ct,-sa,-sa*d],
                             [sa*st,sa*ct,ca,ca*d], [0,0,0,1]])
            result = result@link
        return np.r_[result[:3, 3], Rotation.from_matrix(result[:3, :3]).as_euler("xyz")]
