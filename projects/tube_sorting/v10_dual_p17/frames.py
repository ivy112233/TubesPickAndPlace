"""Height conventions and transforms at the V10.2 / station boundary."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ppo.policy_io import ga, require, tool_xyz
from scipy.optimize import root
from scipy.spatial.transform import Rotation
from v5_dual.route import planes, turn
from v5_dual.servo import STROKE, stream_delta

from .policy import PROFILE, Order

PICK_MM = (20.0, 11.0, 0.0)
PLACE_MM = (59.0, 37.0, 30.6)
RELEASE_OFFSET_M = 0.00013  # Existing release lead in the local jaw frame.


def descent_bias_mm(filename: str = "pick_tracking.json") -> float:
    """Constant minimizing the worst absolute stop error in the recorded set."""
    samples = json.loads(Path(__file__).with_name(filename).read_bytes())["samples"]
    errors = [r["settled_z_mm"] - r["target_z_mm"] for r in samples]
    return (max(errors) + min(errors)) / 2


DESCENT_BIAS_MM = descent_bias_mm()
PLACE_BIAS_MM = descent_bias_mm("place_reference.json")


@dataclass(frozen=True)
class Planes:
    levels_mm: np.ndarray
    flange_m: np.ndarray
    low: bool

    @classmethod
    def station(cls, reg, profile: dict, low: bool = False) -> Planes:
        # Preserve the taught lower boundary and V5's fixed 0.32 mm translation.
        z = planes(reg, profile)
        levels = np.array([PICK_MM, PLACE_MM])
        z[0] = z[0, 2] + levels[0] * 0.001
        if low:
            levels[1, 0] = PROFILE["low_mm"]
            z[1, 0] += (levels[1, 0] - PLACE_MM[0]) * 0.001
        return cls(levels, z, low)

    def error_mm(self, part: int, k: int, pose: np.ndarray) -> float:
        # Difference of two FLANGE readings in the same pose convention.
        return float(1000 * (self.flange_m[part, k] - pose[2]))

    def height_mm(self, part: int, k: int, pose: np.ndarray) -> float:
        return float(self.levels_mm[part, k] - self.error_mm(part, k, pose))

    def memory(
        self, order: Order, targets_m: np.ndarray, pose: np.ndarray, part: int, k: int
    ) -> np.ndarray:
        delta = (targets_m[part] - tool_xyz(pose)[:2]) * 1000
        local = turn(order.pair[part])[:2, :2].T @ delta
        return order.memory(part, k, np.r_[local, self.error_mm(part, k, pose)])

    def correction(
        self,
        part: int,
        k: int,
        pose: np.ndarray,
        action_mm: np.ndarray,
        rotation: np.ndarray,
        *,
        straight_pick: bool = False,
        straight_place: bool = False,
    ) -> dict:
        levels = self.levels_mm[part]
        target = levels[k + 1] if k < 2 else (29.8 if part else 0.0)
        height = self.height_mm(part, k, pose)
        # Tracking feed-forward belongs to the descent command, never to
        # the recorded pose, GRU context, or the three confirmation tests.
        bias = DESCENT_BIAS_MM if straight_pick and part == 0 and k == 1 else 0.0
        if straight_place and part == 1 and k == 1:
            bias = PLACE_BIAS_MM
        delta = rotation @ action_mm
        delta[2] -= bias
        step = stream_delta(delta, levels[k], target, height, 0.26)
        dz = height + step[2] - target
        xy = tool_xyz(pose)[:2] + 0.001 * step[:2]
        result = {
            "base_xy_mm": step[:2],
            "descent_bias_mm": bias,
            "dz_mm": dz,
            "target_xy_m": xy,
            "target_z_m": self.flange_m[part, min(k + 1, 2)] + 0.001 * dz,
        }
        if part == 1 and k == 2:
            # Existing station lead / immersion offsets END at release. No press offset.
            result.update(
                target_xy_m=xy - 0.00022 * rotation[:2, 0],
                insert_xy_m=xy - RELEASE_OFFSET_M * rotation[:2, 0],
            )
        return result


def j4_margin_mm(cfg, reg, start, part: int) -> float:
    """J4 surface above the source carry plane or destination K0 correction envelope."""
    model = ga.PiperModel(cfg)
    yaw = np.arctan2(turn(reg.pair[part])[1, 0], turn(reg.pair[part])[0, 0])
    goal = np.r_[reg.centres[part], reg.carry_m, -np.pi, 0.0, yaw]
    orientation = Rotation.from_euler("xyz", goal[3:])
    q = ga.Transport(model, cfg).ik.solve(goal, [start.q]).copy()
    free = [0, 1, 2, 4, 5]
    q[3] = cfg["arm"]["joint_limits_rad"][3][1]

    def forward(angles):
        p = model.fk(angles)
        error = (Rotation.from_euler("xyz", p[3:]) * orientation.inv()).as_rotvec()
        return np.r_[p[:3], error]

    def surface(xy):
        def error(x):
            q[free] = x
            p = forward(q)
            return np.r_[p[:2] - xy, p[3:]]

        result = root(error, q[free])
        require(result.success, result.message)
        q[free] = result.x
        return model.fk(q)[2]

    top = surface(goal[:2])
    if part == 0:
        return float(1000 * (top - goal[2]))
    # Centred difference of station FK for the same J4 support direction.
    epsilon = np.cbrt(np.finfo(float).eps)
    jac = np.array(
        [(forward(q + e) - forward(q - e)) / (2 * epsilon) for e in np.eye(6) * epsilon]
    ).T
    direction = np.linalg.inv(jac)[3, :2]
    radial, axial = STROKE[3]
    edge = goal[:2] + 0.001 * radial * direction / np.linalg.norm(direction)
    return float(1000 * (surface(edge) - goal[2]) - axial)
