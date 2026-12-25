"""Geometry shared by ACT relative-TCP training and execution."""
import numpy as np
from scipy.spatial.transform import Rotation

from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh
from tube_box_transfer.motion.tool import TCP_TRANSLATION_M


REPRESENTATION = "relative_tcp"
SPEC = dict(translation="p_target - p_anchor in base_link, metres",
            rotation="rotvec(R_anchor.inv() * R_target), radians",
            gripper="absolute commanded width, metres",
            anchor="FK(observations/qpos[t, :6]), fixed for the whole action chunk",
            target="FK(action[t+k, :6])", robot="piper_x", flange_to_tcp_m=list(TCP_TRANSLATION_M))


def tcp_poses(joints):
    """Return TCP positions and xyzw quaternions using the station's SDK model."""
    mdh = get_mdh("piper_x")
    unique, inverse = np.unique(np.asarray(joints, dtype=np.float64), axis=0, return_inverse=True)
    poses = np.asarray([fk_from_mdh(mdh, q.tolist()) for q in unique])
    rot = Rotation.from_euler("xyz", poses[:, 3:])
    xyz = poses[:, :3] + rot.apply(TCP_TRANSLATION_M)
    return xyz[inverse], rot.as_quat()[inverse]


def decode_chunk(chunk, measured_joints):
    """Restore every pose in this chunk against its own query's fixed TCP."""
    xyz, quat = tcp_poses(np.asarray(measured_joints)[None, :])
    rotations = Rotation.from_quat(quat[0]) * Rotation.from_rotvec(chunk[:, 3:6])
    return np.column_stack((xyz[0] + chunk[:, :3], rotations.as_quat(), chunk[:, 6]))


def mean_target(poses, weights):
    """ACT temporal weights on absolute base positions, SO(3) rotations and jaw widths."""
    xyz = np.average(poses[:, :3], axis=0, weights=weights)
    rotation = Rotation.from_quat(poses[:, 3:7]).mean(weights=weights)
    return np.r_[xyz, rotation.as_quat(), np.average(poses[:, 7], weights=weights)]


def incremental_y_target(plans, tick, measured_y):
    """Average the last eight plans' predicted Y increments for this control interval."""
    increments = []
    for origin, plan in reversed(plans):
        age = tick - origin
        if age >= 8:
            break
        previous = measured_y if age == 0 else plan[age-1, 1]
        increments.append(plan[age, 1] - previous)
    return measured_y + np.mean(increments)


class PushYAggregation:
    """One white-table trial from P5. Use feedback for push and predictions for withdrawal."""

    def __init__(self, *, restore_position=False):
        self.events = {}
        self.restore_position = restore_position
        self._last_tick = None
        self._consecutive = 0
        self._withdraw_count = 0
        self._withdraw_tick = None

    def update(self, tick, y, z, width):
        """Return the feedback-based push weight, before the optional withdrawal transition."""
        if "push" in self.events:
            return min(1., (tick - self.events["push"] + 1) / 8)

        if "release" not in self.events:
            event, ready = "release", width >= .070 and y >= .250
        elif "close" not in self.events:
            event, ready = "close", width <= .010 and y <= .230
        else:
            # Expert contact Y is 233.2 mm. Retain position control up to contact.
            event, ready = "push", .025 <= width <= .055 and y >= .234

        ready = ready and .095 <= z <= .150
        if tick - 1 != self._last_tick or not ready:
            self._consecutive = 0
        self._last_tick = tick
        if ready:
            self._consecutive += 1
        if self._consecutive == 3:
            self.events[event] = tick
            self._consecutive = 0
            if event == "push":
                return 1 / 8
        return 0.

    def apply(self, target, plans, tick, measured_xyz, width):
        """Update only the Y component of the ordinary temporal ensemble in place."""
        weight = self.update(tick, measured_xyz[1], measured_xyz[2], width)
        if not weight:
            return
        y = measured_xyz[1]
        incremental = incremental_y_target(plans, tick, y)
        if self.restore_position and weight == 1:
            if "withdraw" not in self.events:
                origin, latest = plans[-1]
                retreat = (origin == tick and len(latest) >= 50 and incremental < y
                           and latest[0, 1] < y and latest[7, 1] < y
                           and latest[49, 1] < y - .005)
                if self._withdraw_tick != tick - 1 or not retreat:
                    self._withdraw_count = 0
                self._withdraw_tick = tick
                if retreat:
                    self._withdraw_count += 1
                if self._withdraw_count == 8:
                    self.events["withdraw"] = tick
            if "withdraw" in self.events:
                start = self.events["withdraw"]
                # Leave the other components' history intact. Pre-switch Y proposals
                # can still point forward even when every new plan calls for retreat.
                if plans[0][0] < start:
                    positions = [plan[tick - origin, 1] for origin, plan in plans if origin >= start]
                    target[1] = np.average(positions, weights=np.exp(-.01*np.arange(len(positions))))
                weight = max(0., 1 - (tick - start + 1)/8)
        target[1] = (1 - weight) * target[1] + weight * incremental
