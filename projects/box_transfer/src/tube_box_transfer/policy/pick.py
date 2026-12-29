"""Single-box acquisition and command checks for the recorded table-to-P5 task."""
from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..hardware.piper_can import ARM_JOINTS
from ..motion.relative_tcp import tcp_poses
from ..placement_vision import boxes, inside


def table_boxes(image, roi):
    return [(c, b) for c, b in boxes(image) if inside(b, roi, image.shape)]


class PickTarget:
    """Acquire one source prompt. No detection or tracking is needed during rollout."""

    def __init__(self, vision, records):
        self.roi = vision["table_roi_normalized"]
        self.seconds = vision["settle_seconds"]
        self.jitter = vision["settle_jitter_px"]
        self.history = deque()
        centers = np.array([np.reshape(r["goal_xyxy"], (2, 2)).mean(0)
                            for r in records if r["split"] == "train"], np.float32)
        self.hull = cv2.convexHull(centers)
        self.last = None
        self.candidate = self.locked = None
        self.reason = "WAIT FOR ONE BOX"

    @staticmethod
    def same_box(reference, current):
        """Apply the same colour and four-pixel movement limit to selection and lock."""
        return (current is not None and reference[0] == current[0]
                and max(abs(a-b) for a, b in zip(reference[1], current[1])) <= 4)

    def update(self, stamp, image):
        if stamp == self.last:
            return self.locked
        if self.last is not None and not 0 < stamp - self.last <= .15:
            self.history.clear()
            self.locked = None
        self.last = stamp
        found = table_boxes(image, self.roi)
        self.reason = "WAIT FOR ONE BOX" if not found else "MULTIPLE BOXES"
        self.candidate = found[0] if len(found) == 1 else None
        match = None
        if self.candidate:
            color, (x, y, r, b) = self.candidate
            center = ((x+r)/2, (y+b)/2)
            if not (86 <= r-x <= 109 and 82 <= b-y <= 105):
                self.reason = "CHECK BOX SIZE / ANGLE"
            elif cv2.pointPolygonTest(self.hull, center, True) < -3.:
                self.reason = "MOVE BOX CENTER INTO BLUE AREA"
            else:
                match = self.candidate
                self.reason = "CHECKING STABILITY"
        # Cancel authorization if the object moves, changes colour or disappears.
        if match is None:
            self.locked = None
            self.history.clear()
            return None
        color, rect = match
        if self.locked:
            if self.same_box(self.locked, match):
                return self.locked
            self.locked = None
            self.history.clear()
        if self.history and color != self.history[-1][1]:
            self.history.clear()
        self.history.append((stamp,color,rect))
        while len(self.history) > 1 and stamp - self.history[1][0] >= self.seconds:
            self.history.popleft()
        if stamp - self.history[0][0] >= self.seconds:
            edges = np.array([b for _,_,b in self.history])
            middle = np.rint(np.median(edges,axis=0)).astype(int)
            centers = (edges[:,:2]+edges[:,2:])/2
            if (np.max(np.abs(edges-middle)) <= 2*self.jitter
                    and np.max(np.ptp(centers,axis=0)) <= self.jitter+1):
                self.locked = (color, tuple(map(int,middle)))
        return self.locked


class PickGuard:
    """Check joint limits and payload feedback. Use FK only for completion events."""

    P5_RADIUS_M = .006

    def __init__(self, p5, joint_limits):
        self.bounds = np.asarray([joint_limits[name] for name in ARM_JOINTS])
        self.p5 = p5
        self.p5_at_trigger = None
        self.events = {}
        self.done = False
        self.last_tick = None

    def check_joints(self, joints, label):
        q = np.asarray(joints)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError(f"{label}六轴关节角无效")
        invalid = (q < self.bounds[:, 0]) | (q > self.bounds[:, 1])
        if invalid.any():
            axis = int(np.flatnonzero(invalid)[0])
            lo, hi = np.degrees(self.bounds[axis])
            raise ValueError(f"{label} J{axis+1} 为 {np.degrees(q[axis]):.3f}°，"
                             f"超出关节限位 [{lo:.3f}°, {hi:.3f}°]")

    def check(self, arm, tick, q, width):
        if self.last_tick is not None and tick-self.last_tick > 2:
            raise TimeoutError("取盒控制拍不连续")
        self.last_tick = tick
        actual = np.asarray(arm.joints.msg, dtype=float)
        self.check_joints(actual, "实测")
        self.check_joints(q, "下发目标")
        measured = arm.gripper_width_mm()
        force = arm.grip.msg.force
        if not np.isfinite([measured, force, width]).all():
            raise ValueError("夹爪反馈或预测开度无效")

        # The policy decides when to open and close. No taught XYZ or height
        # window is required for either transition.
        if measured >= 80:
            self.events.setdefault("opened", tick)
        if "opened" not in self.events:
            return max(39.3, width)
        if width < 70:
            self.events.setdefault("grasp", tick)
        if "grasp" not in self.events:
            return width
        if "held" not in self.events:
            if width <= 54 and 51 <= measured <= 57.5 and force < -.25:
                self.events["held"] = tick
            else:
                return max(50., width)
        if not 51 <= measured <= 57.5 or force >= -.15:
            raise ValueError("夹持开度或受力异常，停止搬运")

        xyz, quat = tcp_poses(actual[None, :])
        if xyz[0, 2] >= .19:
            self.events.setdefault("lifted", tick)
        distance = np.linalg.norm(xyz[0] - self.p5.xyz_m)
        if distance <= self.P5_RADIUS_M:
            self.events["p5"] = tick
            self.done = True
            # Orientation is a diagnostic only. End on the first in-range TCP sample.
            rotation = Rotation.from_quat(quat[0]).inv() * Rotation.from_quat(self.p5.quat_xyzw)
            self.p5_at_trigger = dict(position_error_mm=float(distance * 1000),
                                      orientation_error_deg=float(np.degrees(rotation.magnitude())))
        return 50.
