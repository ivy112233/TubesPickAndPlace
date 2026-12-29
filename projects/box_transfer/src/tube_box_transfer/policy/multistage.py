"""Causal feedback routing shared by replay and the supervised V1/V2 trials."""
from collections import deque
import logging

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..placement_vision import inside, lid_contours

logger = logging.getLogger(__name__)

# A stage owns its predictions until a transition. Open and clear are non-policy states.
ORDER = ("carry", "open", "reposition", "push", "clear", "done")
TIMEOUT = dict(carry=900, open=60, reposition=900, push=450, clear=180)
# Require a longer stable pose before releasing or taking up contact. At 30 Hz
# the 3-frame check alone fired 7–20 and 9–34 ticks early on the training set.
CONFIRM = dict(carry=6, open=3, reposition=12, push=3, clear=3)


class PlacementFSM:
    """Causal stage selection from feedback, without demonstration timestamps."""
    timeouts = TIMEOUT

    def __init__(self, reference, goal_uv_px):
        self.goal = np.asarray(goal_uv_px, dtype=float)
        self.x, self.end_y = np.r_[1., self.goal] @ np.asarray(reference["coef_mm"])
        if not np.isfinite([self.x, self.end_y]).all():
            raise ValueError("Non-finite goal")
        self.reference = reference
        self.stage = "carry"
        self.entries = {"carry": 0}
        self.positions = deque(maxlen=6)
        self.last_tick = -1
        self.closed = False
        self.opened_tick = None
        self.count = 0
        self.peak_y = None
        self.reason = None

    def _enter(self, stage, tick):
        self.stage = stage
        self.entries[stage] = tick
        self.count = 0
        self.positions.clear()
        return stage

    def _observe(self, tick, xyz_mm, quat, width_mm):
        if self.stage in ("done", "stopped"):
            return self.stage
        if (tick != self.last_tick + 1 or not np.isfinite(np.r_[xyz_mm, quat, width_mm]).all()
                or not np.isclose(np.linalg.norm(quat), 1., atol=1e-4)):
            self.reason = "invalid_feedback"
        elif tick - self.entries[self.stage] >= self.timeouts[self.stage]:
            self.reason = "timeout_" + self.stage
        if self.reason:
            return self._enter("stopped", tick)
        self.last_tick = tick
        self.positions.append(np.array(xyz_mm))

    def step(self, tick, xyz_mm, quat, width_mm, center_px=None):
        """Return a policy name, a scripted state, done, or stopped for this observation."""
        terminal = self._observe(tick, xyz_mm, quat, width_mm)
        if terminal:
            return terminal
        quiet = len(self.positions) == 6 and np.ptp(self.positions, axis=0).max() <= .6
        x, y, z = xyz_mm

        def aligned(key):
            pose = self.reference[key]
            delta = Rotation.from_quat(pose["quat"]).inv() * Rotation.from_quat(quat)
            return (abs(x-self.x) <= 6 and np.max(abs(np.array([y, z])-pose["yz_mm"])) <= 2
                    and delta.magnitude() <= np.deg2rad(3))

        # The arm may still advance after the stop decision. Measure withdrawal
        # from the furthest observed position, not the transition position.
        if self.stage in ("push", "clear"):
            self.peak_y = y if self.peak_y is None else max(self.peak_y, y)

        if self.stage == "carry":
            ready = quiet and 45 <= width_mm <= 60 and aligned("release")
        elif self.stage == "open":
            ready = width_mm >= 87
        elif self.stage == "reposition":
            self.closed |= width_mm <= 10
            ready = self.closed and quiet and 35 <= width_mm <= 45 and aligned("contact")
        elif self.stage == "push":
            # Do not infer completion from elapsed time or the predicted trajectory.
            ready = (center_px is not None and np.max(abs(self.goal-center_px)) <= 3
                     and abs(y-self.end_y) <= 3 and 35 <= width_mm <= 45)
        else:
            ready = quiet and self.peak_y - y >= 42
        self.count = self.count + 1 if ready else 0
        if self.count == CONFIRM[self.stage]:
            return self._enter(ORDER[ORDER.index(self.stage)+1], tick)
        return self.stage


def push_progress(y_mm, peak_mm, goal_mm):
    """Two causal ACT observations. Preserve resolution close to the turning point."""
    delta = np.stack([goal_mm - y_mm, peak_mm - y_mm], axis=-1)
    return np.arcsinh(delta / 5.).astype(np.float32)


class EventFSM(PlacementFSM):
    """V2 observes handoffs. Predictions own release, push reversal and retreat."""
    timeouts = dict(carry=TIMEOUT["carry"], reposition=TIMEOUT["reposition"],
                    push=TIMEOUT["push"] + TIMEOUT["clear"])

    def __init__(self, reference, goal_uv_px):
        super().__init__(reference, goal_uv_px)
        self.positions = deque(maxlen=16)

    @staticmethod
    def requests_open(jaw_m):
        return jaw_m >= .070

    def supported(self, xyz_mm):
        # Geometric proxy at this station. No upper Y cutoff at the table edge.
        y, z = self.reference["release"]["yz_mm"]
        return bool(xyz_mm[1] >= y - 2 and abs(xyz_mm[2] - z) <= 2)

    def step(self, tick, xyz_mm, quat, width_mm, center_px=None):
        terminal = self._observe(tick, xyz_mm, quat, width_mm)
        if terminal:
            return terminal
        y = float(xyz_mm[1])
        if self.stage == "carry":
            if self.opened_tick is None and width_mm >= 87:
                self.opened_tick = tick
            if self.opened_tick is not None and width_mm >= 80 and y <= self.reference["exit_y_mm"] + 2:
                return self._enter("reposition", tick)
        elif self.stage == "reposition":
            self.closed |= width_mm <= 10
            if self.closed and 35 <= width_mm <= 45 and y >= self.reference["contact"]["yz_mm"][0] - 1:
                self.start_y = self.peak_y = y
                return self._enter("push", tick)
        else:
            self.peak_y = max(self.peak_y, y)
            # Detect a completed motion, independently of the goal or push length.
            if (self.peak_y - self.start_y >= 70 and self.peak_y - y >= 15
                    and len(self.positions) == self.positions.maxlen
                    and np.ptp(self.positions, axis=0).max() <= 2):
                return self._enter("done", tick)
        return self.stage


def table_center(frame, roi):
    # Use the raw camera, never the synthetic rectangle drawn for ACT.
    found = [c for _, b, c in lid_contours(frame) if inside(b, roi, frame.shape)]
    if len(found) == 1:
        # A small protrusion at the gripper can move a bounding edge several
        # pixels. Use the area centroid in the rectangle's pixel-edge convention.
        m = cv2.moments(found[0])
        if m["m00"] > 0:
            return np.array([m["m10"], m["m01"]]) / m["m00"] + .5
    return None


class StationTrial:
    """Route a single supervised placement. Coordinates here are metres except FSM inputs."""
    horizon = 50
    blend = 8
    version = "V1"
    machine = PlacementFSM
    gripper_control = "fsm_and_reposition_act"

    def query_tag(self, tick, measured):
        return tick, self.fsm.stage

    def aggregate_push(self, tick, plans, measured, tcp):
        return tcp

    def __init__(self, reference, goal_box, roi, rows):
        self.fsm = self.machine(reference, np.reshape(goal_box, (2, 2)).mean(0))
        self.roi = roi
        self.paths = {}
        for name, phases in {
            "carry": ("carry", "open"),
            "reposition": ("retreat_open", "close", "square", "open_for_push", "approach_face", "touch"),
            "push": ("push", "clear")
        }.items():
            self.paths[name] = np.array([r[2:9] for r in rows if r[0] in phases])
        self.previous = self.start = self.last_stamp = None
        self.missing = 0
        self.done = False
        self.report = dict(entries=self.fsm.entries, release_x_mm=float(self.fsm.x),
                           push_end_y_mm=float(self.fsm.end_y), blend_ticks=self.blend)
        if self.version == "V1":
            self.report.update(clear_distance_mm=45, width_mm=dict(carry=50, open=90, push=40, clear=40))
        else:
            self.report.update(push_window=self.push_window, push_lookahead=self.lookahead, push_lead=self.lead)
        self.release_tick = None

    def check_reference(self, name, pose, distance_m, radius_m, angle_deg):
        # Original V1 trial uses a pointwise tube around the reference.
        close = self.paths[name][distance_m <= radius_m, 3:7]
        if not len(close) or np.max(abs(close @ pose[3:7])) < np.cos(np.deg2rad(angle_deg)/2):
            raise ValueError(f"{self.version} {self.fsm.stage} 超出示教路径范围，TCP mm {np.round(pose[:3]*1000, 1)}")

    def guard(self, pose):
        stage = self.fsm.stage
        name = {"open": "carry", "clear": "push", "done": "push"}.get(stage, stage)
        if stage == "carry" and self.fsm.opened_tick is not None:
            name = "reposition"  # ACT-1 now executes the original open retreat.
        path = self.paths[name]
        radius = {"carry": .025, "reposition": .012, "push": .010}[name]
        if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:7]), 1., atol=1e-4):
            raise ValueError(f"{self.version} {stage} 位姿无效")
        if pose[2] < (.117 if name == "push" else .110):
            raise ValueError(f"{self.version} {stage} 超出最低高度范围，Z = {pose[2]*1000:.2f} mm")
        if pose[1] > self.fsm.end_y/1000+.003:
            raise ValueError(f"{self.version} {stage} 超出推送范围，Y = {pose[1]*1000:.2f} mm")
        if name == "reposition" and self.fsm.closed and pose[1] > .237:
            raise ValueError("调姿超出初触位置")
        dist = np.linalg.norm(path[:, :3]-pose[:3], axis=1)
        self.check_reference(name, pose, dist, radius, 4 if name == "push" else 7)

    def update(self, tick, measured, image, stamp, plans):
        prev = self.fsm.stage
        self.guard(measured)
        center = None
        if prev == "carry":
            if self.release_tick is None and not .051 <= measured[7] <= .058:
                raise ValueError("搬运中夹持开度异常")
            if (self.release_tick is not None and self.fsm.opened_tick is None
                    and tick - self.release_tick >= TIMEOUT["open"]):
                raise ValueError("松爪反馈超时")
        if prev == "push":
            if stamp != self.last_stamp:
                center = table_center(image, self.roi)
                self.last_stamp = stamp
            self.missing = self.missing + 1 if center is None else 0
            if self.missing >= 6:
                raise ValueError("推盒时无法持续确认盒心，停止")
            if center is not None:
                self.report["last_center_px"] = center.tolist()
                if center[0] < self.fsm.goal[0]-3:
                    raise ValueError("盒心已越过目标范围，停止")
        stage = self.fsm.step(tick, measured[:3]*1000, measured[3:7], measured[7]*1000, center)
        if self.fsm.opened_tick == tick:
            self.report["open_feedback"] = tick
        if stage == "stopped":
            raise RuntimeError(f"{self.version} 已中止 · {self.fsm.reason}")
        if stage != prev:
            plans.clear()
            logger.info("%s 拍 %d · %s → %s", self.version, tick, prev, stage)
            if stage != "done":
                self.start = measured.copy()
            if stage == "push":
                self.handoff = self.previous[:3].copy()
            if stage == "reposition" and self.fsm.opened_tick is not None:
                self.report.update(exit_y_mm=float(measured[1]*1000), exit_jaw_mm=float(measured[7]*1000))
            if stage == "clear":
                self.report["stop_center_px"] = center.tolist()
        self.done = stage == "done"
        return stage

    def scripted(self, tick):
        stage = self.fsm.stage
        pose = self.start.copy()
        if stage == "open":
            pose[7] = .090
        elif stage in ("clear", "done"):
            # 45 mm along base -Y, rest-to-rest over 3.2 s (peak speed 26.4 mm/s).
            u = min(1., (tick-self.fsm.entries["clear"])/96)
            pose[1] -= .045 * u**3 * (10-15*u+6*u*u)
            pose[7] = .040
        else:
            raise ValueError("非程序控制阶段")
        self.guard(pose)
        self.previous = pose
        return pose

    def policy_target(self, tick, tcp, measured, chunk=None):
        stage = self.fsm.stage
        self.guard(tcp)
        target = tcp.copy()
        if stage == "carry":
            target[7] = .050
        elif stage == "reposition":
            if not self.fsm.closed and measured[1] > .230 and target[7] < .080:
                raise ValueError("夹爪尚未退出，禁止收爪")
        elif stage == "push":
            alpha = min(1., (tick-self.fsm.entries["push"]+1)/self.blend)
            target[:3] = self.handoff + alpha*(target[:3]-self.handoff)
            target[1] = min(target[1], self.fsm.end_y/1000)
            if self.missing:
                target[:7] = measured[:7]
            target[7] = .040
        else:
            raise ValueError("非 ACT 控制阶段")
        self.guard(target)
        self.previous = target
        return target


class StationTrialV2(StationTrial):
    version = "V2"
    machine = EventFSM
    push_window = 8
    lookahead = 32
    lead = 2.
    gripper_control = "act_first_query_release_with_support_check"

    def __init__(self, reference, goal_box, roi, rows):
        super().__init__(reference, goal_box, roi, rows)
        self.report.update(path_tracking="diagnostic", max_path_distance_mm={})
        self.extents = {name: (p[:, :3].min(0), p[:, :3].max(0)) for name, p in self.paths.items()}

    def check_reference(self, name, pose, distance_m, radius_m, angle_deg):
        # A path for one target is not a required trajectory. Report the
        # tracking distance without correcting, projecting or vetoing the ACT.
        maxima = self.report["max_path_distance_mm"]
        maxima[name] = max(maxima.get(name, 0.), float(distance_m.min()*1000))
        # Retain the outer axis limits and orientation range of each operation.
        lo, hi = self.extents[name]
        if np.any(pose[:3] < lo-radius_m) or np.any(pose[:3] > hi+radius_m):
            raise ValueError(f"V2 {name} 超出工作空间外界，TCP mm {np.round(pose[:3]*1000, 1)}")
        # Preserve local wrist checks. An orientation from a different part
        # of the motion is not a valid substitute at the current position.
        nearby = distance_m <= max(radius_m, distance_m.min())
        if np.max(abs(self.paths[name][nearby, 3:7] @ pose[3:7])) < np.cos(np.deg2rad(angle_deg)/2):
            raise ValueError(f"V2 {name} 姿态超出工作范围")

    @classmethod
    def push_offsets(cls, y):
        """Local ACT velocity in base Y, expressed as a two-tick servo lead."""
        return (y[..., cls.lookahead:cls.lookahead+cls.push_window] -
                y[..., :cls.push_window]) * (cls.lead / cls.lookahead)

    def aggregate_push(self, tick, plans, measured, tcp):
        # Each difference comes from the same query, cancelling its anchor.
        # Keep the ordinary ACT average for X, Z, orientation and jaw.
        recent = list(plans)[-self.push_window:]
        offsets = [self.push_offsets(plan[:, 1])[tick-origin] for origin, plan in recent]
        tcp[1] = measured[1] + np.average(offsets, weights=np.exp(-.01*np.arange(len(recent))))
        return tcp

    def query_tag(self, tick, measured):
        if self.fsm.stage == "push":
            obs = push_progress(measured[1]*1000, self.fsm.peak_y, self.fsm.end_y)
            return tick, "push", tuple(float(v) for v in obs)
        return super().query_tag(tick, measured)

    def scripted(self, tick):
        # The last tick only holds the last target. V2 has no scripted motion.
        if not self.done:
            raise ValueError("V2 无程序运动阶段")
        return self.previous.copy()

    def policy_target(self, tick, tcp, measured, chunk=None):
        stage = self.fsm.stage
        if stage == "reposition":
            return super().policy_target(tick, tcp, measured, chunk)
        self.guard(tcp)
        target = tcp.copy()
        if stage == "carry":
            # Decode the two taught jaw commands from the latest ACT prediction.
            # Averaging 50 old plans would delay the first opening command.
            if self.release_tick is None and self.fsm.requests_open(chunk[0, 6]):
                self.report.setdefault("first_open_request", tick)
                if self.fsm.supported(measured[:3]*1000) and self.fsm.supported(tcp[:3]*1000):
                    self.release_tick = self.report["open_command"] = tick
            target[7] = .050 if self.release_tick is None else .090
        elif stage == "push":
            alpha = min(1., (tick-self.fsm.entries["push"]+1)/self.blend)
            target[:3] = self.handoff + alpha*(target[:3]-self.handoff)
            if self.missing:
                target[:7] = measured[:7]
        else:
            raise ValueError("非 ACT 控制阶段")
        self.guard(target)
        self.previous = target
        return target
