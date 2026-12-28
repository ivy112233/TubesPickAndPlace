"""Time scaling, workspace and feedback checks shared by the preview and live loop."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil

import numpy as np

from .policy_io import (CARRY, DOWN, GRIP, RELEASE_Z_M,
                        SERVO_Z_M, Action, Reading, Registration, ga, require,
                        wrap)
from .spline import PERIOD, RATE_HZ, SUBSTEPS, Spline
from .control import LOCAL_SPEED, TRANSFER_SPEED
from tube_sorting.common.workflow.central_heights import MIN_TRANSFER_Z_M
from tube_sorting.common.workflow.central_auto import VERTICAL_Z_TOL_M as TOL
from tube_sorting.common.workflow.central_insert import ARRIVAL_M, LIFT_COMMAND_M

# The last real 10% MoveJ plateau advanced about .20 rad/s. Keep command slew
# below that rate and independently cap the Cartesian speed of the flange.
JOINT_RATE = {LOCAL_SPEED: .16, TRANSFER_SPEED: .32}
TRANSFER_MIN = MIN_TRANSFER_Z_M
XY_TOL = .0015


class StationaryMotion(ValueError):
    """The arm moved relative to the last verified stop."""


@dataclass
class Gates:
    started: bool = False
    source_checked: bool = False
    closed: bool = False
    lifted: bool = False
    transport: bool = False
    arrived: bool = False
    dest_checked: bool = False
    released: bool = False
    withdrawal_tol_m: float = XY_TOL


def upright(p: np.ndarray, reg: Registration) -> None:
    require(np.linalg.norm(wrap(p[3:] - reg.down)) <= .02, "Excessive tool rotation near rack")


def workspace(p: np.ndarray, reg: Registration, gate: Gates, *, measured=False, projection=False) -> None:
    pad = TOL if measured else 0.
    require(p.shape == (6,) and np.isfinite(p).all() and np.all(p[:2] >= reg.xy_min)
            and np.all(p[:2] <= reg.xy_max) and GRIP-pad <= p[2] <= .529,
            f"Outside V4 workspace {p}")
    tip = reg.rack_xyz(p)
    d = np.linalg.norm(reg.axis - tip[:2], axis=1)
    if not gate.closed:
        a = wrap(p[3:] - DOWN)
        # Use the inspection plane for the active tool.
        # The empty 285 mm dry envelope is checked on the raised pose separately.
        above = max(0., p[2] - reg.servo_z_m + pad)
        if reg.yaw_rad:
            # The actor turns about base Z while rolling out of OBS3. Only
            # roll/pitch tilt the tool axis. Finish the turn before descent.
            require(reg.yaw_rad - .12 <= a[2] <= .12 and
                    abs(a[2] - reg.yaw_rad) <= .01 + abs(reg.yaw_rad) * above / (CARRY - SERVO_Z_M),
                    "Unexpected approach yaw")
            a = a[:2]
        else:
            require(-.026 <= a[0] and abs(a[1]) < .17 and abs(a[2]) < .12, "Unexpected straight approach")
        require(abs(a[0]) <= .83 and np.linalg.norm(a) <= .01 + 3.8 * above,
                "Tilt near rack exceeds the approach envelope")
        if p[2] >= .285:
            require(tip[2] >= .168, "High approach tool clearance")
            return
        # Above the rim plane allow the diagonal approach from the trained
        # survey. Narrow continuously down to a vertical insertion corridor.
        require(d[0] <= XY_TOL + .90 * above,
                "Approach left source corridor")
        if not gate.source_checked:
            require(p[2] >= reg.servo_z_m - TOL, "Unverified mouth before grasp descent")
        # Below the inspection plane the two envelopes above already reduce
        # to 0.01 rad and XY_TOL, including the measured-pose allowance.
        return
    upright(p, reg)
    require(p[2] <= reg.carry_m + .002, "Above loaded workspace")
    if not gate.transport:
        require(d[0] <= XY_TOL, "Lateral motion before clearance")
        require(gate.lifted or p[2] <= reg.grip_z_m + .03674 + TOL, "D415 lift not confirmed")
        return
    if not gate.arrived:
        start, end = reg.axis
        line = end - start
        nearest = start + line * np.clip((tip[:2]-start) @ line / (line @ line), 0., 1.)
        require(p[2] >= TRANSFER_MIN + reg.extra_m and np.linalg.norm(tip[:2] - nearest) <= .002,
                "Low or off-axis loaded transfer")
        return
    # The open-jaw lift uses V4's vertical travel tolerance for feedback only.
    # The commanded path and the settled endpoint still use the tighter limits.
    limit = gate.withdrawal_tol_m if gate.released and measured and not projection else XY_TOL
    require(d[1] <= limit, f"Outside destination axis: {d[1]*1000:.3f} mm > {limit*1000:g} mm")
    if projection:
        # Only the virtual actor curve of an empty high dry run includes insertion.
        require(p[2] >= RELEASE_Z_M - ARRIVAL_M and
                (gate.dest_checked or p[2] >= reg.align_m - TOL), "Invalid dry projection")
        if gate.released:
            require(p[2] <= RELEASE_Z_M + LIFT_COMMAND_M + TOL, "Exceeded dry withdrawal height")
        return
    require(p[2] >= reg.align_m - TOL, "Below destination alignment height")
    if gate.released:
        require(p[2] <= reg.align_m + LIFT_COMMAND_M + 2*TOL, "Exceeded withdrawal height")


def timing(a: np.ndarray, b: np.ndarray, dq: np.ndarray, transfer: bool) -> tuple[int, int]:
    """At least four 120 Hz ticks. Stretch only the time axis when necessary."""
    midair = (transfer and min(a[2], b[2]) >= TRANSFER_MIN
              and abs(a[2] - b[2]) < .00015 and np.linalg.norm(a[:2] - b[:2]) > .00005)
    pct = TRANSFER_SPEED if midair else LOCAL_SPEED
    low = min(a[2], b[2]) < TRANSFER_MIN
    cart = .05 if not low else .020
    duration = max(np.max(abs(dq)) / JOINT_RATE[pct],
                   np.linalg.norm(a[:3] - b[:3]) / cart)
    return pct, max(SUBSTEPS, ceil(duration * RATE_HZ))


class Motion:
    """Send a continuous sequence and wait only at explicit observation/contact barriers."""

    def __init__(self, cfg, reg: Registration, gate: Gates, state: Reading, dry: bool, io):
        self.reg, self.gate, self.io, self.dry = reg, gate, io, dry
        self.model = ga.PiperModel(cfg)
        self.ik = ga.Transport(self.model, cfg).ik
        self.limits = np.array(cfg["arm"]["joint_limits_rad"])
        self.goal = self.command = state.pose.copy()
        self.last_q = state.q.copy()
        self.spline = Spline(state.q)
        self.count = 0
        self.barriers = 0
        self.min_margin = float("inf")
        self.peak_rate = {10: 0., 20: 0.}
        self.history = deque([(state.pose.copy(), state.q.copy())], maxlen=1 + RATE_HZ // 4)
        self.check(state.pose, state.q, True)
        self.pct = LOCAL_SPEED

    def check_joints(self, q: np.ndarray) -> None:
        margin = float(np.minimum(q-self.limits[:, 0], self.limits[:, 1]-q).min())
        self.min_margin = min(self.min_margin, margin)
        require(np.isfinite(q).all() and margin > .008, "Joint range or margin")

    def check(self, p: np.ndarray, q: np.ndarray, measured: bool) -> None:
        self.check_joints(q)
        if self.dry:
            ga.guard_pose(p, measured)
        else:
            workspace(p, self.reg, self.gate, measured=measured)

    def feedback(self, sample: Reading) -> None:
        self.check(sample.pose, sample.q, True)
        d, r = ga.distance(sample.pose, self.command)
        require(d <= .015 and r < .06 and np.max(abs(sample.q - self.last_q)) < .06,
                f"Excessive following error {1000*d:.2f} mm, {r:.4f} rad")
        # Check a recent point on the commanded curve, accounting for bounded lag.
        if d > .004 or r > .04:
            recent = np.array([p for p, _ in self.history])
            j = np.argmin(np.linalg.norm(recent[:, :3] - sample.pose[:3], axis=1))
            d, r = ga.distance(sample.pose, recent[j])
            require(d <= .004 and r <= .04 and np.max(abs(sample.q - self.history[j][1])) < .025,
                    "Arm left the recent command path")
        if not self.dry and self.gate.released:
            require(abs(self.command[2] - sample.pose[2]) <= .004, "Withdrawal following error")

    def anchor_at_rest(self, sample: Reading) -> None:
        """Restart the cubic spline at the verified stop, never at the old demand."""
        self.feedback(sample)
        d, r = ga.distance(self.command, sample.pose)
        require(d <= TOL and r <= .02 and np.max(abs(self.last_q-sample.q)) <= .005,
                "Wrist no longer at the settled reference")
        pose = self.model.fk(sample.q)
        d, r = ga.distance(pose, sample.pose)
        require(d <= .0005 and r <= .005, "Inconsistent stationary FK for wrist refinement")
        self.check(pose, sample.q, False)
        self.goal = self.command = pose
        self.last_q = sample.q.copy()
        self.spline = Spline(sample.q)
        self.history.clear()
        self.history.append((pose, self.last_q))

    def send(self, q: np.ndarray, k: int) -> None:
        p = self.model.fk(q)
        self.check(p, q, False)
        rate = float(np.max(abs(q - self.last_q))) / PERIOD
        require(rate <= JOINT_RATE[self.pct] + 1e-7, "Joint slew limit")
        self.peak_rate[self.pct] = max(self.peak_rate[self.pct], rate)
        if self.pct == TRANSFER_SPEED:
            require(self.gate.transport and not self.gate.arrived and p[2] >= TRANSFER_MIN + self.reg.extra_m,
                    "20% only allowed on the high horizontal crossing")
        self.io.issue(k, q, p, self.pct, self.feedback)
        self.command, self.last_q = p, q
        self.history.append((p, q))
        self.count += 1

    def move(self, a: Action, *, min_seconds: float = 0.) -> None:
        # Only dry runs have a second, raised target distinct from the policy pose.
        if self.dry:
            workspace(a.physical, self.reg, self.gate, projection=True)
            ga.guard_pose(a.target)
        else:
            workspace(a.target, self.reg, self.gate)
        q0 = self.spline.b
        q = self.ik.solve(a.target, [q0], continuity_seed=q0)
        self.check_joints(q)
        require(np.max(abs(q - q0)) <= .09
                and np.linalg.norm(a.target[:3] - self.goal[:3]) < .014, "Discontinuous actor target")
        pos_err, rot_err = ga.distance(self.model.fk(q), a.target)
        require(pos_err <= .0005 and rot_err <= .005, "IK residual")
        self.pct, n = timing(self.goal, a.target, q-q0, self.gate.transport and not self.gate.arrived)
        n = max(n, ceil(min_seconds * RATE_HZ))
        if not self.dry and self.gate.dest_checked:
            require(self.gate.released and a.target[2] >= self.goal[2], "No descent after alignment")
            cap = .010
            n = max(n, ceil(np.linalg.norm(a.target[:3]-self.goal[:3]) * RATE_HZ / cap))
        self.goal = a.target
        for command in self.spline.ramp(q, n):
            self.send(command, a.k)

    def settle(self, a: Action) -> Reading:
        # A cubic knot needs two copies of the terminal value. With just one
        # the reference is still one sixth of the last increment short.
        for _ in range(2):
            self.send(self.spline.finish(), a.k)
        state = self.io.settle(self.command, self.last_q, self.feedback)
        self.feedback(state)
        d, r = ga.distance(self.command, state.pose)
        require(d <= TOL and r <= .02 and np.max(abs(state.q-self.last_q)) <= .005,
                "Arm did not reach the safety checkpoint")
        self.barriers += 1
        return state

    def report(self) -> dict:
        return dict(ticks=self.count, reference_hz=RATE_HZ, barriers=self.barriers,
                    peak_command_rad_s=self.peak_rate, min_joint_margin_rad=self.min_margin,
                    nominal_motion_s=self.count * PERIOD)
