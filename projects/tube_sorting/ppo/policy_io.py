"""Grid02 observations and an invertible, station-specific physical retargeting."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parent
from . import grid_adapter as ga
from .grid_adapter import PAIR, H, TIP, SURVEY, DOWN, require, wrap, inputs
from .calibration.tool_pose import yaw_for
from .control import GRIP, CARRY, SERVO_Z_M, ALIGN_Z_M, RELEASE_Z_M, CELL_PITCH_M
from tube_sorting.common.workflow.central_auto import OPEN_WIDTH_M, RELEASE_WIDTH_M
from tube_sorting.common.workflow.central_insert import LIFT_COMMAND_M

# Grid02 uses the simulated pinch centre in mm, relative XYZ RPY in mrad,
# and width in mm. Both V4 release and grip use different physical tooling.
BASE_MM = 882.
SIM_OPEN, SIM_CLOSED = 8.4, 7.
OPEN_BAND, CLOSED_BAND = 8.35, 7.05  # rollout.Trial.apply_action
LIFT_MM, CROSS_MM = 36.74, 56.675
Z_MM = np.array([-100., 0., 1., 24., 25., 36., LIFT_MM, CROSS_MM, 350.])


@dataclass(frozen=True)
class Reading:
    pose: np.ndarray
    q: np.ndarray
    width: float
    stamp: float
    force: float | None = None


@dataclass(frozen=True)
class Action:
    k: int
    obs: np.ndarray
    raw: np.ndarray
    u: np.ndarray
    target: np.ndarray
    # Raised dry runs keep the same actor, but only execute the high target.
    physical: np.ndarray


def tool_xyz(p: np.ndarray) -> np.ndarray:
    return p[:3] + Rotation.from_euler("xyz", p[3:]).apply(TIP)


def _heights(mm: list[float], z: list[float]) -> np.ndarray:
    return np.interp(Z_MM, [-100., *mm, 350.],
                     [z[0] - .100, *z, CARRY + (350. - CROSS_MM) * .001])


# Preserve the taught working planes. Between planes the actor is free to
# choose any height. Only the vertical scale changes, not the policy clock.
SOURCE = _heights([0., 24., LIFT_MM, CROSS_MM], [GRIP, SERVO_Z_M, GRIP + .03674, CARRY])
INSERT = _heights([0., 36., CROSS_MM], [RELEASE_Z_M, ALIGN_Z_M, CARRY])
RETRACT = _heights([0., 1., 25., CROSS_MM],
                   [RELEASE_Z_M, INSERT[2], RELEASE_Z_M + LIFT_COMMAND_M, CARRY])


class Registration:
    """Fixed base transform. A wrist update changes only the visual observation."""

    def __init__(self, survey, ref: dict, origin: np.ndarray, *,
                 relative_limit_m: float | None = None,
                 report_drift_only: bool = False):
        self.station = getattr(survey, "station", False)
        self.grip_z_m, self.servo_z_m, self.release_z_m = GRIP, SERVO_Z_M, RELEASE_Z_M
        self.open_m, self.release_m = OPEN_WIDTH_M, RELEASE_WIDTH_M
        self.pair = tuple(ref.get("pair", PAIR))
        require(survey.pair == self.pair and getattr(survey.marks, "pair", PAIR) == self.pair,
                "Survey does not match requested slots")
        rack_limit = ga.RACK_DRIFT_LIMIT_M
        if relative_limit_m is None:
            relative_limit_m = ga.RELATIVE_RACK_DRIFT_LIMIT_M
        self.raised = ga.Mapping(survey, ref, origin, rack_drift_limit_m=rack_limit,
                                 relative_limit_m=relative_limit_m,
                                 report_drift_only=report_drift_only)
        self.live = "live_cells_m" in ref
        if self.live:
            self.xy = self.raised.xy.copy()
            self.centres = self.raised.real.copy()
            self.column_shift_mm = self.xy[:, 0] - ga.SIM[:, 0]
        else:
            self.offset_m = np.zeros((2, 3))
            self.delta = ga.centers(survey) - np.array(ref["rack"])
            self.xy = self.raised.xy.copy()
            self.column_shift_mm = np.zeros(2)
            if self.pair != PAIR:
                from .slots import locations
                self.offset_m = np.asarray(ref["offset_m"])
                self.delta = locations(survey, self.pair) - ref["selected_rack"]
                if report_drift_only:
                    selected = ga.check_rack_drift(self.delta, rack_limit, relative_limit_m=relative_limit_m,
                                                   report_only=True, pair=self.pair)
                    self.raised.rack_drift["selected"] = selected
                else:
                    require(np.isfinite(self.delta).all() and np.linalg.norm(self.delta, axis=1).max() <= rack_limit
                            and np.linalg.norm(self.delta[0] - self.delta[1]) < .002, "Selected slot drift")
                self.xy = ref["sim_xy"] + (1000 * self.delta[:, :2]) @ ga.BASIS
                self.column_shift_mm = ref["sim_xy"][:, 0] - ga.SIM[:, 0]
            # Apply the taught close-view biases once. Slot spacing and today's
            # residual rack drift are distinct quantities.
            self.taught = np.array(ref["anchor"], dtype=float)
            self.taught[1] = ga.archive_calibration()["events"]["at_upright"]["flange_m"][:2]
            self.taught += self.offset_m[:, :2]
            self.centres = self.taught + self.delta[:, :2]
        self.yaw_rad = np.deg2rad(yaw_for(self.pair))
        self.down = wrap(DOWN + [0., 0., self.yaw_rad])
        # Grid02 feature 9 is a turn flag. Its output already includes the
        # complete yaw trajectory in mrad, including the roll-in from OBS3.
        self.view = np.r_[self.xy.ravel(), survey.marks.uv.ravel(), float(self.yaw_rad != 0.)]
        # Retain the OBS3 approach volume and include the selected two cells.
        edge = CELL_PITCH_M / 2
        self.xy_min = np.minimum([.153, -.094], self.centres.min(axis=0) - edge)
        self.xy_max = np.maximum([.332, .147], self.centres.max(axis=0) + edge)
        a = self.xy[1] - self.xy[0]
        b = self.centres[1] - self.centres[0]
        self.M = np.array([[b[0], -b[1]], [b[1], b[0]]]) @ np.linalg.inv(
            np.array([[a[0], -a[1]], [a[1], a[0]]]))
        # For short transfers the fixed AG4/BE4 registration bias represents
        # a larger fraction of the span. Check the cell spacing separately
        # from this bias. Mapping above checks the full reference baseline.
        error = b * 1000 - ga.BASIS @ a
        if not self.live and self.pair != PAIR:
            baseline = self.taught - self.offset_m[:, :2]
            error -= (baseline[1] - baseline[0]) * 1000 - ga.BASIS @ (ga.SIM[1] - ga.SIM[0])
        require(np.sqrt(2.) * np.linalg.norm(error) < .055 * np.linalg.norm(a),
                "Bad rack scale or axes")
        self.inv = np.linalg.inv(self.M)
        self.path = b
        self.axis = self.centres.copy()
        self.extra_m = ref.get("clearance_lift_m", 0.)
        self.carry_m = CARRY + self.extra_m
        self.align_m = ALIGN_Z_M + self.extra_m
        # Keep the grip/lift proof, release, withdrawal and OBS3 anchors fixed.
        self.source = SOURCE + self.extra_m * (Z_MM == CROSS_MM)
        self.insert = INSERT + self.extra_m * np.interp(
            Z_MM, [0., 36., CROSS_MM, 350.], [0., 1., 1., 0.])
        self.retract = RETRACT + self.extra_m * (Z_MM == CROSS_MM)
        self.origin = origin.copy()
        self.roll0 = wrap(origin[3:] - DOWN)[0]
        self.angle_offset = self.raised.obs_offset
        self.shift = tool_xyz(origin) - self._pinch(SURVEY, False)
        require(np.linalg.norm(self.shift) < .12, "Observation transform inconsistent")

    def rack_pose(self, xy: np.ndarray, height_m: float) -> np.ndarray:
        """Archived XY is a straight-wrist flange anchor, not a second TCP."""
        return np.r_[xy + self.flange_shift, height_m, self.down]

    def rack_xyz(self, pose: np.ndarray) -> np.ndarray:
        return tool_xyz(pose)

    def guard_action(self, raw: np.ndarray) -> None:
        if self.pair == PAIR:
            ga.guard_raw(raw)
            return
        # Preserve the original actor margins around the two nominal columns.
        # These are V5 millimetres. The independent V4 base limits still apply.
        lo, hi = np.array([104., 318.]) + self.column_shift_mm
        y_max = max(-22., -22. + (self.xy[:, 1] - ga.SIM[:, 1]).max())
        turned = self.yaw_rad != 0.
        require(raw.shape == (7,) and np.isfinite(raw).all()
                and np.all(raw >= [lo, -116., 881.5, -35. if turned else -3., -35.,
                                   self.yaw_rad * 1000 - 30., 6.95])
                and np.all(raw <= [hi, y_max, 1106., 552., 552. if turned else 140., 60., 8.45])
                and (not turned or np.linalg.norm(raw[3:5]) <= np.hypot(552., 140.)),
                f"Actor out of range for {self.pair}: {raw}")

    def valid_slot(self, j: int, measured_xy_m: np.ndarray, *, moving: bool = False) -> bool:
        """Keep stationary live measurements in the selected cell, including during refinement."""
        xy = np.asarray(measured_xy_m)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            return False
        # The station localizes each rack at OBS3. A whole-rack translation
        # must not count as a wrist correction toward a neighbouring tube.
        centre = self.centres[j] if self.live or self.station else self.taught[j]
        in_cell = np.linalg.norm(xy - centre) < CELL_PITCH_M / 2 - .002
        if not moving and (j == 0 or self.live):
            return bool(in_cell)
        return bool(in_cell and np.linalg.norm(xy - self.centres[j]) <= .002)

    def observe_slot(self, j: int, measured_xy_m: np.ndarray) -> np.ndarray:
        """Update only the actor's visual features and the associated corridor."""
        require(self.valid_slot(j, measured_xy_m),
                f"Unconfirmed {self.pair[j]} identity or wrist correction outside V4 limits")
        d = np.asarray(measured_xy_m) - self.centres[j]
        self.axis[j] = measured_xy_m
        self.view[2*j:2*j+2] = self.xy[j] + self.inv @ d
        return d

    def _curve(self, real_xy: np.ndarray, released: bool) -> np.ndarray:
        # Local curves agree at high transfer. Blend continuously between
        # the two rack centres and leave a flat registration near each slot.
        s = (real_xy - self.centres[0]) @ self.path / (self.path @ self.path)
        t = np.clip(2 * s - .5, 0., 1.)
        return self.source + (t*t*(3-2*t)) * ((self.retract if released else self.insert) - self.source)

    def _pinch(self, u: np.ndarray, released: bool) -> np.ndarray:
        xy = self.centres[0] + self.M @ (u[:2] - self.xy[0])
        height = np.interp(u[2] - BASE_MM, Z_MM, self._curve(xy, released))
        return np.r_[xy, height - TIP[2]]

    def offset(self, w: float) -> np.ndarray:
        return self.shift * np.array([w, w, w*w])

    def target(self, u: np.ndarray, released: bool) -> np.ndarray:
        w = u[3] / SURVEY[3]
        angle = wrap(DOWN + u[3:6] * .001 + w * self.angle_offset)
        pos = self._pinch(u, released) + self.offset(w)
        return np.r_[pos - Rotation.from_euler("xyz", angle).apply(TIP), angle]

    def measured(self, p: np.ndarray, released: bool) -> np.ndarray:
        angle = wrap(p[3:] - DOWN)
        w = angle[0] / self.roll0
        tip = tool_xyz(p) - self.offset(w)
        uxy = self.xy[0] + self.inv @ (tip[:2] - self.centres[0])
        z = np.interp(tip[2] + TIP[2], self._curve(tip[:2], released), Z_MM)
        return np.r_[uxy, z + BASE_MM, 1000. * (angle - w * self.angle_offset)]


class Policy:
    """One feedback sample per action. Never substitute the preview as a command."""

    def __init__(self, actor, reg: Registration, dry: bool, grip_m: float):
        require(not dry or reg.pair == PAIR, "Raised preview is calibrated for AG4 to BE4 only")
        self.actor, self.reg, self.dry = actor, reg, dry
        self.last = np.r_[SURVEY, SIM_OPEN]
        self.grip_m = grip_m
        self.previous = None
        self.step = 0

    @torch.inference_mode()
    def infer(self, state: Reading, released: bool) -> Action:
        k, reg = self.step, self.reg
        require(k < H and np.isfinite(np.r_[state.pose, state.q, state.width, state.stamp]).all(),
                "Invalid policy sample")
        dq = np.zeros(6)
        if self.previous is not None:
            dt = state.stamp - self.previous.stamp
            require(dt > 0., "Stale joint sample between PPO decisions")
            dq = (state.q - self.previous.q) / dt
        self.previous = state
        tcp = reg.raised.measured(state.pose) if self.dry else reg.measured(state.pose, released)
        # Dry never actuates a jaw. In live mode transform *measured* width,
        # including contact compliance. Do not assume a commanded grip succeeded.
        width = np.interp(state.width, [self.grip_m, RELEASE_WIDTH_M if released else OPEN_WIDTH_M],
                          [SIM_CLOSED, SIM_OPEN])
        x = inputs(k, reg.view, state.q, dq, float(width), tcp, self.last)
        raw = self.actor(torch.from_numpy(x[None]))[0].numpy().copy()
        reg.guard_action(raw)
        u = raw.copy()
        u[6] = np.clip(u[6], SIM_CLOSED, SIM_OPEN)
        require(abs(u[6] - self.last[6]) <= .60, "Policy jaw rate exceeds training limit")
        p = reg.target(u, released)
        require(np.max(abs(reg.measured(p, released) - u[:6])) < 1e-5, "TCP inverse failed")
        target = reg.raised.target(u) if self.dry else p
        if self.dry:
            require(np.max(abs(reg.raised.measured(target) - u[:6])) < 1e-5, "Dry inverse failed")
        self.step += 1
        self.last = u
        return Action(k, x, raw, u, target, p)
