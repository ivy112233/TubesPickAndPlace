"""Hardware-free preflight. Synthetic motion feedback is explicitly marked in every report."""
from __future__ import annotations

from collections import deque
import numpy as np

from .policy_io import (Registration, Reading,
                        ga, require)
from .spline import PERIOD
from .cycle import Cycle
from .sensing import Alignment


class Preview:
    def __init__(self, profile: dict, start: Reading, reg: Registration,
                 *, log=None, lag_ticks: int = 0, observations=None):
        self.profile, self.state, self.reg = profile, start, reg
        self.log = log
        self.delay = deque([(start.pose, start.q)] * lag_ticks)
        self.lag = lag_ticks
        self.observations = observations or {}
        self.events = []
        self.commands = []
        self.width = start.width
        self.force = 0.
        self.t = start.stamp

    def read(self) -> Reading:
        return self.state

    def stationary(self, state: Reading) -> Reading:
        # Simulated exposures do not advance the plant after settle().
        return self.read()

    def record(self, kind: str, **row) -> None:
        if self.log is not None:
            self.log.write(ga.encode(dict(kind=kind, simulated=True, **row)) + "\n")

    def issue(self, k, q, p, pct, check) -> None:
        check(self.state)
        self.commands.append((k, pct, q))
        self.delay.append((p, q))
        self.t += PERIOD
        pose, joints = self.delay.popleft()
        self.state = Reading(pose, joints, self.width, self.t, self.force)

    def settle(self, p, q, check) -> Reading:
        while self.delay:
            self.t += PERIOD
            pose, joints = self.delay.popleft()
            self.state = Reading(pose, joints, self.width, self.t, self.force)
            check(self.state)
        self.delay.extend([(p, q)] * self.lag)
        self.state = Reading(p, q, self.width, self.t, self.force)
        return self.state

    def approach(self, j: int, k: int, state: Reading):
        return self.observations.get((j, k))

    def event(self, name, a, state):
        self.events.append(name)
        if name == "initial_open":
            self.width = self.reg.open_m
        if name == "close":
            self.width, self.force = self.profile["held_width_m"], -self.profile["grip_force_n"]
        if name == "release":
            self.release_state = state
            self.width, self.force = self.reg.release_m, 0.
        self.t += PERIOD
        self.state = Reading(state.pose, state.q, self.width, self.t, self.force)
        if name == "release":
            return self.state
        if name.endswith("_view"):
            j = int(name == "dest_view")
            return self.reg.centres[j] + self.observations.get(name, np.zeros(2))
        if name == "source_verified":
            return Alignment(state.pose[:2].copy(), True, 0.)
        if name in ("dest_entry", "dest_verified"):
            return self.reg.centres[1] + self.observations.get("dest_view", np.zeros(2))


def plan(cfg, profile, actor, survey, ref, state, out, dry: bool, *,
         lag_ticks=0, observations=None, approved=None, check_press=False,
         pick_only=False, report_drift_only=False) -> tuple[dict, np.ndarray]:
    require(not pick_only or not (dry or check_press), "Invalid pick preview mode")
    reg = Registration(survey, ref, state.pose,
                       report_drift_only=report_drift_only)
    out.mkdir()
    with (out / "policy.jsonl").open("x") as log:
        io = Preview(profile, state, reg, log=log, lag_ticks=lag_ticks, observations=observations)
        cycle = Cycle(cfg, actor, reg, io, state, dry=dry, preview=approved, pick_only=pick_only)
        result = cycle.run()
    require((len(io.events) == 0) == dry, "Dry contract violation")
    if check_press:
        from .post_press import check_height, check_plans
        post = check_plans(cfg, survey, reg, profile, io.release_state, out)
        check_height(io.state.pose, post)
        result["press_path_checked"] = True
    ks, speeds, joints = zip(*io.commands)
    path = np.stack(cycle.path)
    np.savez_compressed(out / "preview.npz", k=ks, percent=speeds,
                        joint_rad=np.stack(joints), policy_targets=path)
    result.update(pair=reg.pair, hardware_opened=False, simulated=True, simulated_release=result.pop("release_command_sent"),
                  lag_ticks=lag_ticks, correction_m=reg.axis-reg.centres,
                  initial_xy_m=reg.centres, min_flange_z_m=path[:, 2].min())
    ga.save(out / "result.json", result)
    return result, path
