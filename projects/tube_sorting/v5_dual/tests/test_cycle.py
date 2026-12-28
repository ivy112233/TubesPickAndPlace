"""Exercise the V5 path and the original insert/press code with memory-only I/O."""
from __future__ import annotations

from dataclasses import replace
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ppo import live
from ppo.policy_io import Reading, Registration, ga
from tube_sorting.common.workflow import central_auto, central_insert
from tube_sorting.common.workflow.types import RobotSnapshot
from v5_dual import placement
from v5_dual.cycle import Cycle
from v5_dual.policy import Pair, ROOT
from v5_dual.preview import PlanOnly
from v5_dual.route import planes
from v5_dual.workflow import run_cycle


@pytest.fixture
def scene():
    cfg, _, profile = live.settings()
    q = np.asarray(cfg["survey_seed"]["joint_rad"])
    start = Reading(ga.PiperModel(cfg).fk(q), q, central_auto.OPEN_WIDTH_M, 0.)
    pair = ("AG4", "BE4")
    survey = SimpleNamespace(station=True, pair=pair, marks=SimpleNamespace(pair=pair, uv=np.zeros((2, 2))))
    cells = np.array([[.28116788, .11698921, .10053711], [.30251568, -.07346418, .09940312]])
    ref = dict(pair=pair, live_cells_m=cells, sim_xy=live.rgb.policy_xy_mm(pair))
    reg = Registration(survey, ref, start.pose)
    profile.update(slot="E4", clearance_lift_m=0., release_entry_lower_m=.2488663,
                   rack_batch=dict(target_grid_m=cells[1], source_top_m=cells[0] + [0, 0, .015]))
    return cfg, reg, profile, start


class Device:
    """Ideal endpoint feedback. FK, IK, workspace and installed MoveL planners are real."""
    backend = "memory"
    robot = None

    def __init__(self, cfg, start):
        self.arm = self
        self.fk = ga.PiperModel(cfg).fk
        self.ik = ga.Transport(self, cfg).ik
        self.state = RobotSnapshot(start.q, start.pose, start.width, start.stamp)
        self.widths = []
        self.moves = []
        self.fault = ""

    def snapshot(self):
        return self.state

    def verify_pose(self, pose, width):
        return self.snapshot()

    def move_gripper(self, width, force, tolerance_m):
        self.widths.append(width)
        self.state = replace(self.state, gripper_m=width)
        return width

    def move_tcp(self, target, speed, *, progress_callback, **kwargs):
        assert kwargs["linear"] and kwargs["keep_vertical"]
        self.moves.append(float(target[2]))
        if self.fault == "press" and target[2] == central_insert.PRESS_Z_M:
            raise RuntimeError("TCP target timed out")
        q = self.state.joint_rad
        goal = self.ik.solve(target, [q], continuity_seed=q)
        self.state = replace(self.state, joint_rad=goal, tcp_pose=np.array(target))
        progress_callback()
        return self.state


class Evidence:
    def __init__(self, dev):
        self.samples = []
        self.dev = dev

    def record(self, phase, **_):
        state = self.dev.state
        held = phase in ("before_insert", "down_01", "before_release")
        if self.dev.fault == "lost" and phase == "down_01":
            held = False
        self.samples.append(dict(phase=phase, captured_at=time.monotonic(), fresh=True,
                                 width_m=state.gripper_m, force_n=-.3 if held else 0.,
                                 flange_pose=state.tcp_pose))

    def checkpoint(self, phase, pose, width=None):
        for _ in range(central_auto.CONTACT_SAMPLES):
            self.record(phase)


class Replay(PlanOnly):
    def __init__(self, cfg, reg, profile, start, out, name):
        super().__init__(start.width, profile)
        self.rig = SimpleNamespace(config=cfg, out=out)
        self.report = {"jaw_requests": []}
        self.reg = reg
        self.events = []
        with np.load(ROOT / "samples" / name) as d:
            self.frames = iter(zip(d["ij"], d["w"], d["b"], strict=True))

    def check(self):
        pass

    def issue(self, k, q, p, pct, feedback):
        feedback(Reading(p, q, self.width, 0.))

    def photo(self, label, state):
        (stage, k), w, b = next(self.frames)
        assert label.startswith("place" if stage else "pick") and label.endswith(f"K{k}")
        return w, b

    def pick(self, state):
        self.events.append("pick")
        self.width = self.profile["held_width_m"]

    def confirm_lift(self, state):
        self.events.append("lift")

    def clearance(self, state):
        self.events.append("clearance")

    def held_at_observation(self, state):
        self.events.append("held_at_obs3")

    def over_destination(self, state):
        self.events.append("destination")

    def attach(self, state):
        self.driver = self.dev = Device(self.rig.config, state)
        self.evidence = Evidence(self.dev)

    def place(self, state, xy):
        self.events.append("place")
        self.attach(state)
        placement.execute(self, xy)
        r = self.dev.snapshot()
        return Reading(r.tcp_pose, r.joint_rad, r.gripper_m, 0.)

    def result(self):
        self.events.append("inventory")
        return dict(seating_verified=False)


@pytest.mark.parametrize("seed,name", [(419, "o3_reg_0340.rgb.npz"), (213, "o3_new_0099.rgb.npz")])
def test_complete_memory_cycle(scene, tmp_path, seed, name):
    cfg, reg, profile, start = scene
    io = Replay(*scene, tmp_path, name)
    actor = Pair(seed)
    result = run_cycle(Cycle(cfg, reg, start, io, actor))
    assert result["decisions"] == [5, 4] and actor.part == 1
    assert io.events == ["pick", "lift", "clearance", "held_at_obs3", "destination", "place", "inventory"]
    assert next(io.frames, None) is None
    np.testing.assert_allclose(io.dev.moves, [.243, .260, .236, .260])
    widths = io.dev.widths
    assert len(widths) == 62 and np.all(np.diff(widths[:60]) > 0)
    np.testing.assert_allclose(widths[-3:], [central_insert.RELEASE_WIDTH_M, 0., central_auto.OPEN_WIDTH_M])
    report = json.loads((tmp_path / "placement/run_report.json").read_bytes())
    assert report["press_executed"] and not report["seating_verified"]


@pytest.mark.parametrize("fault", ["lost", "press"])
def test_no_release_on_lost_hold_and_no_restart_on_timeout(scene, tmp_path, fault):
    cfg, reg, profile, start = scene
    io = Replay(*scene, tmp_path, "o3_reg_0340.rgb.npz")
    xy = reg.centres[1]
    pose = np.r_[xy, reg.align_m, reg.down]
    q = ga.Transport(ga.PiperModel(cfg), cfg).ik.solve(pose, [start.q])
    io.attach(Reading(pose, q, profile["held_width_m"], 0.))
    io.dev.fault = fault
    if fault == "lost":
        with pytest.raises(ValueError, match="夹持"):
            placement.execute(io, xy)
        assert not io.dev.widths
    else:
        with pytest.raises(RuntimeError, match="TCP target timed out"):
            placement.execute(io, xy)
        assert len(io.dev.widths) == 61 and io.dev.widths[-1] == 0.
        assert len(io.dev.moves) == 3
        report = json.loads((tmp_path / "placement/run_report.json").read_bytes())
        assert not report["press_executed"] and report["phase"] == "press_down"
    assert (tmp_path / "placement/motion_failure.json").is_file()


def test_close_frame_covers_original_window(scene):
    _, reg, profile, _ = scene
    for mouth in (.11553683, .11486805):
        profile["rack_batch"]["source_top_m"][2] = mouth
        h = planes(reg, profile)
        np.testing.assert_allclose(h[0] - h[0, 2], [.024, .011, 0.])
        assert h[0, 2] - .00032 == pytest.approx(reg.grip_z_m)
