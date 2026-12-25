"""Tests for calibrated mapping, the single-actor loop, and abnormal exits."""
import io
import json
import sys

import cv2
import numpy as np
import pytest
import torch

from . import deploy, hardware
from .cycle import Cycle
from .motion import Gates, workspace
from .policy_io import H, INSERT, RETRACT, SOURCE, Reading, Registration, ga
from .replay_io import Preview, plan
from .sensing import clearance
from .spline import PERIOD, Spline


@pytest.fixture(scope="module")
def scene(tmp_path_factory, recording):
    out = tmp_path_factory.mktemp("grid02")
    _, opts, profile, cfg, _ = ga.settings()
    survey, ref = ga.recorded(out)
    f = ref["observation"]
    s = Reading(np.asarray(f["flange_pose_m_rad"]), np.asarray(f["joint_rad"]), ref["width"], 0.)
    return cfg, opts, profile, ga.load(), survey, ref, s


def test_no_stop_at_policy_boundaries():
    sp = Spline(np.zeros(6))
    rows = np.vstack([sp.ramp(np.full(6, .004*i)) for i in range(1, 6)])
    np.testing.assert_allclose(np.diff(rows[1:], axis=0), .001, atol=1e-12)
    np.testing.assert_allclose(sp.finish(), .020-.001/6, atol=1e-12)
    np.testing.assert_allclose(sp.finish(), .020, atol=1e-12)
    with pytest.raises(ValueError):
        sp.sample(np.full(6, np.nan))


def test_clock_limits_speed_and_never_catches_up():
    t = [1.]
    def sleep(dt):
        t[0] += dt
    paced = hardware.Clock(lambda: t[0], sleep)
    last = paced.issue()
    for delay in (0., .010, .010, 0., .001, 0.):
        t[0] += delay
        nxt = paced.issue()
        assert nxt-last >= PERIOD-1e-12
        last = nxt
    t[0] += .2
    with pytest.raises(ValueError, match="stalled"):
        paced.issue()
    paced.pause()
    assert paced.issue() == t[0]


def test_register_responds_only_through_input(scene):
    cfg, _, profile, actor, survey, ref, start = scene
    reg = Registration(survey, ref, start.pose)
    fixed = np.r_[reg.xy[0], 906., 0., 0., 0., 8.4]
    old = reg.target(fixed, False)
    prev = reg.view.copy()
    reg.observe_slot(0, reg.centres[0]+[.0002, -.0001])
    assert not np.array_equal(prev, reg.view)
    np.testing.assert_allclose(reg.target(fixed, False), old)
    bad = reg.centres[0] + [.0125, 0.]
    with pytest.raises(ValueError):
        reg.observe_slot(0, bad)


@pytest.mark.parametrize("privileged", [False, True])
def test_no_early_release_or_off_axis(scene, privileged):
    cfg, _, profile, _, survey, ref, start = scene
    reg = Registration(survey, ref, start.pose)
    gate = Gates(started=True, source_checked=True, closed=True, lifted=True, transport=True,
                 arrived=privileged)
    p = reg.target(np.r_[reg.xy[1], 882.08, 0., 0., 0., 7.], False)
    with pytest.raises(ValueError):
        workspace(p, reg, gate)
    gate.dest_checked = gate.arrived = True
    with pytest.raises(ValueError, match="Below destination"):
        workspace(p, reg, gate)
    p[2] = reg.align_m
    workspace(p, reg, gate)
    p[0] += .004
    with pytest.raises(ValueError):
        workspace(p, reg, gate)


@pytest.mark.parametrize("dry", (False, True))
def test_replay_with_latency_and_feedback(scene, dry):
    cfg, _, profile, actor, survey, ref, start = scene
    reg = Registration(survey, ref, start.pose)
    profile = clearance(profile, reg, survey)
    log = io.StringIO()
    opts = dict(source_view=np.array([-.00138, -.00023]), dest_view=np.array([-.00055, -.00014]))
    plant = Preview(profile, start, reg, log=log, lag_ticks=16, observations=opts)
    control = Cycle(cfg, actor, reg, plant, start, dry=dry)
    result = control.run()
    rows = [json.loads(line) for line in log.getvalue().splitlines()]
    decisions = [r for r in rows if r["kind"] == "policy"]
    x = np.stack([r["obs"] for r in decisions])
    steps = H if dry else 389
    assert x.shape == (steps, 42) and np.max(abs(x[:, 16:22])) > 0.
    assert [r["k"] for r in decisions] == list(range(steps))
    assert all(np.diff([r["source_s"] for r in decisions]) > 0.)
    assert result["motion"]["ticks"] >= 4*steps
    assert all(np.diff([r["k"] for r in rows if r["kind"] == "event"]) >= 0)
    assert set(r[1] for r in plant.commands) == {10, 20}
    assert result["release_command_sent"] != dry
    if dry:
        assert not plant.events and result["motion"]["barriers"] == 1
    else:
        # Verify that actual network output responded to the revised visual coordinate.
        assert np.linalg.norm(np.array(decisions[49]["target"][:2])-reg.axis[0]) < .0001
        # The last actor input is filtered. The independent check then pins the release axis.
        last = next(r for r in rows if r["kind"] == "visual_input" and r["k"] == decisions[-1]["k"])
        assert np.linalg.norm(np.array(decisions[-1]["target"][:2])-last["filtered_xy_m"]) < .0001
        np.testing.assert_allclose(reg.axis[1], reg.centres[1]+opts["dest_view"])
        assert np.linalg.norm(plant.release_state.pose[:2]-reg.axis[1]) <= .001
        assert plant.events.count("close") == plant.events.count("release") == 1
    for y in (SOURCE, INSERT, RETRACT):
        assert np.all(np.diff(y)>0)


@pytest.mark.parametrize("failure", ["nan", "early_close", "drop", "drift", "stall", "frozen", "branch"])
def test_actor_and_feedback_faults_cannot_release(scene, failure):
    cfg, _, profile, actor, survey, ref, start = scene
    reg = Registration(survey, ref, start.pose)
    plant = Preview(profile, start, reg)
    def bad(x):
        a = actor(x).clone()
        k = round(x[0,0].item() * (H-1))
        if failure == "nan":
            a[0, 2] = torch.nan
        if failure == "early_close":
            a[0, 6] = 8.
        if failure == "drop" and k == 186:
            a[0, 6] = 7.3
        if failure == "drift" and k == 388:
            a[0, 1] += 4.
        return a
    if failure == "stall":
        plant.delay.extend([(start.pose, start.q)]*1000)
    if failure == "frozen":
        plant.read = lambda: start
    c = Cycle(cfg, bad, reg, plant, start, dry=False)
    if failure == "branch":
        c.motion.ik.solve = lambda *args, **kwargs: start.q + .1
    with pytest.raises(ValueError):
        c.run()
    assert "release" not in plant.events
    if failure in ("drop", "drift"):
        assert "close" in plant.events


def test_incorrect_start_prevents_first_command(scene):
    cfg, _, profile, actor, survey, ref, s = scene
    reg = Registration(survey, ref, s.pose)
    start = Reading(s.pose, s.q + .05, s.width, 0.)
    plant = Preview(profile, start, reg)
    with pytest.raises(ValueError):
        Cycle(cfg, actor, reg, plant, start, dry=False)
    assert not plant.commands and not plant.events


def test_refuse_old_dry_proof(scene):
    with pytest.raises(ValueError):
        deploy.prior_dry(str(ga.ROOT / "runs/20261219T030806697758Z_dry"), {})
    with pytest.raises(ValueError):
        deploy.prior_dry("../arbitrary", {})


def test_no_noninteractive_authorization(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("RUN STREAM SINGLE AG4 BE4\n"))
    with pytest.raises(ValueError):
        deploy.manual("single", "anything", None, None)


@pytest.mark.parametrize("args", (["dry", "--press"], ["single", "--prior", ""],
                                  ["single", "--press"], ["check", "--prior", "x"]))
def test_bad_mode_does_not_reach_hardware(tmp_path, monkeypatch, args):
    monkeypatch.setattr(deploy, "RUNS", tmp_path)
    with pytest.raises(SystemExit) as exc:
        deploy.main(args)
    assert exc.value.code == 2 and not list(tmp_path.iterdir())


def test_second_observation_recording(scene, tmp_path):
    # Independently repeat the dual-camera registration from a separate V4
    # run. Its high end pose is never accepted as this program's dry proof.
    cfg, _, profile, actor, _, ref, _ = scene
    root = ga.ROOT / "runs/20261219T030806697758Z_dry"
    survey = ga.Survey(ga.PAIR, ga.read(ga.A / "wrist_d435.intrinsics.json"),
                       ga.read(ga.A / "side_d415.intrinsics.json"))
    def rgb(path):
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    frame = ga.read(root / "observation/frame.json")
    survey.register(rgb(root / "observation/wrist_original.png"), rgb(root / "before_motion.png"),
                    frame["T_base_flange"], tmp_path)
    obs = ga.read(root / "arrived_obs3.json")
    state = Reading(np.asarray(obs["tcp"]), np.asarray(obs["joint_rad"]), obs["width_m"], 0.)
    reg = Registration(survey, ref, state.pose)
    checked = clearance(profile, reg, survey)
    assert .001 < np.max(np.linalg.norm(reg.delta, axis=1)) < .003
    for name, dry in (("high", True), ("contact", False)):
        result, _ = plan(cfg, checked, actor, survey, ref, state, tmp_path / name, dry,
                         check_press=not dry)
        assert result["steps"] == (H if dry else 389) and not result["hardware_opened"]
        if dry:
            deploy.check_return(cfg, result, state.width)
        else:
            assert result["simulated_release"] and result["press_path_checked"]
