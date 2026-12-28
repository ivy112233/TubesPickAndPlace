"""Offline tests using archived RGB, an unmodified grid02 actor and simulated feedback."""
from __future__ import annotations

import io
import json
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import approach, cycle as cycle_module, live
from . import deploy, hardware, review
from .cycle import MAX_FINE, Cycle, fine_response, fine_scale
from .hardware import Live
from .policy_io import Action, CELL_PITCH_M, Reading, Registration, SERVO_Z_M, ga, tool_xyz
from .replay_io import Preview
from .sensing import Alignment, clearance
from .test_live import Plant, bench
from .replay import frames, table

STOP = ga.ROOT / "runs/20261219T075022058655Z_pick"


@pytest.mark.parametrize("outcome", ["aligned", "limit", "stalled"])
@pytest.mark.parametrize("dest", [False, True])
def test_fine_budget_counts_only_measured_responses(monkeypatch, outcome, dest):
    cfg, opts, _ = live.settings()
    now = [0.]
    monkeypatch.setattr(cycle_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    start = Reading(np.r_[.28, .118, .257 if dest else SERVO_Z_M, ga.DOWN], np.zeros(6), .005 if dest else .01, 0.)
    action = Action(48, None, None, np.r_[np.zeros(6), 7. if dest else 8.4], start.pose, start.pose)
    reg = SimpleNamespace(pair=ga.PAIR, down=ga.DOWN, align_m=.257, axis=np.tile(tool_xyz(start.pose)[:2], (2, 1)),
                          valid_slot=lambda *_: True, measured=lambda p, _: p)
    reg.observe_slot = lambda j, xy: reg.axis.__setitem__(j, xy)
    attempts = []

    def infer(state, released):
        target = state.pose.copy()
        target[0] += .0002
        return Action(48 if dest else 49, None, None, action.u, target, target)

    def settle(step):
        nonlocal state
        now[0] += 2.5 if outcome == "stalled" else 1.
        if outcome != "stalled" and len(attempts) not in (3, 6):
            state = Reading(step.target.copy(), start.q, start.width, now[0])
        return state

    def capture(event, step, stop, *, attempt, anchor):
        assert attempt == len(attempts) and step.k == 48
        aligned = outcome == "aligned" and attempt == 7
        if dest:
            assert event == "dest_verified" and not cycle.io.report.get("destination_verified")
            np.testing.assert_array_equal(step.target[2:], start.pose[2:])
            gap = .0008 if aligned else .0015
            return stop, Alignment(tool_xyz(stop.pose)[:2] + [gap, 0.], aligned, peak_m=gap)
        return stop, Alignment(stop.pose[:2] + [.0008, 0.], aligned, 1. if aligned else 4.)

    state = start
    cycle = Cycle.__new__(Cycle)
    cycle.dry, cycle.preview, cycle.reg = False, None, reg
    cycle.gate = SimpleNamespace(closed=dest, source_checked=dest, arrived=dest, lifted=dest,
                                 dest_checked=False, released=False)
    cycle.observed, cycle.fused = [46, 46 if dest else None], [None, None]
    cycle.capture_timeout = cfg["arm"]["motion_timeout_s"]
    cycle.policy = SimpleNamespace(last=action.u, infer=infer)
    cycle.motion = SimpleNamespace(anchor_at_rest=lambda s: None, move=attempts.append, settle=settle)
    cycle.io = SimpleNamespace(opts=opts, report={}, stationary=lambda s: s, record=lambda *a, **kw: None)
    cycle._capture = capture
    result = Alignment(start.pose[:2] + [.0008, 0.], False, 4.)
    report = cycle.io.report
    if dest:
        result = Alignment(tool_xyz(start.pose)[:2] + [.0015, 0.], False, peak_m=.0015)
        report = cycle.io.report.setdefault("dest_fine", {})
    if outcome == "aligned":
        cycle.refine(action, state, result, destination=dest)
        assert (report["fine_attempts"], report["fine_rounds"]) == (7, 5)
    elif outcome == "limit":
        with pytest.raises(ValueError, match="6 轮有效精调"):
            cycle.refine(action, state, result, destination=dest)
        assert (report["fine_attempts"], report["fine_rounds"]) == (8, 6)
    else:
        with pytest.raises(TimeoutError, match="无有效响应"):
            cycle.refine(action, state, result, destination=dest)
        assert report["fine_rounds"] == 0
        assert now[0] == cycle.capture_timeout
        responses = report["fine_responses"]
        assert [r["scale"] for r in responses] == pytest.approx([1., 1.8, 3.24, 5.832, 6., 6.])
        steps_mm = [(a.target[0] - start.pose[0])*1000 for a in attempts]
        assert steps_mm == pytest.approx([.2, .36, .648, 1.1664, 1.2, 1.2])
    if dest:
        assert bool(cycle.io.report.get("destination_verified")) == (outcome == "aligned")


@pytest.fixture(scope="module")
def wrist_scene(tmp_path_factory, recording):
    _, opts, profile, cfg, _ = ga.settings()
    actor = ga.load()
    survey, ref = ga.recorded(tmp_path_factory.mktemp("visual"))
    row = ref["observation"]
    start = Reading(np.asarray(row["flange_pose_m_rad"]), np.asarray(row["joint_rad"]), ref["width"], 0.)
    return cfg, opts, profile, actor, survey, ref, start


def test_wrap_and_missing_exposure():
    p = np.zeros(6)
    p[3] = np.pi-.01
    q = p.copy()
    q[3] = -np.pi+.01
    s = [(1., p), (1.01, q)]
    mid = approach.interpolate(s, 1.005)
    assert abs(abs(mid[3])-np.pi) < 1.e-9
    assert approach.interpolate(s, 1.011) is None
    assert approach.interpolate([(1., p), (1.1, q)], 1.05) is None
    assert approach.consistent([np.zeros(2)]) is None
    assert approach.consistent([np.zeros(2), np.array([.002, 0.])]) is None
    assert approach.displacement(np.zeros((7, 2)), np.zeros((8, 2)), np.zeros(2))[0] is None


def test_moving_camera_offline(wrist_scene, tmp_path, monkeypatch):
    _, _, _, _, survey, ref, start = wrist_scene
    reg = Registration(survey, ref, start.pose)
    logged = []
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(approach, "time", clock)
    camera = approach.Approach(approach.reference_views(survey), tmp_path,
                               lambda kind, **row: logged.append(row))
    # Use interleaved frames that never appear in the reference set.
    ids = [(0, 1081), (0, 1087), (0, 1099), (1, 2103), (1, 2107), (1, 2111)]
    images = frames("wrist_d435", {i for _, i in ids})
    wrist, arm = table("wrist_d435.frames"), table("arm_state")
    t = [int(r["xy_ns"])*1.e-9 for r in arm]
    fields = ("flange_x_m", "flange_y_m", "flange_z_m", "roll_rad", "pitch_rad", "yaw_rad")
    try:
        for count, (j, i) in enumerate(ids):
            exposure = float(wrist[i]["device_stamp_ms"])*.001
            now = exposure+.04
            n = np.searchsorted(t, exposure)
            for h in (n-1, n):
                camera.sample(t[h], np.array([float(arm[h][f]) for f in fields]))
            pose = approach.interpolate(camera.history, exposure)
            frame = SimpleNamespace(source_timestamp_ms=exposure*1000, source_frame_number=i,
                                    color=cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR))
            k = 22+count*5 if not j else 320+count*5
            camera.update(j, k, pose, frame, reg)
            assert camera.pending is not None, i
            # Only tests wait. In production, poll() never blocks the command thread.
            camera.pending[0].result(timeout=3.)
            camera.poll(j, k+1, reg)
            camera.update(j, k+5, pose, frame, reg)
            assert camera.pending is None
        assert all(r["frame"] != r["reference_index"] for r in logged)
        assert all(any(r["slot"] == name and r["fused_xy_m"] is not None
                       for r in logged) for name in ga.PAIR)
        assert all(r["matches"] >= 8 for r in logged if r["accepted"])
    finally:
        camera.close()


@pytest.fixture(scope="module")
def photos(recording):
    # The aborted run contains just one post-update exposure. Additional images
    # are independent V4 recordings for a controlled test, not a real retry.
    names = ["source_view_0", "source_view_1", "source_verified_0"]
    images = [cv2.imdecode(np.fromfile(STOP / (n+"_wrist.png"), dtype=np.uint8), 1) for n in names]
    saved = frames("wrist_d435", {1420, 1659, 1660})
    return images+[cv2.cvtColor(saved[i], cv2.COLOR_RGB2BGR) for i in (1420, 1659, 1660)]


class CameraPreview(Preview):
    """Run Live.image_check, replacing only frame acquisition and the physical plant."""
    image_check = Live.image_check

    def __init__(self, scene, reg, out, sequence):
        _, self.opts, profile, _, _, _, start = scene
        super().__init__(profile, start, reg, log=io.StringIO())
        self.report = dict(fine_attempts=0, fine_rounds=0, source_checks=[])
        self.rig = SimpleNamespace(out=out, wrist=SimpleNamespace(serial="801212071416"))
        self.pitch = 58.5699452585671
        self.tracker = None
        self.photos = iter(sequence)
        self.number = 0

    def stationary(self, state):
        return self.read()

    def pair(self, label, *, after_s):
        self.number += 1
        self.t += .04
        self.state = Reading(self.state.pose, self.state.q, self.width, self.t, self.force)
        return SimpleNamespace(source_frame_number=self.number, timestamp=self.t, color=next(self.photos)), None

    def event(self, name, a, state):
        result = super().event(name, a, state)
        if name.startswith("source"):
            return self.image_check(name, state)
        return result


def run_test(scene, out, sequence):
    cfg, _, _, actor, survey, ref, start = scene
    reg = Registration(survey, ref, start.pose)
    plant = CameraPreview(scene, reg, out, sequence)
    plant.observations[(0, 27)] = reg.centres[0]+[.0002, -.00015]
    cycle = Cycle(cfg, actor, reg, plant, start, dry=False, pick_only=True)
    return cycle, plant


@pytest.mark.parametrize("command_mm, along_mm, threshold_mm, responded", [
    (.4, .099, .1, False), (.4, .1, .1, True),
    (1., .149, .15, False), (1., .15, .15, True),
    (.4, -.4, .1, False), (.4, 0., .1, False),
])
def test_fine_response_uses_signed_projection(command_mm, along_mm, threshold_mm, responded):
    g = live.settings()[1]["grasp"]
    command = np.array([command_mm, 0.]) / 1000
    start = np.array([.2813, .0813])
    actual = (start + np.array([along_mm, .5]) / 1000) - start
    row = fine_response(g, command, actual, 1.8, command, command, False, previous_responded=True)
    assert row["responded"] is responded
    assert row["threshold_m"] * 1000 == pytest.approx(threshold_mm)
    assert row["response_fraction"] == pytest.approx(along_mm / command_mm)
    assert row["next_scale"] == pytest.approx(1. if responded else 3.24)


def test_fine_gain_waits_for_consecutive_responses():
    g = live.settings()[1]["grasp"]
    delta = np.array([.0004, 0.])
    scale, previous = 1., False
    for moved, expected in [(False, 1.8), (False, 3.24), (False, 5.832),
                            (True, 5.832), (True, 3.24), (True, 1.8), (True, 1.)]:
        row = fine_response(g, delta, delta*moved, scale, 2*delta, delta, False,
                            previous_responded=previous)
        scale, previous = row["next_scale"], row["responded"]
        assert scale == pytest.approx(expected)


def test_fine_gain_resets_and_respects_step_bounds():
    g = live.settings()[1]["grasp"]
    delta = np.array([.001, 0.])
    for remaining, aligned in [(-delta, False), (delta, True)]:
        row = fine_response(g, delta, np.zeros(2), 5.832, delta, remaining, aligned)
        assert row["next_scale"] == 1.
    assert fine_scale(g, delta, 2*delta, 1.8) == pytest.approx(1.2)
    assert fine_scale(g, delta, .55*delta, 1.8) == 1.
    assert fine_scale(g, delta, 2*delta, 3.24) == pytest.approx(1.2)
    assert fine_scale(g, .3*delta, .4*delta, 3.24) == pytest.approx(1.8)
    assert fine_scale(g, .3*delta, .22*delta, 3.24) == 1.
    assert fine_scale(g, .2*delta, .42*delta, 5.832) == pytest.approx(3.24)
    diagonal = np.array([.00006, .00008])
    gain = fine_scale(g, diagonal, 10*diagonal, 20.)
    assert np.linalg.norm(gain * diagonal) == pytest.approx(.0012)
    rounded = np.array([0., np.nextafter(.0012, np.inf)])
    assert fine_scale(g, rounded, 2*rounded, 1.) == 1.
    with pytest.raises(ValueError, match="not bounded"):
        fine_scale(g, 2*delta, 3*delta, 1.8)


@pytest.mark.parametrize("stalled_rounds", [0, 1, 3, 5, 6])
def test_source_refines_beyond_two_mm_before_descent(wrist_scene, tmp_path, monkeypatch, stalled_rounds):
    # Simulate a fixed mouth far enough away that even the final aligned
    # gripper axis is more than 2 mm from the original OBS3 prediction.
    frames = [np.zeros((480, 640, 3), np.uint8) for _ in range(2*(MAX_FINE+stalled_rounds+2))]
    cycle, plant = run_test(wrist_scene, tmp_path, frames)
    plant.observations.clear()
    reg = cycle.reg
    offset = np.array([.00144, -.00192])
    mouth = reg.centres[0] + offset
    assert not reg.valid_slot(0, mouth, moving=True)
    assert not reg.valid_slot(1, reg.centres[1] + offset)
    assert not reg.valid_slot(0, mouth + [CELL_PITCH_M, 0.])

    def detect(image, pose, opts, pitch, serial, number, stamp, *, verify):
        residual = np.linalg.norm(mouth - pose[:2]) * pitch / CELL_PITCH_M
        return dict(xy_m=mouth, residual_px=residual, detector="pale_rim_ransac",
                    pixel_uv=opts["grasp"]["setpoint_px"], frame=number, verify=verify)

    monkeypatch.setattr(hardware, "detect_mouth", detect)
    if stalled_rounds:
        # Freeze the simulated motors for the requested steps, including spline completion.
        issue, settle = plant.issue, plant.settle

        def stalled_issue(k, q, p, pct, check):
            if 0 < plant.report["fine_attempts"] <= stalled_rounds:
                q, p = plant.state.q, plant.state.pose
            issue(k, q, p, pct, check)

        def stalled_settle(p, q, check):
            if 0 < plant.report["fine_attempts"] <= stalled_rounds:
                p, q = plant.state.pose, plant.state.q
            return settle(p, q, check)

        monkeypatch.setattr(plant, "issue", stalled_issue)
        monkeypatch.setattr(plant, "settle", stalled_settle)
    result = cycle.run()
    checks = plant.report["source_checks"]
    responses = plant.report["fine_responses"]
    if stalled_rounds:
        assert responses[0]["along_command_m"] == 0. and responses[0]["next_scale"] == 1.8
        assert len(responses) == stalled_rounds+1
        assert responses[-1]["responded"] and responses[-1]["next_scale"] == 1.
        rows = list(map(json.loads, plant.log.getvalue().splitlines()))
        step = [r for r in rows if r["kind"] == "fine"][1]
        assert step["scale"] == 1.8
        np.testing.assert_allclose(np.subtract(step["target"][:2], step["pose"][:2]),
                                   1.8*np.array(step["ppo_delta_m"]))
        assert step["target"][2:] == step["pose"][2:]
    else:
        assert all(r["scale"] == 1. for r in responses)
    assert not checks[0]["aligned"] and checks[-1]["aligned"]
    assert len(checks) == plant.report["fine_attempts"] + 1
    assert plant.report["fine_rounds"] == len(responses) - stalled_rounds
    assert max(checks[-1]["residuals_px"]) <= plant.opts["grasp"]["tolerance_px"]
    assert np.linalg.norm(reg.axis[0] - reg.centres[0]) > .002
    assert result["events"]["source_verified"] < result["events"]["close"]


def test_real_failure_then_verified_retry(wrist_scene, tmp_path, photos):
    cycle, plant = run_test(wrist_scene, tmp_path, photos)
    result = cycle.run()
    assert result["steps"] == 157 and result["pick_only"] and not result["transfer_started"]
    assert result["events"]["source_verified"] == 48 and result["events"]["close"] == 85
    rows = list(map(json.loads, plant.log.getvalue().splitlines()))
    checks = plant.report["source_checks"]
    assert [r["aligned"] for r in checks] == [False, True]
    assert abs(checks[0]["residuals_px"][0]-2.465) < .1 and max(checks[1]["residuals_px"]) <= 2.
    assert plant.report["fine_rounds"] == 1
    fine, = [r for r in rows if r["kind"] == "fine"]
    assert fine["k"] == 48 and fine["probe_k"] == 49
    assert fine["target"][2:] == fine["pose"][2:]
    assert np.linalg.norm(np.subtract(fine["target"][:2], fine["pose"][:2])) <= .0012
    assert [r["k"] for r in rows if r["kind"] == "policy"] == list(range(157))
    first = next(r for r in rows if r["kind"] == "visual_input")
    assert first["k"] == 27
    np.testing.assert_allclose(np.array(first["filtered_xy_m"])-cycle.reg.centres[0],
                               .28*np.array([.0002, -.00015]))
    assert plant.events.count("close") == 1 and "release" not in plant.events
    print("AG4", [r["residuals_px"] for r in checks], "retry mm",
          np.subtract(fine["target"][:3], fine["pose"][:3])*1000)


def test_repeated_error_stops_without_descent(wrist_scene, tmp_path, photos):
    cycle, plant = run_test(wrist_scene, tmp_path, photos[:2]+photos[2:4]*(MAX_FINE+1))
    with pytest.raises(ValueError, match="6 轮有效精调"):
        cycle.run()
    assert plant.report["fine_rounds"] == 6
    assert "source_verified" not in cycle.events and "close" not in plant.events
    assert cycle.policy.step == 49 and all(k <= 48 and pct == 10 for k, pct, _ in plant.commands)
    assert plant.state.pose[2] > .2385 and not cycle.gate.source_checked


def test_no_alignment_on_one_good_frame(wrist_scene, tmp_path, photos):
    cycle, plant = run_test(wrist_scene, tmp_path, photos[:2]+[photos[2], photos[-1]])
    with pytest.raises(StopIteration):
        cycle.run()
    assert not plant.report["source_checks"][0]["aligned"]
    assert "close" not in plant.events and not cycle.gate.source_checked


def test_async_updates_and_retry_through_full_cycle(bench, tmp_path, photos, monkeypatch):
    """Real clock, mock motors and moving measurements. Stationary frames are recorded."""
    setup, survey, start, originals = bench
    plant = Plant(tmp_path, setup, start, survey, originals)
    reg = Registration(survey, setup.ref, start.pose)
    profile = clearance(setup.profile, reg, survey)
    original_feedback, original_pair = plant.pick_feedback, plant.next_pair
    sequence = list(photos)

    def sensor():
        feedback = original_feedback()
        # A camera exposure between two cached feedback samples.
        plant.wrist.latest = SimpleNamespace(source_frame_number=len(plant.poses),
            source_timestamp_ms=(feedback["tcp_source_s"]-.010)*1000, color=photos[0])
        return feedback

    def take_pair():
        w, s = original_pair()
        if sequence:
            w.color = sequence.pop(0)
        return w, s

    control = threading.get_ident()

    def delayed_measure(optics, reference, j, expected, p, image, path):
        assert threading.get_ident() != control
        time.sleep(.040)
        shift = expected+np.array([.0002, -.00015])
        return dict(shift_m=shift, matches=21, reference_index=reference.index, detected=22)

    monkeypatch.setattr(plant, "pick_feedback", sensor)
    monkeypatch.setattr(plant, "next_pair", take_pair)
    monkeypatch.setattr(approach, "measure", delayed_measure)
    result = deploy.stream_cycle(setup, plant, plant, tmp_path, False, reg, profile,
                                 setup.single_path, (start.pose, start.q, start.width))
    log = [json.loads(r) for r in (tmp_path/"live.jsonl").read_text().splitlines()]
    checks = ga.read(tmp_path/"io.json")
    for slot, event in zip(ga.PAIR, ("source_view", "dest_view")):
        first = next(r for r in log if r["kind"] == "visual_input" and r["slot"] == slot)
        assert first["k"] < result["events"][event]
        assert sum(r["kind"] == "approach" and r["slot"] == slot and r["accepted"]
                   and r["received_k"] <= first["k"] for r in log) >= 2
    assert not sequence and checks["fine_rounds"] == 1
    assert result["steps"] == 389 and result["release_command_sent"]
    assert result["hold"]["simulated"] and plant.jaws == [.01, .0051, .012]
    assert review.read(tmp_path)["fine_rounds"] == [1]
