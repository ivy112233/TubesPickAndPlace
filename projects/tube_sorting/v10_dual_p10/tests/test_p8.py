"""File-only regression for the AE4 to BD4 high approach. No device or plant."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from ppo import live, motion
from ppo.policy_io import Reading, tool_xyz
from v5_dual.workflow import align
from v10_dual_p10 import controller
from v10_dual_p10.archive import events, read_start, read_survey, rgb
from v10_dual_p10.gui.planning import select_order
from v10_dual_p10.gui.session import PanelIO
from v10_dual_p10.place_optics import REFERENCE, INSERT_XY_MM
from v10_dual_p10.policy import Policy, YAW
from v10_dual_p10.replay import replay

ORDER = Path("output/ppo/v10_dual_p7/20261227_215325_907592_v10_gui/20261227_215349_828163_AE4_BD4_pick")
PAIR = ("AE4", "BD4")
REF = REFERENCE["turned_high"]


def archive(net):
    cfg, _, profile = live.settings()
    survey = read_survey(ORDER, PAIR, net)
    start = read_start(ORDER)
    plan = controller.prepare(cfg, survey, start, profile)
    journal = events(ORDER)
    decisions = [r for r in journal if r["kind"] == "v10_rgb"]
    return SimpleNamespace(**locals())


@pytest.fixture(scope="module")
def data8():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return archive(Policy())


def test_replay_original_gru_and_stopped_place(data8):
    run = replay(ORDER, data8.net)
    assert run["counts"] == [6, 1] and run["source_status"] == "failed"
    assert run["closed_loop_outcome"] is None and not run["hardware_operated"]
    for old, out in zip(data8.decisions, run["predictions"], strict=True):
        for key in ("raw_mm", "control_mm", "memory", "hidden_norm", "bounded_mm", "recurrent_mm"):
            np.testing.assert_array_equal(out[key], old[key])
    io = run["source_io"]
    assert io["grip_attempted"] and io["lift_confirmed"] and io["loaded_obs3"]
    assert not io["release_attempted"] and not io["press_executed"] and not io["seating_verified"]


def test_turn_bias_excludes_bd4_and_preserves_geometry(data8):
    p = data8.plan
    assert REF["order"] == ORDER.name and REF["yaw_deg"] == YAW["BD4"] == -90
    assert set(REF["local_bias_mm"]) == {"BB6", "BC3", "BC5", "BD3"}
    assert "BD4" in REF["support"] and "BD4" not in REF["local_bias_mm"]
    for name, key in (("place_00_K0_wrist.png", "image_sha256"), ("live.jsonl", "live_sha256")):
        assert hashlib.sha256((ORDER / name).read_bytes()).hexdigest() == REF[key]
    row = data8.decisions[-1]["place_rim"]
    original = p.place.grid
    np.testing.assert_array_equal(p.reg.centres[0], original.centres[0])
    np.testing.assert_array_equal(original.centres[1], row["grid_xy_m"])
    np.testing.assert_array_equal(p.reg.xy_min, original.xy_min)
    np.testing.assert_array_equal(p.reg.xy_max, original.xy_max)
    assert original.valid_slot(1, p.reg.centres[1])
    assert original.valid_slot(1, row["xy_m"]) and p.reg.valid_slot(1, row["xy_m"])
    assert p.planes.flange_m[1, 0]*1000 == pytest.approx(REF["plane_mm"])
    aim = np.array(row["xy_m"])
    tcp = tool_xyz(np.array(data8.decisions[-1]["pose"]))[:2]
    shift = p.reg.centres[1] - original.centres[1]
    np.testing.assert_allclose(1000 * shift, [3.26018512, .32560944], atol=1.e-7)
    assert np.linalg.norm(aim - tcp) > motion.XY_TOL
    assert np.linalg.norm(aim - tcp - shift) < motion.ARRIVAL_M
    assert np.linalg.norm(aim - p.reg.centres[1]) < motion.ARRIVAL_M
    np.testing.assert_array_equal(p.reg.axis, p.reg.centres)


def test_fresh_image_not_replaced_by_the_approach(data8):
    plan = data8.plan
    old = data8.decisions[-1]
    pose = np.asarray(old["pose"])
    image = rgb(ORDER / "place_00_K0_wrist.png")
    view = plan.place.measure(image, pose, plan.reg)
    np.testing.assert_array_equal(view["xy_m"], old["place_rim"]["xy_m"])
    np.testing.assert_array_equal(view["approach_xy_m"], plan.reg.centres[1])
    np.testing.assert_array_equal(view["grid_xy_m"], plan.place.grid.centres[1])
    crossing = plan.profile["rack_batch"]["crossing_z_m"]
    check = plan.place.check_high
    assert motion.XY_TOL == .0015 and motion.ARRIVAL_M == .001 and INSERT_XY_MM == .34
    with pytest.raises(ValueError, match="3.023 mm > 1 mm"):
        check(view, pose, crossing, final=False)
    with pytest.raises(ValueError, match="超出原选孔"):
        check(dict(view, in_cell=False), pose, crossing, final=False)
    low = pose.copy()
    low[2] = crossing
    with pytest.raises(ValueError, match="未在管口上方"):
        check(view, low, crossing, final=False)
    near = pose.copy()
    near[:2] += plan.reg.centres[1] - plan.place.grid.centres[1]
    assert check(view, near, crossing, final=False) == pytest.approx(.678552416, abs=1.e-6)
    with pytest.raises(ValueError, match="0.679 mm > 0.34 mm"):
        check(view, near, crossing, final=True)


def test_out_of_view_slot_keeps_its_own_grid(data8):
    pair = ("AE4", "BB2")
    assert YAW["BB2"] == -90 and "BB2" not in REF["support"]
    other = select_order(data8.survey, pair)
    p = controller.prepare(data8.cfg, other, data8.start, data8.profile)
    assert p.reg is p.place.grid


def negative_prefix(d):
    # Historical pose and grid. The rejected tenth poll is missing. This FK point
    # is only a unit-test example giving the recorded scalar, not a measured J4.
    plan = deepcopy(d.plan)
    plan = replace(plan, reg=plan.place.grid)
    e = d.decisions[-1]
    cmds = [r for r in d.journal if r["kind"] == "command"]
    sent = [r for r in cmds if r["k"] == 11]
    pre = next(r for r in reversed(cmds) if r["k"] == 10)
    sample = Reading(np.asarray(e["pose"]), np.asarray(e["q"]), sent[0]["width_m"],
                     e["t"], sent[0]["force_n"])
    io = SimpleNamespace(profile=plan.profile, report={}, old_stamps=sent[-1]["can_stamps"])
    arm = controller.Cycle(d.cfg, plan, d.start, io, d.net)
    arm._orient(arm.reg, 1)
    arm.actor.handoff()
    arm.gate = motion.Gates(started=True, source_checked=True, closed=True,
                            lifted=True, transport=True, arrived=True)
    arm.current = sample
    arm.command, arm.last_q = np.array(pre["pose"]), np.array(pre["q"])
    arm.barriers = 11
    arm.crossing_m = plan.profile["rack_batch"]["crossing_z_m"] + d.decisions[5]["pose"][2] - arm.reg.grip_z_m
    q_bad = sample.q.copy()
    q_bad[3] += .002399454695860168
    rejected = replace(sample, q=q_bad, pose=arm.model.fk(q_bad))
    log, calls, photos = [], [], []

    def photo(name, current):
        photos.append(name)
        assert photos == ["place_00_K0"]
        return [rgb(ORDER / f"{name}_{s}.png") for s in ("wrist", "side")]

    def record(kind, **fields):
        if kind == "place_axis_stop":
            return PanelIO.record(io, kind, **fields)
        log.append(dict(kind=kind, **fields))

    def issue(k, q, pose, pct, check):
        i = len(calls)
        if i == len(sent):
            check(rejected)
            raise AssertionError("A rejected poll must not be dispatched")
        row = sent[i]
        assert k == row["k"] and pct == row["percent"]
        for key, value in (("q", q), ("pose", pose)):
            np.testing.assert_allclose(value, row[key], atol=1.e-12, rtol=0.)
        check(replace(sample, pose=np.array(row["measured_pose"]), q=np.array(row["measured_q"])))
        calls.append(i)

    io.photo, io.issue, io.record, io.stationary = photo, issue, record, lambda s: s
    with pytest.raises(ValueError, match="Outside destination axis: 1.582 mm > 1.5 mm") as caught:
        align(arm, 1)
    assert "ValueError: " + str(caught.value) == json.loads((ORDER/"result.json").read_bytes())["error"]
    assert arm.count == len(calls) == 9 and arm.counts == [0, 1]
    assert [r["kind"] for r in log] == ["v10_rgb", "segment"] and log[-1]["name"] == "micro"
    stop = io.report["place_axis_stop"]
    assert stop["slot"] == "BD4" and stop["reason"] == str(caught.value)
    np.testing.assert_array_equal(stop["q"], rejected.q)
    np.testing.assert_array_equal(stop["pose"], rejected.pose)
    np.testing.assert_array_equal(stop["axis_xy_m"], arm.reg.axis[1])
    np.testing.assert_allclose(stop["last_command_q"], sent[-1]["q"], atol=1.e-12, rtol=0.)
    return dict(sent=len(calls), photo=photos, guard=stop, synthetic_rejection=True, hardware=False)


def test_interlock_and_rejected_sample(data8):
    negative_prefix(data8)
