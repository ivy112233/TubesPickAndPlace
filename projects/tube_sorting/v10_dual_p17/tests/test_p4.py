"""Replay recorded readings only. Motion requests are intercepted before transport."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import torch
from ppo import live
from ppo.policy_io import Reading, tool_xyz
from v5_dual.servo import confirm_insert
from v5_dual.workflow import align
from v10_dual_p3 import controller as baseline
from v10_dual_p17 import controller as update
from v10_dual_p17.archive import events, read_start, read_survey, rgb
from v10_dual_p17.place_optics import INSERT_XY_MM
from v10_dual_p17.policy import Policy
from v10_dual_p17.replay import replay

RUN = Path("output/ppo/v10_dual_p3/20261227_184654_911437_v10_gui/20261227_184830_244933_AE4_BE4_pick")
PAIR = ("AE4", "BE4")


@pytest.fixture(scope="module")
def model4():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return Policy()


def loaded_history(module, net):
    cfg, _, profile = live.settings()
    start = read_start(RUN)
    survey = read_survey(RUN, PAIR, net)
    plan = module.prepare(cfg, survey, start, profile)
    journal = events(RUN)
    real = [e for e in journal if e["kind"] == "v10_rgb"]
    seen = [e for e in real if e["part"] == 1]
    width = next(e["width_m"] for e in journal if e["kind"] == "command" and e["k"] == 10)
    samples = iter(
        Reading(np.array(e[field]), np.array(e["q"]), width, e["t"])
        for e in seen for field in ("pose", "after_inference_pose")
    )
    frames, steps, rows = [], [], []

    def photo(name, current):
        assert name == seen[len(frames)]["label"]
        frames.append(name)
        return [rgb(RUN / (name + "_" + v + ".png")) for v in ("wrist", "side")]

    io = SimpleNamespace(
        profile=plan.profile,
        stationary=lambda current: next(samples),
        photo=photo,
        record=lambda kind, **fields: rows.append(dict(kind=kind, **fields)),
    )
    arm = module.Cycle(cfg, plan, start, io, net)
    arm.actor.handoff()
    arm._orient(arm.reg, 1)
    arm.crossing_m = (
        plan.profile["rack_batch"]["crossing_z_m"]
        + real[4]["after_inference_pose"][2] - plan.reg.grip_z_m
    )
    arm.trim = lambda stage, action: steps.append(dict(name="micro", local_mm=action))
    arm.move = lambda name, xy, z_m, **kw: steps.append(dict(name=name, xy_m=xy, z_mm=z_m*1000))
    with pytest.raises(ValueError) as stopped:
        align(arm, 1)
    return dict(
        reason=str(stopped.value), frames=frames, steps=steps, rows=rows,
        z_mm=float(arm.current.pose[2]*1000), crossing_mm=arm.crossing_m*1000,
        held_width_feedback_mm=width*1000, hardware_operated=False, outcome=None,
    )


def test_p3_goes_below_neighbours_p4_stays_high(model4):
    old = loaded_history(baseline, model4)
    new = loaded_history(update, model4)
    assert old["reason"] == "insert_not_confirmed" and len(old["frames"]) == 6
    assert [e["name"] for e in old["steps"]] == [
        "micro", "correct_1_0", "correct_1_1", "retry", "correct_1_1"
    ]
    assert old["steps"][1]["z_mm"] < old["crossing_mm"]
    assert "BE4 高位未对准" in new["reason"] and "禁止下降" in new["reason"]
    assert len(new["frames"]) == 2 and new["z_mm"] > new["crossing_mm"]
    assert [e["name"] for e in new["steps"]] == ["micro"]


def test_original_history_and_occupancy(model4):
    x = replay(RUN, model4)
    shots = [e for e in events(RUN) if e["kind"] == "v10_rgb"]
    assert x["counts"] == [5, 6] and x["legacy_place_history"]
    assert x["nominal_planes_m"][1, 1] == pytest.approx(.274)
    assert x["history_planes_m"][1, 1] == pytest.approx(.2634)
    for y, old in zip(x["predictions"], shots):
        for key in ("raw_mm", "recurrent_mm", "memory", "hidden_norm"):
            np.testing.assert_array_equal(y[key], old[key])
        if y["part"] == 0:
            np.testing.assert_array_equal(y["control_mm"], old["control_mm"])
        else:
            assert y["place_rim"]["in_cell"] and y["place_rim"]["slot"] == "BE4"
            assert y["control_mm"][2] == old["raw_mm"][2]
    assert [y["frame_confirmation_only"] for y in x["predictions"] if y["k"] == 2] == [
        True, True, False, False
    ]
    high = x["predictions"][5]
    np.testing.assert_allclose(high["place_rim"]["delta_m"] * 1000, [2.92842, -1.45564], atol=1.e-5)
    assert high["raw_mm"][1] < 0 < high["control_mm"][1]


def high_arm(net):
    cfg, _, profile = live.settings()
    start = read_start(RUN)
    survey = read_survey(RUN, PAIR, net)
    control = update.prepare(cfg, survey, start, profile)
    io = Mock(profile=control.profile)
    arm = update.Cycle(cfg, control, start, io, net)
    arm._orient(arm.reg, 1)
    arm.actor.handoff()
    arm.crossing_m = control.profile["rack_batch"]["crossing_z_m"]
    frame = next(e for e in events(RUN) if e["kind"] == "v10_rgb" and e["part"] == 1)
    arm.current = Reading(np.array(frame["pose"]), np.array(frame["q"]), .0049, frame["t"])
    arm.move = Mock()
    io.stationary.side_effect = lambda current: current
    return arm


def at_error(arm, mm):
    return dict(in_cell=True, error_m=mm*.001, xy_m=arm.tcp()[:2]+[mm*.001, 0.])


def test_no_descent_after_unrealized_xy(model4):
    arm = high_arm(model4)
    arm.place_row = at_error(arm, .49)
    arm.io.photo.return_value = (None, None)
    with patch.object(arm.plan.place, "measure", return_value=arm.place_row) as read:
        with pytest.raises(ValueError, match="禁止下降"):
            arm.correct(1, 1, np.array([0, .49, 0]))
    assert [c.args[0] for c in arm.move.call_args_list] == [
        "place_center", "place_recenter", "place_recenter"
    ]
    assert all(c.args[2] == arm.current.pose[2] for c in arm.move.call_args_list)
    assert read.call_count == 3 and arm.actor.hidden is None


def test_confirmed_high_descent_has_no_lateral_command(model4):
    arm = high_arm(model4)
    arm.place_row = at_error(arm, .49)
    arm.io.photo.return_value = (None, None)
    with patch.object(arm.plan.place, "measure", return_value=at_error(arm, .18)):
        arm.correct(1, 1, np.array([0., .49, 0.]))
    assert arm.move.call_count == 2
    name, xy, z = arm.move.call_args.args
    assert name == "correct_1_1" and z < arm.crossing_m
    # P15 preserves the last verified command origin. The measured stop
    # remains the safety corridor and has no horizontal policy increment.
    first, requested, _ = arm.move.call_args_list[0].args
    assert first == "place_center"
    np.testing.assert_array_equal(xy, requested)
    stopped = tool_xyz(arm.current.pose)[:2]
    np.testing.assert_array_equal(arm.reg.axis[1], stopped)
    correction, = [c.kwargs for c in arm.io.record.call_args_list if c.args[0] == "correction"]
    np.testing.assert_array_equal(correction["local_mm"], np.zeros(3))
    np.testing.assert_array_equal(correction["base_xy_mm"], np.zeros(2))
    np.testing.assert_array_equal(correction["feedback_target_xy_m"], stopped)


def test_direct_high_descent_remains_at_feedback_xy(model4):
    arm = high_arm(model4)
    arm.place_row = at_error(arm, .18)
    arm.correct(1, 1, np.array([0., .18, 0.]))
    assert arm.move.call_count == 1
    name, xy, z = arm.move.call_args.args
    assert name == "correct_1_1" and z < arm.crossing_m
    np.testing.assert_array_equal(xy, tool_xyz(arm.current.pose)[:2])
    assert arm.place_aim_m is None
    arm.io.photo.assert_not_called()


def test_reject_ambiguous_or_off_cell_view(model4):
    arm = high_arm(model4)
    eye = arm.plan.place
    with pytest.raises(ValueError, match="原选孔"):
        eye.check_high(dict(in_cell=False), arm.current.pose, arm.crossing_m, final=False)
    with pytest.raises(ValueError, match="管口上方"):
        eye.check_high(at_error(arm, 0.), arm.current.pose, arm.current.pose[2], final=True)
    with patch.object(live, "wrist_measurement", side_effect=ValueError("ambiguous")):
        with pytest.raises(ValueError, match="ambiguous"):
            eye.measure(rgb(RUN/"place_00_K0_wrist.png"), arm.current.pose, arm.reg)
    arm.move.assert_not_called()


def test_high_limit_matches_final_gate():
    assert confirm_insert(np.array([INSERT_XY_MM, 0., 0.]), 30.6)
    assert not confirm_insert(np.array([np.nextafter(INSERT_XY_MM, np.inf), 0., 0.]), 30.6)
    assert not confirm_insert(np.array([0., 0., .401]), 30.6)
    assert not confirm_insert(np.zeros(3), 31.251)


def test_tracking_prior_uses_old_unobstructed_frames_only(model4):
    from v10_dual_p17.frames import PLACE_BIAS_MM
    from v10_dual_p17.place_optics import REFERENCE

    assert PLACE_BIAS_MM == pytest.approx(0.43062342)
    arm = high_arm(model4)
    assert all(row["order"].startswith("20261225") for row in REFERENCE["samples"])
    pose = arm.current.pose.copy()
    pose[2] = arm.heights[1, 1]
    for z in (0., -.32, .32):
        out = arm.plan.planes.correction(1, 1, pose, np.array([0.,0.,z]),
                                          arm.rotations[1], straight_place=True)
        assert abs(out["target_z_m"] - arm.reg.align_m) <= 0.00026 + 1.e-12
        assert out["descent_bias_mm"] == PLACE_BIAS_MM
    for k in (0, 2):
        p = arm.plan.planes.correction(1, k, pose, np.zeros(3), arm.rotations[1], straight_place=True)
        assert p["descent_bias_mm"] == 0
    assert arm.heights[1, 2] == pytest.approx(.257)
    assert arm.plan.profile["release_z_m"] == pytest.approx(.243)


def test_no_transfer_of_the_straight_aim_to_turned_slots(model4):
    from v10_dual_p17.gui.planning import select_order
    from v10_dual_p17.policy import YAW

    cfg, _, profile = live.settings()
    survey = read_survey(RUN, PAIR, model4)
    turned = next(k for k, yaw in YAW.items() if k.startswith("B") and yaw and not survey.inventory["B"][k[1:]])
    selected = select_order(survey, ("AE4", turned))
    plan = update.prepare(cfg, selected, read_start(RUN), profile)
    np.testing.assert_array_equal(plan.reg.centres, plan.place.grid.centres)
    assert plan.planes.flange_m[1, 1] > plan.profile["rack_batch"]["crossing_z_m"]


def test_p4_no_unsafe_second_try(model4):
    arm = high_arm(model4)
    arm.retry(1)
    assert arm.move.call_args.args[0] == "retry"
    np.testing.assert_array_equal(arm.move.call_args.args[1], arm.tcp()[:2])
    assert arm.move.call_args.args[2] == pytest.approx(.274)
    assert arm.move.call_args.args[2] > arm.crossing_m


def test_high_state_packets_show_measured_alignment(model4):
    import json
    from v10_dual_p17.gui import session
    from v10_dual_p17.gui.window import Window

    arm = high_arm(model4)
    ui = Mock(stopping=False)
    log = session.PanelIO.__new__(session.PanelIO)
    log.rig = Mock()
    with (
        patch.object(session.Station, "record"),
        patch.object(session, "snapshots", return_value={}),
        patch.object(session, "emit") as send,
    ):
        log.record("place_axis", label="axis_03_K1", attempt=1,
                   extra_views_left=2, stopped_error_mm=.24, place_rim={
            "inliers": 11, "slot": "BE4", "error_m": 0.00024})
        log.record("place_verified", k=1, slot="BE4", error_mm=.24,
                   stopped_z_m=.274, crossing_z_m=arm.crossing_m)
        for call in send.call_args_list:
            data = dict(kind=call.args[0], **call.kwargs)
            json.dumps(data, allow_nan=False)
            Window.receive(ui, data)
    assert len(ui.note.call_args_list) == 2
    assert "0.240 mm" in ui.note.call_args_list[0].args[0]
    assert "允许竖直下降" in ui.note.call_args_list[1].args[0]
