"""AG4 high-plane regression. Input files and function contracts only, no devices."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import torch
from ppo import live, motion
from ppo.policy_io import Reading, tool_xyz
from v5_dual.servo import clip_step
from v10_dual_p17 import controller
from v10_dual_p17.archive import events, read_start, read_survey, rgb
from v10_dual_p17.policy import Policy

ORDER = Path("output/ppo/v10_dual_p12/20261228_211515_387311_v10_gui/"
             "20261228_211543_308474_AG4_BG4_pick")


@pytest.fixture(scope="module")
def order():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net = Policy()
    rows = events(ORDER)
    initial = [e for e in rows if e["kind"] == "v10_rgb" and e["part"]][-1]
    axis, = [e for e in rows if e["kind"] == "place_axis"]
    center, = [e for e in rows if e["kind"] == "place_center"]
    return SimpleNamespace(net=net, start=read_start(ORDER), initial=initial, axis=axis,
                           center=center, survey=read_survey(ORDER, ("AG4", "BG4"), net))


def reading(row):
    return Reading(np.array(row["pose"]), np.array(row["q"]), .0049, row["t"])


@pytest.fixture
def arm(order):
    cfg, _, profile = live.settings()
    plan = controller.prepare(cfg, order.survey, order.start, profile)
    io = Mock(profile=plan.profile)
    io.stationary.side_effect = lambda s: s
    a = controller.Cycle(cfg, plan, order.start, io, order.net)
    a._orient(a.reg, 1)
    a.actor.handoff()
    a.gate.closed = a.gate.lifted = a.gate.transport = a.gate.arrived = True
    a.crossing_m = next(r for r in events(ORDER) if r["kind"] == "place_verified")["crossing_z_m"]
    a.counts[1] = 3
    a.current = reading(order.initial)
    a.place_row = order.initial["place_rim"]
    a.move = Mock()
    return a


def test_p12_end_requests_new_high_frame_without_descent(arm, order):
    def intercept(name, xy, z_m, *, trim=False):
        if name == "place_center":
            assert trim
            np.testing.assert_allclose(xy, order.center["target_xy_m"], rtol=0, atol=1.e-12)
            arm.current = reading(order.axis)
        else:
            assert name == "place_recenter" and not trim
            assert z_m == order.axis["pose"][2] > arm.crossing_m
            np.testing.assert_allclose(xy, order.axis["place_rim"]["xy_m"], rtol=0, atol=1.e-12)

    def photo(label, sample):
        if label == "axis_03_K1":
            return tuple(rgb(ORDER / f"{label}_{side}.png") for side in ("wrist", "side"))
        assert label == "axis_03_K1_02"
        raise EOFError("archive ends")

    arm.io.photo.side_effect = photo
    arm.move.side_effect = intercept
    with pytest.raises(EOFError, match="archive ends"):
        arm.correct(1, 1, np.array(order.initial["bounded_mm"]))
    assert [c.args[0] for c in arm.move.call_args_list] == ["place_center", "place_recenter"]
    assert arm.actor.hidden is None and arm.counts[1] == 3
    assert not {"place_verified", "place_descent"} & {c.args[0] for c in arm.io.record.call_args_list}


def view(arm, x, y=0.0, valid=True):
    delta = np.array([x, y]) * .001
    return dict(in_cell=valid, xy_m=tool_xyz(arm.current.pose)[:2] + delta,
                error_m=float(np.linalg.norm(delta)))


def exercise(arm, order, views):
    arm.io.photo.side_effect = [(object(), object()) for _ in views]
    with patch.object(arm.plan.place, "measure", side_effect=views):
        arm.correct(1, 1, np.array(order.initial["bounded_mm"]))


def names(arm):
    return [c.args[0] for c in arm.move.call_args_list]


def events_of(arm, kind):
    return [c.kwargs for c in arm.io.record.call_args_list if c.args[0] == kind]


@pytest.mark.parametrize("prior", [[], [.418], [.418, -.374]])
def test_last_good_view_permits_only_vertical_k2_approach(arm, order, prior):
    before = arm.current.pose.copy()
    image = object()
    arm.actor.hidden = image
    fixture = [view(arm, 0., v) for v in prior] + [view(arm, .32)]
    exercise(arm, order, fixture)
    assert names(arm) == ["place_center"] + ["place_recenter"] * len(prior) + ["correct_1_1"]
    for i, entry in enumerate(arm.move.call_args_list[:-1]):
        assert entry.args[2] == before[2] > arm.crossing_m
        if i:
            np.testing.assert_allclose(entry.args[1], fixture[i-1]["xy_m"], atol=1.e-12, rtol=0)
    _, xy, z = arm.move.call_args.args
    assert z < arm.crossing_m
    (correction,) = events_of(arm, "correction")
    np.testing.assert_array_equal(correction["feedback_target_xy_m"], tool_xyz(before)[:2])
    np.testing.assert_array_equal(xy, arm.move.call_args_list[-2].args[1])
    np.testing.assert_array_equal(arm.reg.axis[1], tool_xyz(before)[:2])
    np.testing.assert_equal(correction["local_mm"], [0, 0, order.initial["bounded_mm"][2]])
    labels = [c.args[0] for c in arm.io.photo.call_args_list]
    assert labels == ["axis_03_K1", "axis_03_K1_02", "axis_03_K1_03"][:len(fixture)]
    assert [r["label"] for r in events_of(arm, "place_axis")] == labels
    assert arm.actor.hidden is image and arm.counts[1] == 3 and not arm.high_centering
    assert events_of(arm, "place_verified")[0]["error_mm"] == pytest.approx(.32)
    arm.io.place.assert_not_called()


def test_direct_good_k1_keeps_existing_path(arm, order):
    arm.place_row = view(arm, .31)
    exercise(arm, order, [])
    assert names(arm) == ["correct_1_1"] and arm.extra_views_left == 2
    arm.io.photo.assert_not_called()


def test_retry_budget_is_shared_across_both_native_passes(arm, order):
    exercise(arm, order, [view(arm, .418), view(arm, .30)])
    assert arm.extra_views_left == 1
    arm.counts[1] = 5
    arm.place_row = order.initial["place_rim"]
    with pytest.raises(ValueError, match="0.341 mm > 0.34 mm"):
        exercise(arm, order, [view(arm, .381), view(arm, .341)])
    assert names(arm)[-2:] == ["place_center", "place_recenter"]
    assert arm.extra_views_left == 0
    assert [e["label"] for e in events_of(arm, "place_axis")] == [
        "axis_03_K1", "axis_03_K1_02", "axis_05_K1", "axis_05_K1_02"]
    assert len(events_of(arm, "place_verified")) == 1
    assert arm.counts[1] + 1 + len(events_of(arm, "place_axis")) == controller.VISION_BUDGET


def test_never_descend_after_three_bad_checks_and_reclip_fresh_xy(arm, order):
    before = tool_xyz(arm.current.pose)[:2]
    with pytest.raises(ValueError, match="0.418 mm > 0.34 mm"):
        exercise(arm, order, [view(arm, .48, -.64), view(arm, -.7, .1), view(arm, .418)])
    assert names(arm) == ["place_center", "place_recenter", "place_recenter"]
    for call, desired in zip(arm.move.call_args_list[1:], [[.48, -.64, 0.], [-.7, .1, 0.]], strict=True):
        delta = (call.args[1] - before) * 1000
        assert np.linalg.norm(delta) == pytest.approx(.52)
        np.testing.assert_allclose(delta, clip_step(4, desired)[:2], atol=1.e-12, rtol=0)
    assert not events_of(arm, "place_verified")
    assert not events_of(arm, "place_descent")


@pytest.mark.parametrize("bad,valid,reason", [
    (.2, False, "原选孔"), (1.001, True, "> 1 mm"), (float("nan"), True, "禁止下降")
])
def test_invalid_recheck_is_not_retriable(arm, order, bad, valid, reason):
    with pytest.raises(ValueError, match=reason):
        exercise(arm, order, [view(arm, bad, valid=valid)])
    assert names(arm) == ["place_center"] and arm.extra_views_left == 2
    assert not events_of(arm, "place_verified")


def test_k0_and_low_k2_never_enter_recenter(arm, order):
    arm.place_row = view(arm, 1.15)
    with pytest.raises(ValueError, match="禁止下降"):
        arm.correct(1, 0, np.zeros(3))
    arm.current.pose[2] = arm.plan.planes.flange_m[1, 2]
    arm.correct(1, 2, np.zeros(3))
    assert names(arm) == ["correct_1_2"]
    arm.io.photo.assert_not_called()


def test_below_crossing_blocks_horizontal_action(arm, order):
    arm.current.pose[2] = arm.crossing_m
    with pytest.raises(ValueError, match="净空"):
        arm.correct(1, 1, np.array(order.initial["bounded_mm"]))
    arm.move.assert_not_called()
    arm.io.photo.assert_not_called()


def test_bad_height_after_move_or_inference_is_terminal(arm, order):
    def drop_after_photo(sample):
        if arm.io.photo.called:
            sample.pose[2] = arm.crossing_m
        return sample

    arm.io.stationary.side_effect = drop_after_photo
    with pytest.raises(ValueError, match="未在管口上方"):
        exercise(arm, order, [view(arm, .4)])
    assert names(arm) == ["place_center"]
    assert not events_of(arm, "place_verified")


def test_latest_stopped_pose_drives_gate_and_requested_xy(arm, order):
    def settle(sample):
        if arm.io.photo.call_count == 1 and arm.io.stationary.call_count == 2:
            sample.pose[0] -= .000045
        return sample

    initial = tool_xyz(arm.current.pose)[:2]
    arm.io.stationary.side_effect = settle
    exercise(arm, order, [view(arm, .315), view(arm, .2)])
    assert names(arm) == ["place_center", "place_recenter", "correct_1_1"]
    np.testing.assert_allclose(arm.move.call_args_list[1].args[1], initial + [.000315, 0.])
    assert events_of(arm, "place_axis")[0]["stopped_error_mm"] == pytest.approx(.36)


def test_operator_stop_during_recenter_propagates(arm, order):
    arm.move.side_effect = [None, InterruptedError("operator_stop")]
    with pytest.raises(InterruptedError, match="operator_stop"):
        exercise(arm, order, [view(arm, -.42)])
    assert arm.io.photo.call_count == 1 and not arm.high_centering
    assert not events_of(arm, "place_verified")


@pytest.mark.parametrize("bad,reason", [
    ("wrist", "Repeated or regressing wrist exposure"),
    ("early", "Missing post-settle camera exposure"),
    ("side", "Missing post-settle camera exposure"),
])
def test_original_camera_owner_blocks_bad_exposure(arm, order, bad, reason):
    from ppo.hardware import Live
    from v5_dual.station import Station

    marker = arm.current.stamp * 1000
    wrist = SimpleNamespace(source_frame_number=42 if bad == "wrist" else 43,
                            source_timestamp_ms=marker-1 if bad == "early" else marker+2.)
    side = SimpleNamespace(source_timestamp_ms=marker-1 if bad == "side" else marker+3.)
    rig = Mock()
    rig.next_pair.return_value = wrist, side
    owner = SimpleNamespace(check=Mock(), last_wrist=(42, marker-3), rig=rig)
    owner.pair = lambda *a, **kw: Live.pair(owner, *a, **kw)
    arm.io.photo.side_effect = lambda label, sample: Station.photo(owner, label, sample)
    with patch("ppo.hardware.time.monotonic", side_effect=[10., 10.3]):
        with pytest.raises(ValueError, match=reason):
            arm.correct(1, 1, np.array(order.initial["bounded_mm"]))
    assert names(arm) == ["place_center"]
    assert not events_of(arm, "place_axis") and not events_of(arm, "place_verified")


@pytest.mark.parametrize("measured", [True, False])
def test_actual_and_planned_crossing_clearance(arm, order, measured):
    # Re-use the real pose and let only the crossing plane coincide with it.
    arm.reg.observe_slot(1, arm.tcp()[:2])
    arm.crossing_m = arm.current.pose[2]
    arm.high_centering = True
    with pytest.raises(ValueError, match="高位纠偏没有跨管净空"):
        arm.check(arm.current.pose, arm.current.q, measured)


def test_destination_axis_interlock_precedes_high_correction(arm):
    arm.high_centering = True
    arm.reg.axis[1] = arm.tcp()[:2] + np.array([.0016, 0])
    assert motion.XY_TOL == .0015
    with pytest.raises(ValueError, match="Outside destination axis"):
        arm.check(arm.current.pose, arm.current.q, True)


def test_rejected_new_xy_cannot_retry(arm, order):
    original = arm.reg.observe_slot
    def update(i, xy):
        if arm.io.photo.called:
            raise ValueError("Unconfirmed BG4 identity")
        return original(i, xy)
    with patch.object(arm.reg, "observe_slot", side_effect=update):
        with pytest.raises(ValueError, match="Unconfirmed BG4"):
            exercise(arm, order, [view(arm, .41)])
    assert names(arm) == ["place_center"]
    assert not events_of(arm, "place_verified")


def test_wrong_turn_cannot_rotate_fresh_base_error_twice(arm, order):
    from v5_dual.route import turn
    arm.rotations[1] = turn("BD4")
    row = view(arm, -.225, .32)
    exercise(arm, order, [row, view(arm, .23)])
    np.testing.assert_allclose(arm.move.call_args_list[1].args[1], row["xy_m"], rtol=0, atol=1.e-12)
    assert names(arm) == ["place_center", "place_recenter", "correct_1_1"]


@pytest.mark.parametrize("exposure,stopped,moves", [
    (.325, .356, ["place_center", "correct_1_1"]),
    (.356, .325, ["correct_1_1"]),
])
def test_initial_and_final_check_use_the_same_stopped_pose(arm, order, exposure, stopped, moves):
    # Contract vectors for the second stationary poll surrounding inference.
    arm.place_row = view(arm, exposure)
    target = arm.place_row["xy_m"].copy()
    arm.current.pose[0] += (exposure - stopped) * .001
    arm.io.photo.return_value = (object(), object())
    raw = arm.rotations[1].T @ np.array([exposure, 0., 0.])
    with patch.object(arm.plan.place, "measure", return_value=view(arm, .220)):
        arm.correct(1, 1, raw)
    assert names(arm) == moves
    if moves[0] == "place_center":
        np.testing.assert_allclose(arm.move.call_args_list[0].args[1], target, rtol=0., atol=1.e-12)
    assert arm.io.photo.call_count == len(moves)-1
