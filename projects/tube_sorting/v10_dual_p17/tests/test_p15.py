"""AG5 → BG5. Original RGB and logged stops, static command generation only."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from ppo import live, motion
from ppo.policy_io import Reading, tool_xyz
from ppo.spline import PERIOD
from v5_dual.preview import PlanOnly
from v5_dual.servo import confirm_insert
from v10_dual_p17 import controller
from v10_dual_p17.archive import events, read_start, read_survey, rgb
from v10_dual_p17.policy import Policy

ORDER = Path("output/ppo/v10_dual_p14/20261228_223207_016673_v10_gui/"
             "20261228_223239_923633_AG5_BG5_pick")


def sample(e):
    return Reading(np.array(e["pose"]), np.array(e["q"]), .0049, e["t"])


@pytest.fixture(scope="module")
def case():
    cfg, _, profile = live.settings()
    policy = Policy()
    start = read_start(ORDER)
    survey = read_survey(ORDER, ("AG5", "BG5"), policy)
    plan = controller.prepare(cfg, survey, start, profile)
    rows = events(ORDER)
    return SimpleNamespace(
        cfg=cfg, policy=policy, start=start, plan=plan, rows=rows,
        views=[r for r in rows if r["kind"] == "place_axis" or r["kind"] == "v10_rgb" and r["part"]],
        centres=[r for r in rows if r["kind"] == "place_center"],
        crossing=next(r["crossing_z_m"] for r in rows if r["kind"] == "place_verified"),
    )


def previous(case, k):
    return next(e for e in reversed(case.rows) if e["kind"] == "command" and e["k"] == k)


def prepare(case, index):
    i, k = [(2, 11), (5, 14)][index]
    initial, stopped, low = case.views[i:i + 3]
    plan = deepcopy(case.plan)
    io = PlanOnly(.0049, plan.profile)
    io.record = Mock()
    io.issue = Mock()
    io.settle = Mock(side_effect=lambda p, q, check: sample(stopped) if arm.barriers == k
                     else Reading(p.copy(), q.copy(), .0049, 0.))
    io.photo = Mock(return_value=[rgb(ORDER / f"{stopped['label']}_{side}.png")
                                  for side in ("wrist", "side")])
    io.place = Mock()
    arm = controller.Cycle(case.cfg, plan, case.start, io, case.policy)
    arm._orient(arm.reg, 1)
    arm.actor.handoff()
    arm.crossing_m = case.crossing
    arm.gate.closed = arm.gate.lifted = arm.gate.transport = arm.gate.arrived = True
    arm.barriers = k
    arm.counts[1] = int(initial["label"].split("_")[1]) + 1
    arm.current = sample(initial)
    arm.command = np.array(previous(case, k-1)["pose"])
    arm.last_q = np.array(previous(case, k-1)["q"])
    arm.place_row = initial["place_rim"]
    return arm, initial, stopped, low, k


def issued(arm, k):
    return [call.args[1:3] for call in arm.io.issue.call_args_list if call.args[0] == k]


def run(case, index):
    arm, src, checked, low, k = prepare(case, index)
    arm.correct(1, 1, np.array(src["bounded_mm"]))
    arm.io.photo.assert_called_once()
    assert arm.io.photo.call_args.args[0] == checked["label"]
    assert not confirm_insert(np.array(low["control_mm"]), low["confirmation_height_mm"])
    aim = np.array(case.centres[index]["target_xy_m"])
    return arm, aim, k, checked


@pytest.mark.parametrize("index", [0, 1])
def test_descend_on_this_pass_high_aim(case, index):
    arm, aim, k, stopped = run(case, index)
    high = issued(arm, k)
    saved = [r["q"] for r in case.rows if r["kind"] == "command" and r["k"] == k]
    np.testing.assert_allclose([q for q, p in high], saved, atol=1.e-12, rtol=0)
    down = issued(arm, k + 1)
    np.testing.assert_allclose(tool_xyz(down[-1][1])[:2], aim, atol=1.e-10, rtol=0)
    assert down[-1][1][2] == pytest.approx(previous(case, k + 1)["pose"][2])
    np.testing.assert_allclose(arm.reg.axis[1], tool_xyz(np.array(stopped["pose"]))[:2])
    arm.io.place.assert_not_called()


@pytest.mark.parametrize("index", [0, 1])
def test_true_command_seam_and_feedback_slew(case, index):
    arm, aim, k, checked = run(case, index)
    down = np.array([q for q, p in issued(arm, k + 1)])
    for origin in [checked["q"], issued(arm, k)[-1][0]]:
        path = np.vstack([origin, down])
        assert abs(np.diff(path, axis=0)).max() / PERIOD <= motion.JOINT_RATE[motion.LOCAL_SPEED] + 1.e-7


@pytest.mark.parametrize("index", [0, 1])
def test_original_retry_goes_up_on_same_reference(case, index):
    arm, aim, k, checked = run(case, index)
    arm.retry(1)
    np.testing.assert_allclose(tool_xyz(arm.command)[:2], aim, rtol=0., atol=1.e-10)
    assert arm.command[2] > arm.crossing_m
    arm.io.place.assert_not_called()


@pytest.mark.parametrize("index", [0, 1])
def test_accepted_k2_preserves_station_lead_and_manual_pause(case, index):
    # A historically admissible BF3 vector is an interface fixture only.
    original = Path("output/ppo/v10_dual_p11/20261228_003759_855595_v10_gui/"
                    "20261228_003830_363350_AG5_BF3_pick")
    row = next(e for e in events(original) if e["kind"] == "v10_rgb" and e["part"] and e["k"] == 2)
    arm, aim, k, checked = run(case, index)
    arm.current = sample(case.views[4 if index == 0 else 7])
    action = np.asarray(row["control_mm"])
    assert confirm_insert(action, arm.height_mm(1, 2))
    arm.correct(1, 2, action)
    rotation = arm.rotations[1]
    projection = aim + (rotation @ action)[:2] * .001
    np.testing.assert_allclose(tool_xyz(arm.command)[:2], projection - .00022 * rotation[:2, 0],
                               atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(arm.insert_xy, projection - .00013 * rotation[:2, 0],
                               atol=1.e-10, rtol=0.)
    arm.io.place.assert_not_called()
    assert not arm.gate.dest_checked


def test_return_to_second_high_trim_preserves_the_endpoint_and_both_rate_bounds(case):
    arm, aim, k, _ = run(case, 0)
    arm.current = sample(case.views[4])
    arm.io.settle.side_effect = lambda p, q, check: sample(case.views[5])
    arm.retry(1)
    high = arm.last_q.copy()
    measured = arm.current.q.copy()
    arm.place_row = case.views[5]["place_rim"]
    arm.counts[1] = 5
    arm.io.photo.return_value = [rgb(ORDER / f"axis_05_K1_{side}.png") for side in ("wrist", "side")]
    arm.io.settle.side_effect = lambda p, q, check: sample(case.views[6]) if arm.barriers == 14 \
        else Reading(p.copy(), q.copy(), .0049, 0.)
    arm.correct(1, 1, np.array(case.views[5]["bounded_mm"]))
    part = issued(arm, 14)
    np.testing.assert_allclose(part[-1][0], previous(case, 14)["q"], atol=1.e-12, rtol=0)
    for begin in [measured, high]:
        path = np.vstack([begin] + [q for q, p in part])
        assert abs(np.diff(path, axis=0)).max() / PERIOD <= motion.JOINT_RATE[motion.LOCAL_SPEED] + 1.e-7
    assert min(p[2] for q, p in part) > arm.crossing_m
    np.testing.assert_allclose(tool_xyz(arm.command)[:2], case.centres[1]["target_xy_m"],
                               atol=1.e-10, rtol=0.)
    assert not np.array_equal(aim, arm.place_aim_m)
    arm.io.place.assert_not_called()


def test_rejected_still_never_sets_a_reference(case):
    arm, src, checked, low, k = prepare(case, 0)
    with patch.object(arm.plan.place, "check_high", side_effect=ValueError("rejected")):
        with pytest.raises(ValueError, match="rejected"):
            arm.correct(1, 1, np.array(src["bounded_mm"]))
    assert arm.place_aim_m is None
    assert not issued(arm, k+1)


def test_unjoinable_command_rejected_before_first_descent_sample(case):
    arm, src, checked, low, k = prepare(case, 0)
    arm.current = sample(checked)
    arm.place_aim_m = np.array(case.centres[0]["target_xy_m"])
    arm.reg.observe_slot(1, tool_xyz(arm.current.pose)[:2])
    arm.last_q = arm.current.q.copy()
    arm.last_q[5] += .003
    arm.command = arm.model.fk(arm.last_q)
    with pytest.raises(ValueError, match="slew limit"):
        arm.move("correct_1_1", arm.place_aim_m, .25674)
    arm.io.issue.assert_not_called()


def test_held_reference_still_inside_original_station_corridor(case):
    arm, first, checked, low, k = prepare(case, 0)
    arm.current = sample(checked)
    arm.last_q = arm.current.q.copy()
    arm.command = arm.model.fk(arm.last_q)
    tip = tool_xyz(arm.current.pose)[:2]
    arm.reg.observe_slot(1, tip)
    arm.place_aim_m = tip + [.0016, 0.]
    assert motion.XY_TOL == .0015
    with pytest.raises(ValueError, match="Outside destination axis"):
        arm.move("correct_1_1", arm.place_aim_m, .25674)
    arm.io.issue.assert_not_called()
