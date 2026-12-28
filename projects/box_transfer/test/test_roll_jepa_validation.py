"""Exercise validation routing and history with recorded-style feedback and no hardware."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import validate_pick as pick
import validate_placement as place
from tube_box_transfer.policy import live, roll_jepa
from tube_box_transfer.policy.pick import PickGuard

BOX = (120, 170, 216, 262)


def test_history_resets_after_lock_preview_and_refuses_gaps_or_reselection():
    history = roll_jepa.FeedbackHistory()
    history.append(0, np.full(7, 99.), (1, 2, 3, 4))
    state = np.zeros(7)
    for tick in range(25):
        state.fill(tick)
        samples = history.append(tick, state, BOX)
        np.testing.assert_array_equal(samples[:, 0], np.arange(max(0, tick - 16), tick + 1))
    with pytest.raises(TimeoutError):
        history.append(26, state, BOX)
    with pytest.raises(ValueError):
        history.append(25, state, (1, 2, 3, 4))


def test_reject_unapproved_weights_and_wrong_horizon(tmp_path):
    path = tmp_path / "policy.pt"
    path.write_bytes(b"other checkpoint")
    for task in ("place", "pick"):
        with pytest.raises(ValueError):
            roll_jepa.verify_checkpoint(path, task)
    link = SimpleNamespace(roll_history=roll_jepa.FeedbackHistory(), requires_goal_uv=True)
    with pytest.raises(ValueError, match="16"):
        live.rollout(None, None, BOX, link, "roll-jepa", 50, 90, 1, None, Mock())
    with pytest.raises(ValueError, match="取盒"):
        link.pick_inputs = True
        live.rollout(None, None, BOX, link, "roll-jepa", 16, 90, 1, None, Mock())


@pytest.mark.parametrize("pick_task", [False, True])
def test_live_relative_rollout_queries_every_tick_with_recent_feedback(monkeypatch, pick_task):
    records = []
    clock = SimpleNamespace(time=lambda: 0., monotonic=lambda: (len(records)+.01)/30 if records else 0.)
    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(live.FixturePickup, "check_gripper", lambda self: None)
    arm = Mock(joint_limits=pick.offline_joint_limits())
    arm.joints.msg = np.zeros(6)
    arm.joints.timestamp = arm.grip.timestamp = 0.
    arm.grip.msg.force = 0.
    arm.gripper_width_mm.side_effect = lambda: 40 + len(records)/10
    arm.motion_block.return_value = ""
    solver = Mock(solve=Mock(return_value=arm.joints.msg))
    monkeypatch.setattr(live, "fixture_ik", lambda _: solver)
    guard = PickGuard(None, arm.joint_limits) if pick_task else None
    finish = None if pick_task else place.RollJepaFinish()
    link = Mock(pick_inputs=pick_task, pick_ensemble_steps=16 if pick_task else None,
                pick_phase_filter=False, requires_goal_uv=True, roll_history=roll_jepa.FeedbackHistory())
    chunk = np.zeros((16, 7), np.float32)
    chunk[:, 6] = .04 + .0001*np.arange(16)
    link.recv.side_effect = lambda: (len(records), chunk)
    pair = tuple(np.zeros(live.FRAME_SHAPE, np.uint8) for _ in range(2))
    capture = Mock(return_value=([0.], [pair], [(0., 0.)]))
    trace = Mock(timings=[], horizon=16, submit=records.append)
    live.rollout(arm, capture, BOX, link, "roll-jepa", 16, 90, 24/30, Mock(), trace,
                 pick_guard=guard, finish=finish)
    assert len(records) == solver.solve.call_count == arm.send_joints.call_count == 24
    for t, call in enumerate(link.send.call_args_list):
        tick, images, history, box = call.args[0]
        assert tick == t and box == BOX and images.shape == (1, 2, 120, 160, 3)
        np.testing.assert_allclose(history[:, 6], (40 + np.arange(max(0,t-16),t+1)/10)/1000)
        n = min(t+1, 16)
        assert records[t].chunk.shape == (16, 7)
        assert records[t].ensemble_tcp[7] == pytest.approx(
            np.average(chunk[:n, 6][::-1], weights=np.exp(-.01*np.arange(n))))


def test_roll_jepa_placement_finish_and_incompatible_flags():
    args = SimpleNamespace(policy="roll-jepa", no_auto_finish=False)
    assert place.auto_finish_enabled(args, None, 16)
    assert not place.auto_finish_enabled(args, None, 50)
    args.no_auto_finish = True
    assert not place.auto_finish_enabled(args, None, 16)
    for option in (["--run", "other"], ["--checkpoint", "other"], ["--hybrid-act"], ["--incremental-y"]):
        with pytest.raises(SystemExit):
            place.main(["--policy", "roll-jepa", *option])


def test_pick_offline_route(monkeypatch):
    link = SimpleNamespace(requires_goal_uv=True, goal_site=None, pick_phase_filter=False,
                           pick_ensemble_steps=16)
    process = Mock(return_value=nullcontext((link, 16)))
    check = Mock()
    for name in ("camera_session", "execute", "piper_session", "check_start_feedback"):
        monkeypatch.setattr(pick, name, Mock(side_effect=AssertionError(name)))
    monkeypatch.setattr(pick, "verify_files", lambda _: [])
    monkeypatch.setattr(pick, "Setup", lambda _: None)
    monkeypatch.setattr(pick, "preflight", check)
    monkeypatch.setattr(pick, "policy_process", process)
    pick.main(["--policy", "roll-jepa"])
    process.assert_called_once_with(pick.PROJECT, "pick-roll-jepa", roll_jepa.checkpoint(pick.PROJECT, "pick"))
    check.assert_called_once_with(None, link)
    assert link.action_horizon == 16
