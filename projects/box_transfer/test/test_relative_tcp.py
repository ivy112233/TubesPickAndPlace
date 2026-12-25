from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from relative_tcp import add_relative_chunks, tcp_poses, valid_labels


def test_relative_chunks_decode_to_commanded_tcp_at_every_origin():
    measured = np.array([[.1, .7, -.2, .5, .6, -.9, .05],
                         [.2, .8, -.3, .6, .5, -.7, .04],
                         [.4, .6, -.1, .2, .4, -.5, .03]])
    goals = measured + [.003, -.005, .001, .002, .004, -.001, .001]
    episode = {"qpos": measured, "action": goals}
    add_relative_chunks(episode, 4)
    anchor_xyz, anchor_quat = tcp_poses(measured[:, :6])
    goal_xyz, goal_quat = tcp_poses(goals[:, :6])
    for t, chunk in enumerate(episode["relative_chunks"]):
        ids = np.minimum(np.arange(4) + t, len(goals) - 1)
        np.testing.assert_allclose(anchor_xyz[t] + chunk[:, :3], goal_xyz[ids], atol=1e-7)
        predicted = Rotation.from_quat(anchor_quat[t]) * Rotation.from_rotvec(chunk[:, 3:6])
        np.testing.assert_allclose((predicted.inv() * Rotation.from_quat(goal_quat[ids])).magnitude(), 0, atol=1e-7)
        np.testing.assert_allclose(chunk[:, 6], goals[ids, 6])
    assert valid_labels(episode).shape == (6, 7)


def test_incremental_y_uses_age_and_preserves_negative_commands():
    from tube_box_transfer.motion.relative_tcp import incremental_y_target
    # Index by elapsed tick, even when a query was skipped. Ignore age 8 and older.
    plans = []
    for origin in (1, 2, 5, 9):
        plan = np.zeros((10, 3))
        plan[:, 1] = 0.3 + origin*.01 - .001*np.arange(1, 11)**2
        plans.append((origin, plan))
    # Ages 7 and 4 contribute -15 and -9 mm. Current plan starts 1 mm behind feedback.
    assert np.isclose(incremental_y_target(plans, 9, .39), .39 - .025/3)
    assert np.isclose(incremental_y_target(plans[-1:], 9, .39), .389)


def test_push_y_requires_ordered_feedback_blends_and_allows_withdrawal():
    from tube_box_transfer.motion.relative_tcp import PushYAggregation

    gate = PushYAggregation()
    for tick in range(20):
        # Wrong order, large height, dropped tick and pre-contact stall.
        y, z, width = (.30, .12, .04)
        if 3 <= tick <= 5:
            z, width = .21, .09
        if 6 <= tick <= 11:
            width = .09
        if tick == 8:
            continue
        if 12 <= tick <= 14:
            y, width = .21, .001
        if tick >= 15:
            y = .228
        assert gate.update(tick, y, z, width) == 0.
    assert gate.events == {"release": 11, "close": 14}
    for tick in range(20, 32):
        target = np.array([.25, .32, .12, 0., 0., 0., 1., .04])
        plan = np.array([[.25, .299, .12]])
        gate.apply(target, [(tick, plan)], tick, [.25, .30, .12], .04)
        w = np.clip((tick - 21)/8, 0, 1)
        np.testing.assert_allclose(target, [.25, .32*(1-w) + .299*w, .12, 0, 0, 0, 1, .04])
    assert gate.events["push"] == 22
    assert gate.update(32, .22, .12, .04) == 1.
    assert PushYAggregation().update(0, .31, .12, .04) == 0.


def test_withdrawal_waits_for_consensus_and_resets_only_y_history():
    from collections import deque
    from tube_box_transfer.motion.relative_tcp import PushYAggregation

    gate = PushYAggregation(restore_position=True)
    history = deque(maxlen=50)
    gate.events["push"] = 0
    measured = [.26, .35, .12]
    for tick in range(80):
        if tick == 18:
            continue
        plan = np.zeros((50, 3))
        plan[:, 1] = .35 - .001*np.arange(1, 51)
        if tick == 10:
            plan[7, 1] = .351   # A brief disagreement breaks the streak.
        if tick < 10:
            plan[:, 1] = .37
        history.append((tick, plan))
        while tick - history[0][0] >= len(plan):
            history.popleft()
        y = np.average([p[tick-j,1] for j,p in history], weights=np.exp(-.01*np.arange(len(history))))
        target = np.array([.258, y, .121, 0., 0., 0., 1., .04])
        gate.apply(target, history, tick, measured, .04)
        np.testing.assert_array_equal(target[[0,2,3,4,5,6,7]], [.258,.121,0,0,0,1,.04])
        if tick < 26:
            assert "withdraw" not in gate.events
            continue
        assert gate.events["withdraw"] == 26
        count = min(tick - 26 + 1, 50)
        expected = np.average(.35-.001*np.arange(count,0,-1), weights=np.exp(-.01*np.arange(count)))
        w = min(count/8, 1)
        assert np.isclose(target[1], (1-w)*.349+w*expected)
        if tick == 26:
            assert y > .35 and target[1] < .35


def test_near_term_negative_alone_does_not_trigger_withdrawal():
    from tube_box_transfer.motion.relative_tcp import PushYAggregation

    gate = PushYAggregation(restore_position=True)
    gate.events["push"] = 0
    for t in range(60):
        plan = np.zeros((50, 3))
        plan[:, 1] = .349
        plan[49, 1] = .36
        gate.apply(np.array([.26,.35,.12]), [(t, plan)], t, [.26,.35,.12], .04)
    assert "withdraw" not in gate.events
