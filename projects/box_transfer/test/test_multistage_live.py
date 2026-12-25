from collections import deque

import numpy as np
import pytest

from tube_box_transfer.policy.multistage import EventFSM, StationTrial, StationTrialV2, push_progress


def trial(cls=StationTrial):
    release = dict(yz_mm=[290, 113], quat=[0, 0, 0, 1])
    ref = dict(coef_mm=[[300, 400], [0, 0], [0, 0]], release=release, exit_y_mm=206,
               contact=dict(release, yz_mm=[233, 124]))
    rows = [[k, 0, .30, y, z, 0, 0, 0, 1] for k, y, z in
            (("carry", .29, .113), ("retreat_open", .29, .113), ("retreat_open", .206, .117),
             ("retreat_open", .24, .117), ("approach_face", .233, .124), ("push", .23, .124),
             ("push", .4, .124), ("clear", .355, .124))]
    return cls(ref, [100, 100, 200, 200], [0, 0, 1, 1], rows)


def test_only_open_at_confirmed_pose_and_reset_prior_blocks():
    s = trial()
    pose = np.array([.3, .29, .113, 0, 0, 0, 1, .052])
    plans = deque([1])
    for tick in range(15):
        stage = s.update(tick, pose, None, tick, plans)
        if stage == "open":
            break
        assert s.policy_target(tick, pose, pose)[7] == .05
    assert not plans and stage == "open"
    np.testing.assert_allclose(s.scripted(tick)[:7], pose[:7])
    assert s.scripted(tick)[7] == .09
    s.fsm.stage = "reposition"
    with pytest.raises(ValueError, match="收爪"):
        s.policy_target(20, pose, pose)


def test_missing_measurement_and_lost_box_are_rejected():
    s = trial()
    with pytest.raises(ValueError, match="夹持"):
        s.update(0, np.array([.30, .29, .113, 0, 0, 0, 1, .05]), None, 1, deque())
    with pytest.raises(ValueError, match="超出"):
        s.guard(np.array([.30, .29, .09, 0, 0, 0, 1, .05]))


def test_carry_past_295_mm_continues_without_early_release():
    s = trial()
    # The first trial reached Y=295.004 mm while still descending.
    pose = np.array([.296843, .295004, .128885, 0, 0, 0, 1, .0524])
    for tick in range(16):
        assert s.update(tick, pose, None, tick, deque()) == "carry"
        assert s.policy_target(tick, pose, pose)[7] == .050
    beyond_path = pose.copy()
    beyond_path[1] = .340
    with pytest.raises(ValueError, match="示教路径"):
        s.guard(beyond_path)


def test_push_handoff_and_withdrawal_fixed_in_base_coordinates():
    s = trial()
    s.fsm.stage = "push"
    s.fsm.entries["push"] = 50
    s.handoff = np.array([.30, .23, .124])
    pose = np.array([.30, .238, .124, 0, 0, 0, 1, .04])
    assert s.policy_target(50, pose, pose)[1] == pytest.approx(.231)
    assert s.policy_target(57, pose, pose)[1] == pytest.approx(.238)
    pose[1] = .402
    assert s.policy_target(74, pose, pose)[1] == pytest.approx(.4)
    s.fsm.stage = "clear"
    s.fsm.entries["clear"] = 100
    pose[1] = .4
    s.start = pose
    assert s.scripted(100)[1] == pytest.approx(.4)
    assert s.scripted(196)[1] == pytest.approx(.355)


def test_v2_release_needs_act_request_and_support_then_exit_before_switch():
    s = trial(StationTrialV2)
    plans = deque([1])
    pose = np.array([.30, .296, .113, 0, 0, 0, 1, .052])
    cmd = np.zeros((50, 7))
    cmd[:, 6] = .090
    high = pose.copy()
    high[2] = .129
    assert s.update(0, high, None, 0, plans) == "carry"
    assert s.policy_target(0, high, high, cmd)[7] == .05
    assert s.update(1, pose, None, 1, plans) == "carry"
    assert s.policy_target(1, high, pose, cmd)[7] == .05
    cmd[0, 6] = .050
    for t in range(2, 20):
        assert s.update(t, pose, None, t, plans) == "carry"
        assert s.policy_target(t, pose, pose, cmd)[7] == .05
    cmd[0, 6] = .090
    assert s.update(20, pose, None, 20, plans) == "carry"
    assert s.policy_target(20, pose, pose, cmd)[7] == .09
    pose[7] = .089
    cmd[0, 6] = .05
    for t in range(21, 120):
        pose[1] = .29 if t < 25 else .24
        assert s.update(t, pose, None, t, plans) == "carry"
        assert s.policy_target(t, pose, pose, cmd)[7] == .09
        assert plans
    pose[1] = .207
    assert s.update(120, pose, None, 120, plans) == "reposition"
    assert not plans
    np.testing.assert_equal(s.report["open_command"], 20)
    assert s.report["open_feedback"] == 21
    target = pose.copy()
    target[7] = .002
    assert s.policy_target(120, target, pose, cmd)[7] == .002
    pose[7] = .006
    assert s.update(121, pose, None, 121, plans) == "reposition"
    pose[1:3] = .2325, .124
    pose[7] = .04
    plans.append(1)
    assert s.update(122, pose, None, 122, plans) == "push"
    assert not plans
    np.testing.assert_allclose(s.query_tag(122, pose)[2], push_progress(232.5, 232.5, 400))
    pose[1], pose[7] = .402, .041
    np.testing.assert_allclose(s.policy_target(134, pose, pose, cmd), pose)
    pose[1] = .355
    np.testing.assert_allclose(s.policy_target(135, pose, pose, cmd), pose)
    with pytest.raises(ValueError, match="程序"):
        s.scripted(135)


def test_v2_stops_on_uncommanded_open_or_failed_feedback():
    s = trial(StationTrialV2)
    pose = np.array([.3, .29, .113, 0, 0, 0, 1, .09])
    with pytest.raises(ValueError, match="夹持"):
        s.update(0, pose, None, 1, deque())
    pose[7] = .052
    s.release_tick = 0
    with pytest.raises(ValueError, match="松爪反馈超时"):
        s.update(60, pose, None, 1, deque())


def test_v2_carry_deviation_is_logged_without_projection_or_takeover():
    ref = trial().fsm.reference
    # These are the closest reference and predicted TCP of the interrupted query.
    path = [["carry", 0, x, y, z, 0, 0, 0, 1] for x, y, z in
            [(.512, -.019, .217), (.3291008, .233555, .1771542), (.306, .291, .113)]]
    path += [[name, 0, .306, .233, .124, 0, 0, 0, 1] for name in ("close", "push")]
    args = ref, [111, 153, 209, 246], [0, 0, 1, 1], path
    s = StationTrialV2(*args)
    proposal = np.array([.3522488, .2430648, .1755473, 0, 0, 0, 1, .0494])
    held = proposal.copy()
    held[7] = .0524
    assert s.update(0, held, None, 0, deque()) == "carry"
    actual = s.policy_target(0, proposal, held, np.zeros((50, 7)))
    np.testing.assert_equal(actual[:7], proposal[:7])
    assert s.report["max_path_distance_mm"]["carry"] == pytest.approx(25.077, abs=.001)
    with pytest.raises(ValueError, match="示教路径"):
        StationTrial(*args).guard(proposal)
    for index, value, reason in [(0, .6, "工作空间"), (2, .09, "最低高度"), (1, .45, "推送范围"),
                                 (0, np.nan, "无效")]:
        invalid = proposal.copy()
        invalid[index] = value
        with pytest.raises(ValueError, match=reason):
            s.guard(invalid)
    invalid = proposal.copy()
    invalid[3:7] = [1, 0, 0, 0]
    with pytest.raises(ValueError, match="姿态"):
        s.guard(invalid)


def test_v2_no_finish_at_goal_until_observed_retreat_and_rest():
    m = trial(StationTrialV2).fsm
    assert isinstance(m, EventFSM)
    def step(y, width):
        return m.step(m.last_tick+1, [300, y, 124], [0, 0, 0, 1], width, m.goal)
    assert step(206, 52) == "carry"
    assert step(290, 89) == "carry"
    assert step(206, 89) == "reposition"
    assert step(233, 40) == "reposition"
    assert step(206, 3) == "reposition"
    assert step(233, 40) == "push"
    for _ in range(20):
        assert step(400, 40) == "push"
    for _ in range(15):
        assert step(368, 40) == "push"
    assert step(368, 40) == "done"
    assert step(400, 40) == "done"


@pytest.mark.parametrize("delay", [0, 60, 180])
def test_v2_variable_duration_does_not_advance_handoffs(delay):
    m = trial(StationTrialV2).fsm

    def observe(y, width):
        return m.step(m.last_tick+1, [300, y, 124], [0, 0, 0, 1], width)

    assert observe(290, 89) == "carry"
    for _ in range(delay):
        assert observe(240, 89) == "carry"
    assert observe(206, 89) == "reposition"
    assert observe(206, 5) == "reposition"
    for _ in range(delay):
        assert observe(220, 40) == "reposition"
    assert observe(233, 40) == "push"
    for _ in range(delay):
        assert observe(390, 40) == "push"
    assert observe(400, 40) == "push"
    for _ in range(15):
        assert observe(360, 40) == "push"
    assert observe(360, 40) == "done"


@pytest.mark.parametrize("stage", ["reposition", "push"])
def test_v2_first_query_excludes_all_old_plans(monkeypatch, stage):
    from tube_box_transfer.policy import live

    s = trial(StationTrialV2)
    pose = np.array([.30, .207, .117, 0, 0, 0, 1, .089])
    s.release_tick = 0
    s.fsm.opened_tick = 1
    s.fsm.last_tick = 49
    if stage == "push":
        s.fsm.stage = "reposition"
        s.fsm.entries["reposition"] = 10
        s.fsm.closed = True
        pose[1:3] = .233, .124
        pose[7] = .04
        s.previous = pose.copy()
    plans = deque((t, np.full((50, 8), np.nan)) for t in range(1, 50))
    fresh = np.tile(pose, (50, 1))
    fresh[:, 0] += .001
    fresh[:, 7] = .002 if stage == "reposition" else .04

    class Link:
        def send(self, request):
            assert not plans
            self.tag = request[0]
            assert self.tag[:2] == (50, stage)

        def poll(self, remaining):
            return True

        def recv(self):
            return self.tag, np.zeros((50, 7))

    monkeypatch.setattr(live, "tcp_poses", lambda _: (pose[None, :3], pose[None, 3:7]))
    monkeypatch.setattr(live, "decode_chunk", lambda *_: fresh)
    monkeypatch.setattr(live, "tcp_joint_action", lambda target, *_: target)
    frames = (np.zeros(live.FRAME_SHAPE, dtype=np.uint8),)*2
    state = np.r_[np.zeros(6), pose[7]]
    record = live.ActTick(50, 0, (50, 50), 0, 0, frames, state)
    live._act_step(Link(), 50, float("inf"), frames, state, (100, 100, 200, 200),
                   plans, 50, record, solver=object(), multistage=s)
    assert record.policy_stage == stage
    assert [t for t, _ in plans] == [50]
    np.testing.assert_allclose(record.native_tcp, fresh[0])


@pytest.mark.parametrize("speed", [-.0007, 0., .001])
def test_v2_push_direction_comes_from_the_trajectory(speed):
    s = trial(StationTrialV2)
    pose = np.array([.3, .3, .124, 0, 0, 0, 1, .041])
    plans = deque()
    for origin in range(50):
        plan = np.tile(pose, (50, 1))
        # Different absolute anchors must vanish from the velocity estimate.
        plan[:, 1] = .16 + .003*origin + speed*np.arange(50)
        if origin < 42:
            plan[:, 1] *= -1
        plans.append((origin, plan))
    target = s.aggregate_push(49, plans, pose, pose.copy())
    assert target[1] == pytest.approx(pose[1]+2*speed)
    np.testing.assert_equal(target[2:], pose[2:])
