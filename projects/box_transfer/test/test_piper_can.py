import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from tube_box_transfer.hardware import piper_can
from tube_box_transfer.hardware.piper_can import PiperCanArm
from tube_box_transfer.motion.teaching import Point


@pytest.mark.parametrize("mode", ["joint", "linear", "lift", "handover"])
def test_direct_motion_uses_sdk_and_stage_speed(mode, monkeypatch):
    robot = Mock()
    robot.get_joints_enable_status_list.return_value = [True] * 6
    arm = PiperCanArm(robot, Mock())
    stamp = time.time()
    arm.status = SimpleNamespace(
        timestamp=stamp,
        msg=SimpleNamespace(
            ctrl_mode=1, teach_status=0, arm_status=0, err_code=0, motion_status=0
        ),
    )
    arm.pose = arm.joints = SimpleNamespace(timestamp=stamp, msg=[0.0] * 6)
    name = {"lift": "P4", "handover": "P5"}.get(mode, "P2")
    point = Point(name, (0.4, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0))

    if mode == "joint":
        arm.command_joints(point, (0.1,) * 6)
        assert robot.method_calls[-2:] == [
            call.set_speed_percent(10),
            call.move_j([0.1] * 6),
        ]
    else:
        arm.poll = Mock()
        robot.get_auto_set_motion_mode_enabled.return_value = True
        monkeypatch.setattr(piper_can, "fixture_ik", Mock())
        monkeypatch.setattr(piper_can, "fixture_line", Mock())
        def stream(plan, *, send_joints, maximum_lead_m, **_):
            assert maximum_lead_m == (0.003 if mode in ("lift", "handover") else 0.001)
            send_joints(np.full(6, 0.2))

        monkeypatch.setattr(piper_can, "follow_line", stream)
        arm.follow_linear(point, Mock())
        assert robot.method_calls[-6:] == [
            call.set_speed_percent(30),
            call.get_auto_set_motion_mode_enabled(),
            call.set_motion_mode("j"),
            call.set_auto_set_motion_mode_enabled(False),
            call.move_j([0.2] * 6),
            call.set_auto_set_motion_mode_enabled(True),
        ]
        robot.move_l.assert_not_called()
    assert arm.target == point


@pytest.mark.parametrize("mode, teach, hold_count", [(0, 0, 1), (2, 2, 1), (1, 0, 0), (2, 1, 0)])
def test_direct_pickup_can_takeover(mode, teach, hold_count):
    robot = Mock()
    robot.get_joints_enable_status_list.return_value = [True] * 6
    arm = PiperCanArm(robot, Mock())
    arm.status = SimpleNamespace(
        timestamp=time.time(),
        msg=SimpleNamespace(ctrl_mode=mode, teach_status=teach, arm_status=0, err_code=0),
    )
    arm.joints = SimpleNamespace(msg=[0.1] * 6)
    arm.joints_still = Mock(return_value=True)

    def confirm():
        arm.arm_status.ctrl_mode = 1
        arm.arm_status.teach_status = 0

    arm.poll = Mock(side_effect=confirm)
    if teach == 1:
        with pytest.raises(ValueError, match="CAN 控制未就绪"):
            arm.ensure_can_control()
    else:
        arm.ensure_can_control()
    assert robot.move_j.call_count == hold_count
    if hold_count:
        robot.move_j.assert_called_once_with([0.1] * 6)


@pytest.mark.parametrize("lead, deadband, stalled", [
    (0.001, 0, False), (0.001, 0.0015, True), (0.003, 0.0015, False), (0.003, 1, True),
])
def test_linear_stream_limits_lead_and_stops_on_stall(monkeypatch, lead, deadband, stalled):
    from common.trajectory import linear_movej

    distances = np.linspace(0.0, 0.01, 21)
    times = np.linspace(0.0, 2.0, 21)
    plan = linear_movej.LinearMoveJ(
        np.zeros(6), np.array([0.01, 0, 0, 0, 0, 0]), np.array([1, 0, 0]),
        distances, times, tuple(distances),
    )
    elapsed = 0.0
    sent = []

    def advance(seconds):
        nonlocal elapsed
        elapsed += max(seconds, 0.001)

    monkeypatch.setattr(
        linear_movej, "time",
        SimpleNamespace(monotonic=lambda: elapsed, sleep=advance),
    )
    measured = 0.0

    def read_progress():
        nonlocal measured
        if sent and sent[-1] - measured >= deadband:
            measured = sent[-1]
        return measured

    def send(target):
        assert target <= read_progress() + lead + 1e-12
        sent.append(target)

    def run():
        linear_movej.follow_line(
            plan, read_progress=read_progress, send_joints=send,
            maximum_lead_m=lead, stall_timeout_s=1.0,
        )

    if stalled:
        with pytest.raises(TimeoutError, match="无进展"):
            run()
        assert 0 < max(sent) <= lead
    else:
        run()
        assert sent[-1] == distances[-1]



@pytest.mark.parametrize("refine,blocked,finishes", [
    (False, False, False), (True, False, True), (True, True, False),
])
def test_p1_progress_at_recorded_stall(monkeypatch, refine, blocked, finishes):
    from dataclasses import replace
    from pathlib import Path

    from common.trajectory import linear_movej
    from tube_box_transfer.skills.fixture_pick import check_fixture_lines, plan_pick

    project = Path(__file__).resolve().parents[1]
    record = project / "data/teaching/piper_x/20261210_130657_b5dc735cba754e41bf2fb1e3bfd27fdc.json"
    plan = check_fixture_lines(plan_pick(record))[0]
    stride = plan.waypoint_subdivisions
    assert np.max(np.diff(plan.distances_m)) <= .000075
    if not refine:
        plan = replace(plan, distances_m=plan.distances_m[::stride],
                       times_s=plan.times_s[::stride], waypoint_subdivisions=1)
    # Use distance as a proxy for the joint target so the stub can return
    # synthetic progress on the actual 50 mm P1 trajectory.
    plan = replace(plan, joints_rad=plan.distances_m)
    elapsed = 0.0
    measured = 0.0
    sent = []

    def advance(seconds):
        nonlocal elapsed
        elapsed += max(seconds, 0.001)

    def send(target):
        nonlocal measured
        assert target <= measured + 0.001 + 1e-12
        sent.append(target)
        if target < 0.00528:
            measured = target
        elif blocked:
            measured = 0.0045
        else:
            measured = target - 0.00079

    monkeypatch.setattr(linear_movej, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance))

    def run():
        linear_movej.follow_line(
            plan, read_progress=lambda: measured, send_joints=send,
            maximum_lead_m=0.001, stall_timeout_s=30.0,
        )

    if finishes:
        run()
        assert sent[-1] == pytest.approx(0.05)
    else:
        with pytest.raises(TimeoutError, match="直线运动无进展"):
            run()
        assert sent[-1] >= .00528
        if blocked:
            assert measured == .0045
        # The next checked waypoint would exceed the feedback lead. Its
        # absolute coordinate varies with the planned cruise speed.
        next_index = np.searchsorted(plan.distances_m, sent[-1], side="right")
        assert plan.distances_m[next_index] > measured + .001
    assert np.all(np.diff(sent) > 0)
