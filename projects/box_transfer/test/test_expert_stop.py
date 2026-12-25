from threading import Event, Thread
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tube_box_transfer.hardware.expert_stop import ExpertStop, ExpertStopped, hold_enabled_joints
from tube_box_transfer.hardware.piper_can import PiperCanArm


def feedback(msg):
    return SimpleNamespace(timestamp=time.time(), msg=msg)


def powered_arm():
    robot = Mock()
    robot.get_joint_angles.side_effect = lambda: feedback([.13] * 6)
    robot.get_arm_status.side_effect = lambda: feedback(
        SimpleNamespace(arm_status=0, err_code=0, ctrl_mode=1, teach_status=0))
    robot.get_joints_enable_status_list.return_value = [True] * 6
    robot.get_driver_states.side_effect = lambda i: feedback(
        SimpleNamespace(foc_status=SimpleNamespace(driver_enable_status=True)))
    return PiperCanArm(robot, Mock())


def test_stop_overrides_inflight_command_and_latches_through_disconnect():
    arm = powered_arm()
    ctl = ExpertStop()
    sending, release = Event(), Event()
    def send(q):
        if q[0] == .8:
            sending.set()
            assert release.wait(2)
    arm.robot.move_j.side_effect = send
    with pytest.raises(ExpertStopped):
        with ctl.attached(arm):
            move = Thread(target=arm.send_joints, args=([.8]*6,))
            move.start()
            assert sending.wait(2)
            stop = Thread(target=ctl.request)
            stop.start()
            assert ctl.requested.wait(2)
            release.set()
            move.join(2)
            stop.join(3)
            assert not move.is_alive() and not stop.is_alive()
            assert ctl.report["confirmed"]
            ctl.request()
            with pytest.raises(ExpertStopped):
                arm.send_joints([.9]*6)
            with pytest.raises(ExpertStopped):
                arm.write_command(arm.gripper.move_gripper_m, value=.09)
    assert [c.args[0] for c in arm.robot.move_j.call_args_list] == [[.8]*6, [.13]*6]
    for method in ("disable", "enable", "electronic_emergency_stop", "reset"):
        getattr(arm.robot, method).assert_not_called()
    arm.gripper.move_gripper_m.assert_not_called()


def test_stop_during_independent_work_and_cleanup_order():
    arm = powered_arm()
    ctl = ExpertStop()
    checks = []
    with pytest.raises(ExpertStopped):
        with ctl.attached(arm):
            arm.send_joints([.5]*6)
            ctl.request()  # No call to arm.poll or recorder callback to service it.
            checks.append((arm.stop_control is ctl, ctl.report["confirmed"]))
    assert checks == [(True, True)] and arm.stop_control is None


def test_stop_before_motion_leaves_hardware_untouched():
    arm = powered_arm()
    ctl = ExpertStop()
    ctl.request()
    with pytest.raises(ExpertStopped):
        with ctl.attached(arm):
            arm.send_joints([.5]*6)
    assert arm.robot.method_calls == []


@pytest.mark.parametrize("failure", ["stale", "disabled", "drifting"])
def test_missing_feedback_or_hold_confirmation_is_reported(failure, monkeypatch):
    import tube_box_transfer.hardware.expert_stop as mod
    arm = powered_arm()
    robot = arm.robot
    if failure == "stale":
        robot.get_joint_angles.side_effect = lambda: SimpleNamespace(timestamp=1, msg=[0.]*6)
    elif failure == "disabled":
        robot.get_joints_enable_status_list.return_value = [False]+[True]*5
    else:
        robot.get_joint_angles.side_effect = lambda: feedback([.5 if robot.move_j.called else .13]*6)
    # Advance the deadline without sleeping two seconds on the negative path.
    ticks = iter(x*.01 for x in range(2500))
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: next(ticks), time=time.time,
                                                     sleep=lambda delay: None))
    r = hold_enabled_joints(robot)
    assert r["sent"] == (failure == "drifting")
    assert not r["confirmed"] and r["error"]
    robot.disable.assert_not_called()
    robot.enable.assert_not_called()
