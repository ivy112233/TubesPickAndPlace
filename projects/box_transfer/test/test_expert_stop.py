from concurrent.futures import ThreadPoolExecutor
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


def test_first_transport_failure_blocks_dispatch_and_preserves_cause_through_cleanup():
    arm = powered_arm()
    failure = OSError("USB-CAN 已断开")
    verify = Mock(side_effect=[failure, RuntimeError("unexpected retry")])
    ctl = ExpertStop(check_transport=verify)
    with pytest.raises(OSError) as caught:
        with ctl.attached(arm):
            try:
                arm.write_command(arm.robot.enable)
            finally:
                # The linear motion path restores the mode from a finally block.
                arm.write_command(arm.robot.set_auto_set_motion_mode_enabled, True)
    assert caught.value is failure
    assert ctl.requested.is_set() and not ctl.dispatched
    assert ctl.report == dict(sent=False, confirmed=False, error=str(failure))
    ctl.request()
    verify.assert_called_once_with()
    assert arm.robot.method_calls == [] and arm.stop_control is None


def test_hold_rechecks_identity_after_reading_feedback():
    arm = powered_arm()
    verify = Mock()
    ctl = ExpertStop(check_transport=verify)

    def swapped_during_feedback():
        verify.side_effect = RuntimeError("适配器已更换")
        return [True] * 6

    arm.robot.get_joints_enable_status_list.side_effect = swapped_during_feedback
    with pytest.raises(ExpertStopped):
        with ctl.attached(arm):
            arm.send_joints([.5]*6)
            ctl.request()
            ctl.request()
    assert verify.call_count == 2
    arm.robot.move_j.assert_called_once_with([.5]*6)
    assert ctl.report == dict(sent=False, confirmed=False, error="适配器已更换")


@pytest.mark.parametrize("changed", [False, True])
def test_stop_racing_transport_check_cancels_write_and_holds_only_on_original_link(changed):
    arm = powered_arm()
    checking, release = Event(), Event()
    failure = RuntimeError("CAN ifindex 已变化")

    def verify():
        if arm.robot.enable.called and not checking.is_set():
            checking.set()
            assert release.wait(3)
            if changed:
                raise failure

    ctl = ExpertStop(check_transport=verify)
    expected = RuntimeError if changed else ExpertStopped
    with pytest.raises(expected) as outer:
        with ctl.attached(arm), ThreadPoolExecutor(max_workers=2) as pool:
            arm.write_command(arm.robot.enable)
            write = pool.submit(arm.write_command, arm.gripper.move_gripper_m, value=.09)
            assert checking.wait(2)
            stop = pool.submit(ctl.request)
            assert ctl.requested.wait(2)
            release.set()
            with pytest.raises(expected) as inner:
                write.result(timeout=3)
            stop.result(timeout=3)
            ctl.request()
    arm.gripper.move_gripper_m.assert_not_called()
    assert ctl.dispatched
    if changed:
        assert outer.value is inner.value is failure
        assert ctl.report == dict(sent=False, confirmed=False, error=str(failure))
        arm.robot.move_j.assert_not_called()
    else:
        assert ctl.report["sent"] and ctl.report["confirmed"]
        arm.robot.move_j.assert_called_once_with([.13]*6)


def test_default_stop_retains_single_argument_hold(monkeypatch):
    arm = powered_arm()
    hold = Mock(return_value=dict(sent=True, confirmed=True))
    monkeypatch.setattr("tube_box_transfer.hardware.expert_stop.hold_enabled_joints", hold)
    ctl = ExpertStop()
    with pytest.raises(ExpertStopped):
        with ctl.attached(arm):
            arm.send_joints([.3]*6)
            ctl.request()
    hold.assert_called_once_with(arm.robot)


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
