"""SDK and SocketCAN binding checks using only in-memory doubles."""
from contextlib import contextmanager
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tube_box_transfer.hardware import piper_can


@pytest.fixture
def sdk(monkeypatch):
    events = []

    @contextmanager
    def lease():
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    def address():
        events.append("socket")
        return ("can2",)

    socket = SimpleNamespace(getsockname=Mock(side_effect=address))
    comm = SimpleNamespace(send_bus=SimpleNamespace(socket=socket))
    robot = Mock()
    robot.get_context.return_value.get_comm.return_value = comm
    robot.connect.side_effect = lambda: events.append("connect")
    robot.init_effector.side_effect = lambda _: events.append("gripper")
    robot.disconnect.side_effect = lambda: events.append("disconnect")
    module = Mock()
    module.create_agx_arm_config.return_value = {"joint_limits": {}}
    module.AgxArmFactory.create_arm.return_value = robot
    monkeypatch.setitem(sys.modules, "pyAgxArm", module)
    monkeypatch.setattr(piper_can, "driver_lease", lease)
    monkeypatch.setattr(piper_can.PiperCanArm, "wait_for_feedback", lambda *_: events.append("feedback"))
    return SimpleNamespace(robot=robot, socket=socket, events=events, verify=lambda: events.append("verify"))


def test_recheck_around_connect_within_lease_before_gripper_or_feedback(sdk):
    with piper_can.piper_session("can2", verify_binding=sdk.verify) as arm:
        assert arm.robot is sdk.robot
        sdk.events.append("ready")
    assert sdk.events == ["lock", "verify", "connect", "verify", "socket", "gripper",
                          "feedback", "ready", "disconnect", "unlock"]


def test_monitor_verifies_socket_without_waiting_for_feedback(sdk):
    with piper_can.connected_piper("can2", wait_for_feedback=False, verify_binding=sdk.verify):
        pass
    assert sdk.events == ["verify", "connect", "verify", "socket", "gripper", "disconnect"]


def test_legacy_session_does_not_require_socket_access(sdk):
    with piper_can.piper_session("can2"):
        pass
    assert sdk.events == ["lock", "connect", "gripper", "feedback", "disconnect", "unlock"]
    sdk.robot.get_context.assert_not_called()


@pytest.mark.parametrize("before", [True, False])
def test_binding_failure_disconnects_before_releasing_lease(sdk, before):
    error = RuntimeError("adapter changed")
    verify = Mock(side_effect=[error] if before else [None, error])
    with pytest.raises(RuntimeError, match="adapter changed"):
        with piper_can.piper_session("can2", verify_binding=verify):
            pytest.fail("Mismatched adapter yielded a control session")
    assert sdk.events == ["lock", *([] if before else ["connect"]), "disconnect", "unlock"]
    sdk.robot.get_context.assert_not_called()
    sdk.robot.init_effector.assert_not_called()


@pytest.mark.parametrize("address", [("can0",), (), ("",), (None,), (b"can2",), "can2", None,
                                      OSError("socket closed"), AttributeError("no socket")])
def test_inaccessible_or_mismatched_send_socket_never_exposes_control(sdk, address):
    sdk.socket.getsockname.side_effect = [address]
    with pytest.raises(RuntimeError, match="SocketCAN"):
        with piper_can.piper_session("can2", verify_binding=sdk.verify):
            pytest.fail("Wrong or unknown socket yielded a control session")
    assert sdk.events == ["lock", "verify", "connect", "verify", "disconnect", "unlock"]
    sdk.robot.init_effector.assert_not_called()
    sdk.robot.enable.assert_not_called()
    sdk.robot.move_j.assert_not_called()


@pytest.mark.parametrize("channel", ["", " ", None])
def test_bound_session_refuses_wildcard_channel_before_connect(sdk, channel):
    with pytest.raises(ValueError, match="SocketCAN"):
        with piper_can.piper_session(channel, verify_binding=sdk.verify):
            pytest.fail("Wildcard channel yielded a control session")
    assert sdk.events == ["lock", "disconnect", "unlock"]


def test_failed_connect_disconnects_without_postcheck_or_control(sdk):
    sdk.robot.connect.side_effect = OSError("connect failed")
    with pytest.raises(OSError, match="connect failed"):
        with piper_can.piper_session("can2", verify_binding=sdk.verify):
            pytest.fail("Failed connect yielded a control session")
    assert sdk.events == ["lock", "verify", "disconnect", "unlock"]
    sdk.robot.disconnect.assert_called_once_with()
    sdk.robot.init_effector.assert_not_called()
