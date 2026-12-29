"""Exercise real validation entry points with synthetic CAN inventory and no devices."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import validate_pick as pick
import validate_placement as place
import box_cycle
import record_real
import baseline_trials
from tube_box_transfer.hardware.expert_stop import ExpertStop


@pytest.fixture
def station(monkeypatch, tmp_path, box_station):
    # Recreate the failed run: teleop says can0, but can0 belongs to arm A.
    monkeypatch.setattr(place, "save_video", Mock())
    for mod, names in [(place, ("color_stream", "connected_piper", "piper_session", "operate")),
                       (pick, ("camera_session", "piper_session", "_execute", "approach"))]:
        for name in names:
            monkeypatch.setattr(mod, name, Mock(side_effect=AssertionError(name)))
    monkeypatch.setattr(pick, "PROJECT", tmp_path)
    monkeypatch.setattr(pick.shutil, "disk_usage", lambda _: SimpleNamespace(free=10*1024**3))
    monkeypatch.setattr(place, "plan_pick", Mock())
    monkeypatch.setattr(place, "check_fixture_lines", Mock(return_value=[SimpleNamespace(joints_rad=[np.zeros(6)])]))
    monkeypatch.setattr(place, "decode_chunk", Mock(return_value=[np.zeros(6)]))
    monkeypatch.setattr(place, "fixture_ik", Mock())
    monkeypatch.setattr(place, "offline_joint_limits", Mock())
    monkeypatch.setattr(place, "tcp_joint_action", Mock(return_value=np.zeros(7)))
    link = SimpleNamespace(requires_goal_uv=True, goal_site=None, pick_ensemble_steps=16, pick_phase_filter=False)
    for mod in (pick, place):
        monkeypatch.setattr(mod, "policy_process", Mock(return_value=nullcontext((link, 16))))
        monkeypatch.setattr(mod, "load_task", lambda _: dict(
            trajectory="demo", can_port="can0", rgb_profile="640x480x30",
            selected_cameras={name: {"serial": name} for name in place.CAMERAS}))
    monkeypatch.setattr(pick, "Setup", lambda _: SimpleNamespace(
        task=pick.load_task("place_on_table"), verify_camera_ids=Mock()))
    monkeypatch.setattr(pick, "verify_files", Mock())
    monkeypatch.setattr(pick, "preflight", Mock())
    return box_station


@pytest.mark.parametrize("channels", [("can0", "can1"), ("can1", "can0"), ("can0", "can7")])
def test_both_live_routes_resolve_box_adapter_and_pin_snapshot(monkeypatch, station, channels):
    for link, channel in zip(station, channels):
        link["channel"] = channel
    monkeypatch.setattr(place, "operate", Mock())
    monkeypatch.setattr(pick, "_execute", Mock())
    for mod in (place, pick):
        mod.main(["--policy", "roll-jepa-e2", "--execute"])
    task_place = place.operate.call_args.args[1]
    setup, _, _, verify, directory = pick._execute.call_args.args
    for task in (task_place, setup.task):
        assert task["arm"] == "B" and task["can_port"] == channels[1]
        assert task["can_transport"] == station[1]
        assert task["can_transport"] is not station[1]
    assert json.loads((directory / "config_snapshot.json").read_text())["task_config"]["can_transport"] == station[1]
    station[1]["ifindex"] += 1
    with pytest.raises(RuntimeError, match="绑定"):
        verify(setup.task)


@pytest.mark.parametrize("mod", [place, pick])
@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong", "down", "bus-off", "bitrate", "no-index"])
def test_fail_closed_before_opening_sessions(station, mod, fault):
    if fault == "missing":
        station.pop()
    elif fault == "duplicate":
        station.append(dict(station[1], channel="can2", ifindex=42))
    else:
        station[1].update({"wrong": dict(serial="other"), "down": dict(operstate="DOWN"),
                           "bus-off": dict(state="BUS-OFF"), "bitrate": dict(bitrate=500000),
                           "no-index": dict(ifindex=None)}[fault])
    with pytest.raises(RuntimeError):
        mod.main(["--policy", "roll-jepa-e2", "--execute"])
    place.operate.assert_not_called()
    pick._execute.assert_not_called()
    place.piper_session.assert_not_called()
    pick.piper_session.assert_not_called()


def test_offline_entry_points_do_not_read_live_can(station):
    record_real.can_binding.inventory.side_effect = AssertionError("offline CAN access")
    for mod in (place, pick):
        mod.main(["--policy", "roll-jepa-e2"])
    record_real.can_binding.inventory.assert_not_called()


def test_baselines_receive_bound_snapshot_and_station_channel_must_match(monkeypatch, station, tmp_path):
    batch = Mock()
    monkeypatch.setattr(baseline_trials, "run_batch", batch)
    place.main(["--policy", "act-baselines", "--execute"])
    assert batch.call_args.args[1]["can_transport"] == station[1]
    recording = SimpleNamespace(directory=tmp_path, channel="can0", verify_binding=Mock())
    with pytest.raises(RuntimeError, match="绑定|接口"):
        place.main(["--policy", "act-relative", "--continuous-y-v8c", "--execute"], station=recording)
    place.operate.assert_not_called()


@pytest.mark.parametrize("mod", [place, pick])
@pytest.mark.parametrize("changed", ["during_preview", "during_connect", "during_feedback"])
def test_swap_before_control_never_reaches_fixture_or_pick(mod, changed, station, bound_box,
                                                           tmp_path, monkeypatch):
    # Simulate replugging the same serial on the same channel with a new ifindex.
    arm, cams = Mock(), Mock()
    fixture, approach = Mock(), Mock()
    monkeypatch.setattr(place, "FixturePickup", fixture)
    monkeypatch.setattr(pick, "approach", approach)
    task = dict(bound_box, trajectory="demo", selected_cameras={})
    link = SimpleNamespace(pick_ensemble_steps=16, pick_phase_filter=False)
    control = ExpertStop(check_transport=box_cycle.box_write_guard(task))

    @contextmanager
    def connect(channel, *, verify_binding):
        assert channel == "can1"
        verify_binding()
        if changed == "during_connect":
            station[1]["ifindex"] += 1
        verify_binding()
        if changed == "during_feedback":
            station[1]["ifindex"] += 1
        yield arm

    session = Mock(side_effect=connect)
    monkeypatch.setattr(mod, "piper_session", session)
    if changed == "during_preview":
        station[1]["ifindex"] += 1
    with pytest.raises(RuntimeError, match="绑定"):
        if mod is place:
            args = SimpleNamespace(policy="roll-jepa-e2", side="right", batch_dir=tmp_path)
            panel = place.Panel((100, 140, 198, 233), [.12, .04, .42, .95])
            place.run_trial(args, task, None, cams, panel, control, link, 16, tmp_path / "policy.pt")
        else:
            guard = SimpleNamespace(bounds=np.zeros((6, 2)), events={})
            setup = SimpleNamespace(task=task, guard=guard)
            pick.run_pick(setup, cams, link, pick.Panel("roll-jepa-e2"), control,
                          box_cycle.verify_box_binding, tmp_path)
    assert session.call_count == (0 if changed == "during_preview" else 1)
    assert not control.dispatched and control.report is None
    fixture.assert_not_called()
    approach.assert_not_called()
    arm.ensure_can_control.assert_not_called()
    arm.set_gripper_width.assert_not_called()
    arm.robot.move_j.assert_not_called()
    result, = tmp_path.rglob("result.json")
    report = json.loads(result.read_text())
    assert report["outcome"] == "interrupted" and "绑定" in report["error"]
    assert report["can_transport"]["ifindex"] == 11 and report["can_port"] == "can1"


def test_monitor_rechecks_adapter_after_acquiring_lease(monkeypatch, bound_box, station, tmp_path):
    arm = Mock()
    @contextmanager
    def lease():
        station[1]["usb"] = "3-9.2"
        yield
    monkeypatch.setattr(place, "driver_lease", lease)
    monkeypatch.setattr(place, "start_issue", lambda _: "")
    monkeypatch.setattr(place, "FixturePickup", Mock())
    panel = place.Panel((100, 140, 198, 233), [.12, .04, .42, .95])
    args = SimpleNamespace(policy="act-relative", side="right", batch_dir=tmp_path)
    task = dict(bound_box, trajectory="demo", selected_cameras={})
    with pytest.raises(RuntimeError, match="绑定"):
        place.checked_start(arm, args, task, None, Mock(), panel, ExpertStop(), Mock(), 50, tmp_path/"a.pt")
    place.piper_session.assert_not_called()
    place.FixturePickup.assert_not_called()
    arm.robot.move_j.assert_not_called()


@pytest.mark.parametrize("fault", ["serial", "ifindex", "unreadable"])
def test_write_guard_checks_sysfs_without_running_ip_and_latches_failure(station, bound_box, fault):
    check = box_cycle.box_write_guard(bound_box)
    ctl = ExpertStop(check_transport=check)
    arm = Mock()
    interface = record_real.can_binding.NET / "can1"
    record_real.can_binding.inventory.side_effect = AssertionError("ip in control loop")
    with pytest.raises(RuntimeError, match="绑定"):
        with ctl.attached(arm):
            ctl.write(arm.robot.enable)
            if fault == "unreadable":
                (interface / "serial").write_text("")
                (interface / "ifindex").write_text("unknown")
            elif fault == "serial":
                (interface / "serial").write_text(station[0]["serial"])
            else:
                (interface / "ifindex").write_text("21")
            ctl.write(arm.gripper.move_gripper_m, value=.09)
    arm.robot.enable.assert_called_once()
    arm.gripper.move_gripper_m.assert_not_called()
    arm.robot.move_j.assert_not_called()
    assert not ctl.report["sent"] and not ctl.report["confirmed"]


def test_missing_role_and_forged_channel_are_rejected(bound_box):
    for invalid in ({"can_port": "can0"}, dict(bound_box, arm="A"), dict(bound_box, can_port="can0")):
        with pytest.raises(RuntimeError, match="绑定"):
            box_cycle.verify_box_binding(invalid)


@pytest.mark.parametrize("actual", ["can1", "can0"])
def test_installed_sdk_transmit_socket_with_in_memory_bus(monkeypatch, bound_box, actual):
    """Use the workstation's actual SDK factory and context, never a physical socket."""
    import can
    from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
    from pyAgxArm.protocols.can_protocol.drivers.core.driver_context import DriverContext
    from tube_box_transfer.hardware.piper_can import connected_piper

    bus = Mock()
    bus.socket.getsockname.return_value = (actual,)
    factory = Mock(return_value=bus)
    monkeypatch.setattr(can.interface, "Bus", factory)
    monkeypatch.setattr(can, "Bus", factory)
    monkeypatch.setattr(CanCommImpl, "check_can", Mock())
    monkeypatch.setattr(DriverContext, "start_th", Mock())
    verify = Mock(side_effect=lambda: box_cycle.verify_box_binding(bound_box))
    with pytest.raises(RuntimeError, match="SocketCAN") if actual != "can1" else nullcontext():
        with connected_piper("can1", wait_for_feedback=False, verify_binding=verify) as arm:
            assert actual == "can1" and arm.gripper is not None
    assert verify.call_count == 2
    assert factory.call_count == 1 and factory.call_args.kwargs["channel"] == "can1"
    bus.socket.getsockname.assert_called_once()
    bus.send.assert_not_called()
    bus.recv.assert_not_called()
    assert bus.shutdown.called
