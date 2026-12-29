"""Offline checks for the two independent workstation recordings."""

from contextlib import nullcontext
import csv
import json
import struct
import time
from types import SimpleNamespace
from unittest.mock import Mock

import can
import numpy as np
import pytest

import record_real as cli
import station_capture as capture


def test_options_and_profiles():
    config = cli.Config.load()
    a, b = (cli.camera_specs(key, config) for key in "AB")
    assert {k: v for k, v in a.items() if k in b} == {k: b[k] for k in ("side_d415", "global_d455")}
    assert a["wrist_d435"]["serial"] == config["camera"]["serial"] == "801212071416"
    assert b["wrist_d435i"]["serial"] == "140122074456"
    assert not cli.arguments(["A"]).execute
    for argv in (["B", "--x-mm", "250"], ["A", "--side", "left"], ["B", "--slots", "G4", "E4"],
                 ["A", "--probe", "1", "--execute"], ["B", "--probe", "nan"]):
        with pytest.raises(SystemExit):
            cli.arguments(argv)


def test_adapter_not_selected_by_channel(monkeypatch):
    fake = dict(serial="wrong", channel="can0", operstate="UP", state="ERROR-ACTIVE", bitrate=1000000)
    monkeypatch.setattr(cli.can_binding, "inventory", lambda: [fake])
    with pytest.raises(RuntimeError):
        cli.transport("B")
    fake.update(serial="002B002F4648571020303731", channel="can2")
    assert cli.transport("B")["channel"] == "can2"
    fake.update(operstate="DOWN")
    with pytest.raises(RuntimeError):
        cli.transport("B")


@pytest.mark.parametrize("a,b", [("can0", "can1"), ("can1", "can0")])
def test_dual_can_binding_and_reconnect(monkeypatch, a, b):
    common = dict(operstate="UP", state="ERROR-ACTIVE", bitrate=1_000_000)
    links = [dict(common, channel=b, ifindex=7, serial="002B002F4648571020303731"),
             dict(common, channel=a, ifindex=8, serial="002100445547570420303135")]
    monkeypatch.setattr(cli.can_binding, "inventory", lambda: links)
    for arm, channel in (("A", a), ("B", b)):
        task = dict(arm=arm, can_transport=cli.transport(arm).copy(), can_port=channel)
        cli.verify_binding(task)
        with pytest.raises(RuntimeError):
            cli.verify_binding(dict(task, can_port=b if arm == "A" else a))
        cli.transport(arm)["ifindex"] += 1
        with pytest.raises(RuntimeError):
            cli.verify_binding(task)
    links.pop()
    with pytest.raises(RuntimeError):
        cli.transport("A")


def test_borrowed_wrist_survives_stages(monkeypatch):
    from tube_sorting.common.hardware import piper, slot_approach
    cfg = cli.Config.load()
    lease = SimpleNamespace(stream=SimpleNamespace(closed=False))
    camera = SimpleNamespace(serial=cfg["camera"]["serial"], capture=lambda: None)
    monkeypatch.setattr(slot_approach, "color_intrinsics", lambda *_: {})
    monkeypatch.setattr(slot_approach, "camera_contract", lambda *_: {})
    monkeypatch.setattr(slot_approach, "validate_calibration", lambda *a, **kw: None)
    driver = SimpleNamespace(connect=lambda: None, prepare_gripper=lambda **kw: None,
                             robot=SimpleNamespace(disconnect=lambda: None))
    monkeypatch.setattr(piper, "PiperAdapter", lambda _: SimpleNamespace(driver=driver))
    check = lambda: None
    with slot_approach.shared_wrist(cfg, camera, lease, check):
        for _ in range(2):
            devices = slot_approach.SlotApproachDevices(cfg, {"speed_percent": 10})
            devices.open(None)
            assert devices.camera is camera and driver._recording_check is check
            assert not devices.close()
    assert slot_approach._session_wrist.get() is None


class FakeBus:
    def __init__(self, **kwargs):
        self.index = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def recv(self, timeout):
        i = self.index % 8
        self.index += 1
        if not i:
            time.sleep(.005)
        data = [bytes(8), struct.pack(">ii", 125000, -150000), struct.pack(">ii", 240000, 90000),
                bytes(8), struct.pack(">ii", 90000, -90000), bytes(8), bytes(8),
                struct.pack(">ihBB", 5100, -300, 64, 0)]
        return can.Message(timestamp=time.time(), arbitration_id=0x2A1 + i, data=data[i], is_extended_id=False)


def test_startup_ignores_frames_queued_before_can_filters():
    bus = FakeBus()
    packets = [can.Message(timestamp=time.time(), arbitration_id=0x255,
                            is_extended_id=False, data=bytes(8))]
    packets.extend(bus.recv(.1) for _ in range(7))
    packets.append(can.Message(timestamp=time.time(), arbitration_id=0x2A8,
                               is_extended_id=True, data=bytes(8)))
    packets.append(bus.recv(.1))
    bus.recv = Mock(side_effect=packets)
    row = next(capture.feedback_rows(bus, capture.Event()))
    assert bus.recv.call_count == len(packets)
    assert row[14] == pytest.approx(.0051)


def test_startup_failure_skips_empty_video(tmp_path, monkeypatch):
    record = capture.Recording(tmp_path, {})
    record.start_ns = time.time_ns()
    record.frames["wrist_d435"] = dict(encoded=0, new=0)
    monkeypatch.setattr(capture.cv2, "VideoCapture", Mock(side_effect=AssertionError("empty video")))
    record.finish(RuntimeError("startup failed"))
    summary = json.loads((tmp_path / "capture.json").read_text())
    assert not summary["complete"] and "startup failed" in summary["interruption"]
    assert summary["frames"]["wrist_d435"]["video_frames"] == 0


class FakeCamera:
    def __init__(self, serial, **kwargs):
        self.serial = serial
        self.number = 0
        self.image = np.zeros((480, 640, 3), np.uint8)
        self.pipeline = self
        self.rs = SimpleNamespace(stream=SimpleNamespace(color=1))

    def start(self): pass
    def stop(self): pass
    def get_active_profile(self): return self
    def get_stream(self, stream): return self
    def as_video_stream_profile(self): return self
    def fps(self): return 30
    def get_intrinsics(self):
        return SimpleNamespace(width=640, height=480, fx=600., fy=600., ppx=320., ppy=240.,
                               model="inverse_brown_conrady", coeffs=[.1, 0, 0, 0, 0])

    def capture(self):
        time.sleep(1/30)
        self.number += 1
        return SimpleNamespace(color=self.image, timestamp=time.monotonic(), source_frame_number=self.number,
                               source_timestamp_ms=self.number * 1000/30, metadata={})


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("interrupted", [True, False])
def test_three_videos_and_passive_can(tmp_path, monkeypatch, interrupted):
    monkeypatch.setattr(can, "Bus", FakeBus)
    monkeypatch.setattr(capture, "WristCamera", FakeCamera)
    cameras = cli.camera_specs("A" if interrupted else "B", cli.Config.load())
    try:
        with capture.Recording(tmp_path, cameras, channel="fake") as record:
            record.check()
            if interrupted:
                raise KeyboardInterrupt
            record.completed = True
    except KeyboardInterrupt:
        assert interrupted
    summary = json.loads((tmp_path / "capture.json").read_text())
    assert summary["complete"] is not interrupted
    assert not summary["errors"]
    state = rows(tmp_path / "arm_state.csv")
    assert len(state) > 1
    for key, val in dict(j1_rad=np.pi/2, j2_rad=-np.pi/2, flange_y_m=-.15, roll_rad=np.pi/2,
                         width_m=.0051, force_n=-.3).items():
        assert float(state[0][key]) == pytest.approx(val)
    aligned = rows(tmp_path / "alignment.csv")
    assert {row["camera"] for row in aligned if row["state_index"]} == set(cameras)
    for name, stats in summary["frames"].items():
        frames = rows(tmp_path / f"{name}.frames.csv")
        assert stats["video_frames"] == len(frames) >= 30
        assert [int(row["video_index"]) for row in frames] == list(range(len(frames)))
        assert sum(row["camera"] == name for row in aligned) == len(frames)
        assert json.loads((tmp_path / f"{name}.intrinsics.json").read_text())["distortion"][0] == .1


@pytest.mark.parametrize("stop_at", [None, "preview", "home"])
def test_v8c_selected_goal_and_capture(tmp_path, monkeypatch, stop_at):
    import baseline_trials as batch
    import validate_placement as entry
    import pyrealsense2 as rs
    import cv2

    cameras = cli.camera_specs("B", cli.Config.load())
    args = cli.arguments(["B", "--execute"])
    task = cli.box_plan(args, cameras)
    assert task["options"] == ["--policy", "act-relative", "--continuous-y-v8c", "--side", "right",
                               "--wrist-serial", "140122074456"]
    task.update(arm="B", can_port="can1", selected_cameras=cameras)
    link_b = dict(channel="can1", ifindex=11, usb="3-7.1", serial="002B002F4648571020303731",
                  operstate="UP", state="ERROR-ACTIVE", bitrate=1_000_000)
    task["can_transport"] = link_b.copy()
    monkeypatch.setattr(cli.can_binding, "inventory", lambda: [link_b])
    monkeypatch.setattr(cli.can_binding, "NET", tmp_path / "net")
    device = SimpleNamespace(get_info=lambda field: "140122074456" if field == rs.camera_info.serial_number
                             else "RealSense D435I")
    monkeypatch.setattr(rs, "context", lambda: SimpleNamespace(query_devices=lambda: [device]))
    monkeypatch.setattr(can, "Bus", FakeBus)
    monkeypatch.setattr(capture, "WristCamera", Mock(side_effect=FakeCamera))

    class Stream(FakeCamera):
        def poll_for_frames(self):
            self.number += 1
            return SimpleNamespace(get_color_frame=lambda: self)

        def get_data(self): return self.image
        def get_timestamp(self): return self.number * 1000/30
        def get_frame_timestamp_domain(self): return rs.timestamp_domain.hardware_clock
        def get_frame_number(self): return self.number

    streams = []
    def color_stream(serial, profile):
        streams.append(serial)
        return nullcontext(Stream(serial))
    monkeypatch.setattr(entry, "color_stream", color_stream)
    arm = Mock()
    arm.joints.msg = [.12, 1., -.5, 0., 0., .1]
    arm.arm_status.ctrl_mode = 2
    arm.arm_status.teach_status = 2
    arm.controller_fault.return_value = ""
    arm.joints_still.return_value = True
    arm.gripper_width_mm.return_value = -2.7
    def poll():
        for sample in (arm.status, arm.joints, arm.pose, arm.grip):
            sample.timestamp = time.time()
    arm.poll.side_effect = poll
    connection = Mock(return_value=nullcontext(arm))
    monkeypatch.setattr(entry, "connected_piper", connection)
    monkeypatch.setattr(entry, "driver_lease", nullcontext)
    monkeypatch.setattr(entry, "piper_session", Mock(side_effect=AssertionError("duplicate session")))
    monkeypatch.setattr(entry, "measured_state", Mock())
    monkeypatch.setattr(entry, "save_video", Mock())
    monkeypatch.setattr("tube_box_transfer.hardware.expert_stop.hold_enabled_joints",
                        Mock(return_value=dict(confirmed=True)))
    link = SimpleNamespace(requires_goal_uv=True, goal_site=None)
    monkeypatch.setattr(entry, "policy_process", lambda *a, **kw: nullcontext((link, 50)))
    def fixture(robot, plan):
        def pickup(*args):
            robot.stop_control.dispatched = True
            robot.on_action(time.time_ns(), None, .09)
            robot.gripper_width_mm.return_value = 52.4
            robot.observed.return_value = plan.handover
        return SimpleNamespace(pick_from_fixture=pickup, check_gripper=Mock())
    monkeypatch.setattr(entry, "FixturePickup", fixture)
    def rollout(*args, finish, **kwargs):
        finish.done = True
        arm.on_action(time.time_ns(), arm.joints.msg, None)
    monkeypatch.setattr(entry, "rollout", rollout)
    def home(pick, finish, report, z):
        if stop_at == "home":
            raise entry.ExpertStopped("stop")
        report.update(status="complete")
    monkeypatch.setattr(batch, "home_after_finish", home)
    for name in ("namedWindow", "destroyAllWindows", "imshow"):
        monkeypatch.setattr(cv2, name, Mock())
    mouse = Mock()
    monkeypatch.setattr(cv2, "setMouseCallback", mouse)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    calls = []
    def click(_):
        if stop_at == "preview":
            return 27
        if not calls:
            callback = mouse.call_args.args[1]
            for x, y in [(170, 224), (1010, 505)]:
                callback(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
                callback(cv2.EVENT_LBUTTONUP, x, y, 0, None)
        calls.append(1)
        time.sleep(.015)
        return 27 if len(calls) > 100 else -1
    monkeypatch.setattr(cv2, "waitKey", click)
    if stop_at:
        reason = "未启动 V8-C" if stop_at == "preview" else "回零 stopped"
        with pytest.raises(RuntimeError, match=reason):
            cli.run_box(tmp_path, task)
        summary = json.loads((tmp_path / "capture.json").read_text())
        assert not summary["complete"] and reason in summary["interruption"]
        assert (tmp_path / "alignment.csv").exists()
        assert (tmp_path / "action.csv").exists() == (stop_at == "home")
        return
    result = cli.run_box(tmp_path, task)
    assert result["outcome"] == "withdrawal_complete" and result["hold_confirmed"]
    assert result["home"] == "complete"
    connection.assert_called_once()
    assert connection.call_args.args == ("can1",) and not connection.call_args.kwargs["wait_for_feedback"]
    connection.call_args.kwargs["verify_binding"]()
    assert streams == ["324422300699", "140122074456"]
    assert capture.WristCamera.call_count == 1
    assert capture.WristCamera.call_args.kwargs["serial"] == "211622069098"
    summary = json.loads((tmp_path / "capture.json").read_text())
    assert summary["complete"] and summary["goal_xyxy_px"] == [121, 178, 219, 271]
    report = json.loads((cli.Path(result["validation"]) / "result.json").read_text())
    assert report["experiment"] == "Continuous Y ACT V8-C" and report["can_port"] == "can1"
    assert report["home"]["status"] == "complete" and report["hold"]["confirmed"]
    assert [r["stage"] for r in rows(tmp_path / "stages.csv")] == ["capture_ready", "fixture_pick", "policy", "home"]
    assert [r["stage"] for r in rows(tmp_path / "action.csv")] == ["fixture_pick", "policy"]
