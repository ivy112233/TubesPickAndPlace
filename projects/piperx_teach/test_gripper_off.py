"""No physical devices. Exercise the CLI, pinned SDK frames and VirtualBus."""

from contextlib import nullcontext
import json
import threading
import time
from unittest.mock import Mock, patch

import can
from can.interfaces.virtual import VirtualBus
import pytest

import configuration as config
import gripper_off as off
import practice
import station
from guide import Guard
from test_station import adapter, packets


def feedback(on, *, stamp=0., mode=0, fault=0, teach=2):
    frames = list(packets(1200, 64 * int(on) + fault, teach, stamp, mode))
    frames[0].data[1] = 0
    frames[0].data[4] = 1  # B after stopping factory teaching, without MoveJ handoff
    for fid in off.DRIVES:
        frames.append(can.Message(timestamp=stamp, arbitration_id=fid, is_extended_id=False,
                                  data=[0, 240, 0, 30, 30, 64, 0, 0]))
    return frames


@pytest.mark.parametrize("ack", [True, False])
def test_one_gripper_frame_and_fresh_feedback(ack, capsys):
    sent = []
    stop = threading.Event()
    name = "piperx_gripper_off_virtual"

    def emulate(peer):
        while not stop.is_set():
            for msg in feedback(not (sent and ack)):
                peer.send(msg)
            frame = peer.recv(timeout=0.005)
            if frame is not None:
                sent.append(frame)

    with (
        VirtualBus(name) as peer,
        patch("can.interface.Bus", return_value=VirtualBus(name)),
        patch.object(station, "resolve", return_value=adapter()),
        patch.object(station, "local_console"),
        patch.object(station, "lease", return_value=nullcontext()),
        patch("builtins.input", return_value="B OFF"),
        patch.object(practice, "arm_factory", side_effect=AssertionError),
        patch.object(practice, "load", side_effect=AssertionError),
    ):
        worker = threading.Thread(target=emulate, args=(peer,), daemon=True)
        worker.start()
        try:
            with (nullcontext() if ack else pytest.raises(Guard, match="夹爪仍使能")):
                practice.main(["B", "--disable-gripper"])
        finally:
            stop.set()
            worker.join(1)
        assert not worker.is_alive() and peer.recv(timeout=0) is None
        assert ("已确认夹爪失能" in capsys.readouterr().out) == ack
    assert len(sent) == 1
    frame = sent[0]
    assert frame.arbitration_id == 0x159 and bytes(frame.data) == bytes(8)
    assert not (frame.is_extended_id or frame.is_error_frame or frame.is_remote_frame or frame.is_fd)


def test_matches_bundled_sdk_width_disable():
    # Build a disconnected SDK object and intercept the packet before transport.
    arm, grip = practice.arm_factory("virtual_only", "v189")
    assert arm._ctx.get_comm() is None
    arm._ctx._run_parser_packet_funs(feedback(True, stamp=time.time())[4])
    assert grip.get_gripper_status().msg.mode == "width"
    with patch.object(grip, "_send_msg") as capture:
        grip.disable_gripper()
    expected = grip._parser.pack(capture.call_args.args[0])
    assert expected.equals(off.disable_frame())


@pytest.mark.parametrize("action", ["already_off", "cancel", "swapped", "changed", "axes", "noack"])
def test_interlocks(action):
    bus = Mock()
    status = (True, (True,) * 6, (2, 1, 2))
    disabled = (False, *status[1:])
    states = [status, status, disabled]
    if action == "already_off":
        states[0] = disabled
    if action == "changed":
        states[1] = disabled
    if action == "axes":
        states[2] = (False, (False,) * 6, status[2])
    if action == "noack":
        states[2] = Guard("无反馈")
    bindings = [adapter()] * 4
    if action == "swapped":
        bindings[2] = adapter(channel="can1")
    with (
        patch.object(station, "local_console"),
        patch.object(station, "resolve", side_effect=bindings),
        patch.object(station, "lease", return_value=nullcontext()),
        patch("can.interface.Bus", return_value=nullcontext(bus)),
        patch("builtins.input", return_value="A OFF" if action == "cancel" else "B OFF") as prompt,
        patch.object(off, "observe", side_effect=states),
        nullcontext() if action == "already_off" else pytest.raises(Guard),
    ):
        practice.main(["B", "--disable-gripper"])
    assert bus.send.call_count == int(action in ("axes", "noack"))
    if action == "already_off":
        prompt.assert_not_called()


@pytest.mark.parametrize("args", [["--live"], ["--enable"], ["--record"], ["--range"], ["--check"]])
def test_exclusive(args):
    with patch("can.interface.Bus") as opened, pytest.raises((Guard, SystemExit)):
        practice.main(["B", "--disable-gripper", *args])
    opened.assert_not_called()


def test_no_remote_release():
    with (
        patch.dict("os.environ", SSH_CONNECTION="remote"),
        patch.object(station.sys.stdin, "isatty", return_value=True),
        patch.object(station, "resolve") as resolve,
        pytest.raises(Guard, match="SSH"),
    ):
        practice.main(["B", "--disable-gripper"])
    resolve.assert_not_called()


@pytest.mark.parametrize("invalid", ["missing", "old", "angle", "fault", "conflict", "moving",
                                     "teaching", "single", "reenabled"])
def test_bad_feedback(invalid):
    first = time.time() - 0.21
    rows = []
    for n in range(3):
        batch = feedback(invalid == "reenabled" and n == 2,
                         stamp=first + n * 0.10, mode=int(invalid == "angle"),
                         fault=int(invalid == "fault"), teach=1 if invalid == "teaching" else 2)
        if invalid == "missing":
            batch.pop()
        if invalid == "old":
            batch[4].timestamp -= 1
        if invalid == "moving" and n == 1:
            batch[1].data[2] += 10
        if invalid == "conflict":
            batch.append(can.Message(timestamp=first, arbitration_id=0x159, is_extended_id=False))
        if invalid == "single" and n < 2:
            batch.pop(4)
        rows.extend(batch)
    bus = Mock()
    bus.recv.side_effect = rows + [None]
    with patch.object(off, "wall_ns", side_effect=[int((first - 0.01)*1e9), int((first + 0.21)*1e9)]):
        with pytest.raises(Guard):
            off.observe(bus, after_send=invalid == "reenabled")
    bus.send.assert_not_called()


def test_draft_and_upgrade(tmp_path):
    profile = station.profile("B")
    path = tmp_path / "installation_B.local.json"
    draft = dict(profile, revision="R4", measured=False, sources=config.DRAFT_SOURCES,
                 mass_g=138.97, camera_g=117.97, camera_mm=[63, 26, 38], closed_mm=0.0)
    path.write_text(json.dumps(draft))
    assert config.load(path, info=profile) == draft
    with pytest.raises(Guard):
        config.load(path, info=station.profile("A"))
    with pytest.raises(Guard, match="实测"):
        config.load(path, required=True, info=profile)
    with pytest.raises(Guard):
        config.load(path, required=True, info=station.profile("A"), allow_estimate=True)
    with (
        patch.object(station, "local_console"),
        patch.object(station, "resolve", return_value=adapter()),
        patch.object(station, "lease", return_value=nullcontext()),
        patch.object(practice, "capture") as capture,
    ):
        practice.main(["B", "--config", str(path), "--live"])
        opts, used, model = capture.call_args.args
        assert opts.live and opts.closed_mm == 0 and used == draft
        assert model.camera_mass == pytest.approx(0.11797)
        assert model.camera_pos == pytest.approx([0.063, 0.026, 0.038])
    assert json.loads(path.read_text()) == draft
    with (
        patch.object(station.sys.stdin, "isatty", return_value=True),
        patch.object(station, "resolve", return_value=adapter()),
        patch.object(station, "lease", return_value=nullcontext()),
        patch.object(practice, "capture") as capture,
    ):
        practice.main(["B", "--config", str(path), "--record", "--closed-mm", "-0.3"])
        assert capture.call_args.args[1]["closed_mm"] == -0.3
    with patch("builtins.input", side_effect=["", "", "60 20 40", "-0.3"]):
        config.configure(path, profile)
    result = config.load(path, True, profile)
    assert result["measured"] and "sources" not in result
    assert result["mass_g"] == 138.97 and result["camera_g"] == 117.97
    assert result["camera_mm"] == [60, 20, 40] and result["closed_mm"] == -0.3
    assert json.loads(next(tmp_path.glob("*.bak")).read_text()) == draft
