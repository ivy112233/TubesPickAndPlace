"""Station acceptance with fabricated packets and temporary files only."""

import os
import struct
import json
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import can
import numpy as np
import pytest

import configuration as config
import passive
import practice as p
import station
from guide import Model, Guard
from record import Journal
from simulate import Q0


def adapter(role="B", channel="can0"):
    s = station.profile(role)
    return dict(
        channel=channel,
        ifindex=7,
        serial=s["adapter"],
        role=s["role"],
        state="ERROR-ACTIVE",
        operstate="UP",
        bitrate=1_000_000,
    )


def test_camera_presence_is_not_config(tmp_path):
    for subdir, sn in (
        ("a", station.EXTERNAL),
        ("b", "00001"),
        ("c", station.profile("B")["serials"]["wrist"]),
    ):
        d = tmp_path / subdir
        d.mkdir()
        (d / "serial").write_text(sn + "\n", encoding="ascii")
    found = station.camera_presence(tmp_path)
    assert len(found) == 3 and sum(found.values()) == 2
    assert found[station.EXTERNAL] and not found[station.profile("A")["serials"]["wrist"]]


def test_swapped_can_indices_and_tcp():
    a, b = station.profile("A"), station.profile("B")
    assert a["serials"]["global"] == b["serials"]["global"]
    assert a["serials"]["wrist"] != b["serials"]["wrist"]
    with patch.object(station, "inventory", return_value=[adapter("A", "can1"), adapter()]):
        assert station.resolve(a)["channel"] == "can1"
        assert station.resolve(b)["channel"] == "can0"
        with pytest.raises(Guard):
            station.resolve(a, "can0")
    x, y = [Model(150, tcp_z_m=i["tcp_z_m"]) for i in (a, b)]
    assert np.linalg.norm((x.tcp(Q0) - y.tcp(Q0))[:3]) == pytest.approx(0.0195)
    np.testing.assert_array_equal(x.gravity(Q0, 0.03), y.gravity(Q0, 0.03))


@pytest.mark.parametrize(
    "change",
    [
        dict(serial=None),
        dict(role="tube_sorting"),
        dict(state="BUS-OFF"),
        dict(operstate="DOWN"),
        dict(bitrate=500000),
        dict(ifindex=0),
    ],
)
def test_bad_binding(change):
    with (
        patch.object(station, "inventory", return_value=[{**adapter(), **change}]),
        pytest.raises(Guard),
    ):
        station.resolve(station.profile("B"))


def test_replug_during_connect():
    arm = Mock()
    with (
        patch.object(station, "inventory", side_effect=[[adapter()], [dict(adapter(), ifindex=9)]]),
        pytest.raises(Guard),
    ):
        station.bind(arm, station.profile("B"), adapter())
    arm.connect.assert_called_once()
    with (
        patch.object(station, "inventory", return_value=[adapter(), adapter()]),
        pytest.raises(Guard),
    ):
        station.resolve(station.profile("B"))


@pytest.mark.skipif(os.name != "posix", reason="Linux flock")
def test_conflict(tmp_path):
    with patch.object(station, "lock_paths", return_value=[tmp_path / "lock"]):
        with station.lease("A", True), pytest.raises(Guard):
            with station.lease("B", True):
                pytest.fail("two owners of the external camera")
        with station.lease("B", True):
            pass


def test_refuse_remote_before_io():
    with (
        patch.dict(os.environ, SSH_CONNECTION="remote"),
        patch.object(station.sys.stdin, "isatty", return_value=True),
        patch.object(station, "resolve") as resolve,
    ):
        with pytest.raises(Guard, match="SSH"):
            p.main(["B", "--live", "--enable"])
        resolve.assert_not_called()
    with pytest.raises(SystemExit):
        p.parser().parse_args(["A", "--l"])
    with pytest.raises(Guard):
        p.main(["--range"])


@pytest.mark.parametrize("stamp", [None, 99.99, 100.0, 100.09, 100.05])
def test_stop_acknowledgement(stamp):
    arm = Mock()
    arm.get_arm_status.return_value = NS(timestamp=stamp, msg=NS(arm_status=1)) if stamp else None
    with (
        patch.object(p, "wall_ns", side_effect=[100000000000, 100060000000]),
        patch.object(p.time, "sleep"),
    ):
        with nullcontext() if stamp == 100.05 else pytest.raises(Guard, match="UNCONFIRMED"):
            p.stop(arm)
    arm.electronic_emergency_stop.assert_called_once()


def test_config_identity_and_backup(tmp_path):
    path = tmp_path / "installation_B.local.json"
    for reading in ["-2.7", "0"]:
        with patch("builtins.input", side_effect=["142", "105", "60 20 40", reading]):
            config.configure(path, station.profile("B"))
        assert config.load(path, True, station.profile("B"))["closed_mm"] == float(reading)
    assert json.loads(next(tmp_path.glob("*.bak")).read_bytes())["closed_mm"] == -2.7
    with pytest.raises(Guard):
        config.load(path, True, station.profile("A"))


def packets(gap=-2700, status=128, teach=1, stamp=100.0, mode=0):
    def frame(i, data):
        return can.Message(timestamp=stamp, arbitration_id=i, is_extended_id=False, data=data)

    yield frame(0x2A1, [2, 11, 1, teach, 0, 0, 0, 0])
    for k, pair in enumerate([(1000, 80000), (-85000, 5000), (13500, 5500)]):
        yield frame(0x2A5 + k, struct.pack(">ii", *pair))
    yield frame(0x2A8, struct.pack(">ihBB", gap, 0, status, mode))


@pytest.mark.parametrize("status", [0, 128])
def test_full_passive_range(status):
    s = passive.Feedback(-2.7)
    for raw in [-2700, 47300, 97300]:
        for msg in packets(gap=raw, status=status):
            s.feed(msg)
        r = s.snapshot(100001000000)
        assert r.teach == 1 and r.raw_gap == pytest.approx(raw * 1e-6)
        assert r.gap == pytest.approx(raw * 1e-6 + 0.0027, abs=1e-9)
        assert r.q[2] == pytest.approx(np.deg2rad(-85))
    with pytest.raises(Guard):
        s.snapshot(101000000000)


@pytest.mark.parametrize(
    "bad", [dict(status=64), dict(status=192), dict(status=1), dict(teach=3), dict(mode=1)]
)
def test_passive_reject_mismatch(bad):
    sensor = passive.Feedback()
    with pytest.raises((Guard, ValueError)):
        for msg in packets(**bad):
            sensor.feed(msg)
        sensor.snapshot(100001000000)


def test_record_only_zero_and_timestamp(tmp_path):
    bus = Mock()
    cam = NS(active=NS(value=0), verify=lambda: None)
    seq = iter(["r", "", "q"])

    def read(bus, sensor, warm=False):
        stamp = 100.0 + read.i * 0.005
        read.i += 1
        for pkt in packets(stamp=stamp):
            sensor.feed(pkt)
        ns = round(stamp * 1e9)
        return sensor.snapshot(ns), ns, ns - 90_000_000_000

    read.i = 0
    with Journal(tmp_path, cam) as log, patch.object(passive, "read", side_effect=read):
        passive.record(bus, log, lambda: next(seq), 15.0, -2.7)
        assert cam.active.value == 0
    assert log.events[-1]["reason"] == "quit" and log.events[-1]["stop_ns"] == 10_015_000_000
    assert not bus.mock_calls
    assert "TEACH" in (tmp_path / "episode_0001" / "robot.csv").read_text()
    with patch.object(passive, "read", side_effect=read), pytest.raises(Guard, match="closed-mm"):
        passive.record(bus, log, lambda: "q", 15.0)


def test_passive_override_scoped(tmp_path):
    with (
        patch.object(p.sys.stdin, "isatty", return_value=True),
        patch.object(p.sys, "platform", "linux"),
        patch.object(station, "resolve", return_value=adapter()),
        patch.object(station, "lease", return_value=nullcontext()),
        patch.object(p, "capture") as capture,
    ):
        p.main(["B", "--record", "--closed-mm", "-2.7", "--config", str(tmp_path / "absent")])
        assert capture.call_args.args[1]["closed_mm"] == -2.7
        assert capture.call_args.args[2] is None
        with pytest.raises(Guard):
            p.main(["B", "--live", "--closed-mm", "-2.7"])
        capture.assert_called_once()
