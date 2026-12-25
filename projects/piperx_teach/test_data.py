"""Feedback alignment, camera failures, mock device configuration and demo integrity."""

from types import SimpleNamespace as NS
import csv, io, json, time
import threading
import pytest
import numpy as np
import h5py
from unittest.mock import Mock, patch
import configuration as cfg
from align import export, pairs, choose, load_csv, finish
from record import Journal
from streams import W, H, open_rs, read_rs, Writer
from guide import Model, Guide, Guard, rot
from selftest import check
from simulate import example, plant, Q0, mj
import practice as p
from test_guide import offline_driver, feed
from pathlib import Path


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return check(tmp_path_factory.mktemp("offline"))


def test_full_integrity(demo):
    d = demo / "episode_0001"
    assert len(load_csv(d / "wrist.csv")) == 126 and len(load_csv(d / "global.csv")) == 126
    with h5py.File(d / "aligned.h5", "r") as f:
        assert f["robot_feedback/joint_pos"].shape == (840, 6)
        assert f["robot_feedback/gripper_pos"].shape == (840, 1)
        assert f["robot_feedback/tcp_pose"].shape == (840, 6)
        assert np.max(abs(f["action_ts_ns"][:] - f["host_ts_ns"][:] - 50_000_000)) == 0
        assert np.allclose(f["observation.eef_pose"][:, -1], f["observation.state"][:, -1])
        assert np.allclose(f["observation.eef_pose"][0, :6], example().tcp(Q0))
        assert np.max(abs(f["sync/global/offset_ns"][:])) <= 25_000_000
    assert "离线合成示例" in (d / "Review.html").read_text(encoding="utf8")


@pytest.mark.parametrize(
    "which",
    [
        "stamp12_s",
        "stamp34_s",
        "stamp56_s",
        "stamp_grip_s",
        "host_ns",
        "wall_ns",
        "gap_m",
        "q_rad_1",
    ],
)
def test_bad_sample(demo, which):
    rs = load_csv(demo / "episode_0001" / "robot.csv")
    rs[225][which] = "300"
    with pytest.raises(Guard):
        pairs(rs, np.array([11_100_000_000], np.int64))


@pytest.mark.parametrize("key", ["stamp_grip_s", "stamp56_s"])
def test_stalled_feedback(demo, key):
    rows = load_csv(demo / "episode_0001" / "robot.csv")
    for i in range(201, 217):
        rows[i][key] = rows[200][key]
    with pytest.raises(Guard):
        pairs(rows, np.array([11_021_000_000], np.int64))


def test_duplicate_and_late_images():
    with pytest.raises(Guard, match="duplicate"):
        choose(np.array([0, 20, 40]), np.array([17, 19]), "wrist")
    with pytest.raises(Guard, match="offset"):
        choose(np.array([0, 80000000]), np.array([40000000]), "wrist")
    with pytest.raises(Guard, match="host timestamps"):
        choose(np.array([7, 7]), np.array([7]), "wrist")


@pytest.mark.parametrize("issue", ["skew", "truncated", "discontinuous", "lost", "fault"])
def test_retain_failed(demo, issue, tmp_path):
    import shutil

    shutil.copytree(
        demo,
        tmp_path / "test",
        ignore=shutil.ignore_patterns("*.h5", "Review.html", "quality.json"),
    )
    path = tmp_path / "test"
    d = path / "episode_0001"
    f = d / "wrist.csv"
    if issue == "skew":
        # Two 20 Hz simulated streams, ±20 ms from the targets, 40 ms apart.
        for role, s in [("wrist", 1), ("global", -1)]:
            f = d / (role + ".csv")
            rows = load_csv(f)
            for i, row in enumerate(rows):
                row["host_ns"] = 10_000_000_000 + i * 50_000_000 + s * 20_000_000
            with f.open("w", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    elif issue == "truncated":
        (d / "wrist.mjpg").write_bytes(b"bad")
    elif issue == "fault":
        f = path / "events.json"
        j = json.loads(f.read_text())
        j["events"][0]["reason"] = "fault"
        f.write_text(json.dumps(j))
    else:
        rows = load_csv(f)
        if issue == "lost":
            rows = rows[:30] + rows[34:]
        else:
            rows[29]["frame_number"] = rows[28]["frame_number"]
        with f.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = finish(path)
    assert result[0]["alignment"] == "REJECT"
    if issue == "skew":
        assert "skew" in result[0]["error"]
    assert (d / "robot.csv").is_file() and not (d / "aligned.h5").exists()


def test_slow_console_is_not_on_control_or_disk_thread(tmp_path):
    cam = NS(active=NS(value=0), verify=Mock())
    blocked, release = threading.Event(), threading.Event()
    threads = []

    def stall(*args, **kwargs):
        threads.append(threading.current_thread())
        blocked.set()
        release.wait(1)

    with patch("record.print", side_effect=stall), Journal(tmp_path, cam) as log:
        try:
            log.add([10], "r")
            assert blocked.wait(1) and threads == [log.console]
            log.add([5_000_010])
            log.add([500_000_010], "r")
            assert log.current == 0 and log.events[0]["reason"] == "operator"
        finally:
            release.set()
    assert not log.console.is_alive() and log.issue is None
    assert len(load_csv(tmp_path / "episode_0001" / "robot.csv")) == 2


def test_recording_fails_only(tmp_path):
    cam = NS(active=NS(value=0), verify=Mock())
    with Journal(tmp_path, cam) as j:
        j.add([5], "r")
        assert j.current == 1
        cam.verify.side_effect = Guard("camera lost")
        j.add([7])
        assert j.current == 0 and j.issue == "camera lost"
        j.add([9], "r")
    assert cam.active.value == 0 and len(j.events) == 1
    assert json.loads((tmp_path / "events.json").read_text())["issue"] == "camera lost"


def test_calibration_and_units():
    obj = example()
    m, d = plant(obj, 0.1)
    d.qpos[:] = Q0
    mj.mj_forward(m, d)
    tcp = obj.tcp(Q0)
    r = d.xmat[m.body("link6").id].reshape(3, 3)
    assert np.allclose(rot(*tcp[3:]), r)
    assert np.allclose(tcp[:3], d.xpos[m.body("link6").id] + 0.113 * r[:, 2])
    assert np.max(abs(obj.gravity(Q0, 0.1) - d.qfrc_bias)) < 1e-6
    assert np.max(abs(obj.gravity(Q0, 0.1) - Model(142).gravity(Q0, 0.1))) > 0.01
    assert obj.com(0.1)[0] < 0 and obj.com(0.0)[0] < obj.com(0.1)[0]


@pytest.mark.parametrize(
    "kw",
    [
        dict(camera_g=-1),
        dict(camera_g=105, camera_mm=[0, 2, 0]),
        dict(camera_g=130, camera_mm=[120, 200, 0]),
        dict(camera_g=120, camera_mm=[0.06, 0.04, 0]),
        dict(camera_g=300, camera_mm=[80, 25, 50]),
    ],
)
def test_check_camera_mass(kw):
    with pytest.raises(Guard):
        Model(142, **kw)


@pytest.mark.parametrize(
    "mapping",
    [{"wrist": "12345", "global": "12345"}, {"wrist": "12345"}, {"global": "", "wrist": "11"}],
)
def test_invalid_serials(mapping):
    with pytest.raises(Guard):
        cfg.check_serials(mapping)


def test_missing_config(tmp_path):
    with (
        pytest.raises(Guard, match="实测"),
        patch.object(p, "connect") as connect,
        patch.object(p.station, "local_console"),
        patch.object(p.sys, "platform", "linux"),
    ):
        p.main(["A", "--live", "--config", str(tmp_path / "none.json")])
    connect.assert_not_called()


def test_setup(tmp_path):
    dest = tmp_path / "data.json"
    with patch("builtins.input", side_effect=["142", "105", "63 26 38", "", ""]):
        cfg.configure(dest)
    j = cfg.load(dest, True)
    assert j["camera_mm"] == [63.0, 26.0, 38.0] and j["serials"] == cfg.DEFAULT_SERIAL
    old = dest.read_bytes()
    with (
        patch("builtins.input", side_effect=["142", "105", "-63 26 38", "", ""]),
        pytest.raises(Guard),
    ):
        cfg.configure(dest)
    assert dest.read_bytes() == old


def test_no_implicitly_enabled():
    with pytest.raises(Guard):
        p.main(["--enable", "--demo"])


def test_grip_read():
    a, mon, tx = offline_driver()
    t = time.time()
    for gap in (0.0, 0.07, 0.099, 0.1):
        feed(a, gap=gap, when=t)
        s = mon.read()
        assert s.grip_stamp == t and s.gap == pytest.approx(gap)
    assert not tx


def test_open_rs():
    r = Mock()
    pipe = r.pipeline.return_value
    config = r.config.return_value
    profile = pipe.start.return_value
    profile.get_device.return_value.get_info.side_effect = ["1234", "name", "firmware"]
    v = profile.get_stream.return_value.as_video_stream_profile.return_value
    v.get_intrinsics.return_value = NS(
        width=W, height=H, ppx=314.0, ppy=247.0, fx=510.0, fy=510.0, model="a", coeffs=[0.0] * 5
    )
    v.fps.return_value = 30
    pp, meta = open_rs(r, "1234")
    config.enable_device.assert_called_once_with("1234")
    config.enable_stream.assert_called_once_with(r.stream.color, W, H, r.format.rgb8, 30)
    assert meta["fx"] == 510.0 and meta["serial"] == "1234"
    profile.get_device.return_value.get_info.side_effect = ["4321"]
    with pytest.raises(Guard):
        open_rs(r, "1234")
    pp.stop.assert_called_once()


def test_prefer_neighbour_with_tighter_sync():
    from align import match_pair

    target = np.array([50, 100, 150], dtype=np.int64) * 1000000
    views = {}
    for role, values in [("wrist", [34, 67, 100, 133, 166]), ("global", [33, 66, 99, 132, 165])]:
        host = np.array(values, np.int64) * 1000000
        index, delta = choose(host, target, role)
        views[role] = dict(host=host, index=index, delta=delta)
    assert abs(views["wrist"]["delta"][0] - views["global"]["delta"][0]) == 32_000_000
    assert np.max(abs(match_pair(views, target))) == 1_000_000


def test_missing_color():
    pipe = Mock()
    pipe.wait_for_frames.return_value.get_color_frame.return_value = None
    with pytest.raises(Guard):
        read_rs(pipe)
