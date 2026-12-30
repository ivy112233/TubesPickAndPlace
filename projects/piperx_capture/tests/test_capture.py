"""No sockets, RealSense pipelines or display are used by these tests."""
import json
import struct

import cv2
import h5py
import numpy as np
import pytest

from piperx_capture import desktop, live
from piperx_capture.__main__ import load_config
from piperx_capture.demo import EPOCH, demo, simulate, synthetic_config
from piperx_capture.episode import Take, export, read_rgb
from piperx_capture.mask import SPLIT, Mask
from piperx_capture.signals import (
    ADAPTER, CAMERAS, FIELDS, GRIP, IDS, J12, J34, J56, RYRZ, STATUS,
    TOP, XY, ZRX, Sample, check_mode, decode, previous, ticks, validate,
)


def test_wire_units_and_signs():
    data = struct.pack(">ii", -100000, 90000)
    assert decode(XY, data) == pytest.approx((-.1, .09))
    assert decode(ZRX, data) == pytest.approx((-.1, np.pi/2))
    for key in (RYRZ, J12, J34, J56):
        assert decode(key, data) == pytest.approx(np.deg2rad([-100, 90]))
    width = decode(GRIP, struct.pack(">ihBB", -1000, 37, 128, 0))
    assert width == pytest.approx((-.001, 128, 0, .037))
    with pytest.raises(ValueError):
        decode(J12, b"short")


@pytest.mark.parametrize("key,values", [
    (STATUS, (1, 0, 1, 0)), (STATUS, (2, 0, 3, 0)), (STATUS, (2, 1, 1, 0)),
    (STATUS, (2, 0, 1, 8)),
])
def test_fault_and_playback_guards(key, values):
    with pytest.raises(ValueError):
        check_mode(key, values)


@pytest.mark.parametrize("values", [
    (0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 2, 0), (2, 0x0B, 1, 0),
])
def test_calibration_does_not_require_teaching(values):
    check_mode(STATUS, values, calibration=True)
    if values[2] != 1:
        with pytest.raises(ValueError, match="示教记录"):
            check_mode(STATUS, values)


@pytest.mark.parametrize("values", [
    (0, 1, 0, 0), (1, 0, 0, 8), (2, 0x0C, 0, 0), (2, 0x0D, 0, 0),
    (2, 0, 3, 0), (2, 0, 4, 0), (2, 0, 5, 0), (2, 0, 7, 0),
    (7, 0, 0, 0), (0xFF, 0, 0, 0), (0, 0, 0xFF, 0),
])
def test_calibration_rejects_faults_playback_and_unknown_modes(values):
    with pytest.raises(ValueError):
        check_mode(STATUS, values, calibration=True)


@pytest.mark.parametrize("status", [0x00, 0x40, 0x80, 0xC0])
def test_gripper_width_independent_of_enable_and_zeroing(status):
    values = decode(GRIP, struct.pack(">ihBB", 101200, 3, status, 0))
    assert values == pytest.approx((.1012, status, 0, .003))
    check_mode(GRIP, values)
    for bit in range(6):
        with pytest.raises(ValueError, match="夹爪反馈故障"):
            check_mode(GRIP, (.1012, status | (1 << bit), 0, -.03))
    with pytest.raises(ValueError, match="开度模式"):
        check_mode(GRIP, (.1012, status, 1, -.03))


def test_binding_rejects_swapped_or_shared_adapters(monkeypatch):
    from tube_sorting.common.hardware import can_binding
    device = dict(serial=ADAPTER, channel="can1", operstate="UP", state="ERROR-ACTIVE", bitrate=1000000)
    devices = [device]
    monkeypatch.setattr(can_binding, "inventory", lambda: devices)
    assert live.resolve() == device
    device["channel"] = "can0"
    with pytest.raises(RuntimeError):
        live.resolve()
    device["channel"] = "can1"
    devices.append(device.copy())
    with pytest.raises(RuntimeError):
        live.resolve()


def test_causality_gaps_and_stale_packets():
    np.testing.assert_array_equal(previous([100, 130, 160], np.array([100,129,130,159]), 30), [0,0,1,1])
    for stamps in ([1, 40], [1, 8, 2], [11, 21]):
        with pytest.raises(ValueError):
            previous(stamps, np.array([10]), 30)
    samples = {k: Sample(30_000_000, (0, 0)) for k in IDS}
    samples[STATUS] = Sample(30_000_000, (2, 0, 1, 0))
    samples[GRIP] = Sample(30_000_000, decode(GRIP, bytes.fromhex("00018B5000034000")))
    validate(samples, 30_000_000)
    with pytest.raises(ValueError):
        validate(samples, 70_000_000)
    samples[J34] = Sample(10_000_000, (0,0))
    with pytest.raises(ValueError):
        validate(samples, 30_000_000)


def test_mask_binding():
    config = synthetic_config()
    optical = config["camera"]
    with pytest.raises(ValueError):
        Mask(config)
    with pytest.raises(ValueError):
        Mask(config, dict(optical, serial="wrong"), simulated=True)


@pytest.mark.parametrize("quality", [90, 80, None])
def test_full_episode(tmp_path, quality):
    raw, training = demo(tmp_path, frames=10, jpeg_quality=quality)
    assert training.name == "episode_0.hdf5"
    with h5py.File(raw, "r") as r, h5py.File(training, "r") as f:
        assert set(r) == {"robot", "time_ns", "feedback", "alignment", *CAMERAS}
        assert r["robot"].dtype.names == FIELDS and len(FIELDS) == 24
        row = r["robot"][0]
        assert [row[k] for k in ("xy_ns","zrx_ns","ryrz_ns")] == [EPOCH+10000, EPOCH+20000, EPOCH+30000]
        np.testing.assert_allclose([row[k] for k in FIELDS[:9] if not k.endswith("_ns")],
                                   [.18, -.005, .27, -np.pi/6, 0., np.pi/2])
        assert row["raw_gap_m"] == pytest.approx(.031)
        widths = r["robot"]["raw_gap_m"]
        np.testing.assert_array_equal(r["robot"]["gap_m"], widths)
        assert f.attrs["sim"] and f.attrs["fps"] == 30
        assert json.loads(f.attrs["parameters"])["action_source"] == "next_measured_qpos"
        n = len(f["time_ns"])
        assert len(r["robot"]) == n+1
        assert f["time_ns"].dtype == "int64"
        np.testing.assert_array_equal(f["time_ns"][:], ticks(EPOCH+2000000, n))
        q, vel, a = (f[key][:] for key in ("observations/qpos","observations/qvel","action"))
        assert all(values.shape == (n,7) and values.dtype == "float32" for values in (q,vel,a))
        np.testing.assert_array_equal(q[:, 6], widths[:-1].astype("f4"))
        np.testing.assert_array_equal(a[:, 6], widths[1:].astype("f4"))
        np.testing.assert_array_equal(a[:-1], q[1:])
        np.testing.assert_array_equal(a[-1], np.float32([r["robot"][-1][k] for k in (*FIELDS[9:15], "gap_m")]))
        np.testing.assert_array_equal(vel, np.diff(q, axis=0, prepend=q[:1])*30)
        assert not np.array_equal(r[TOP]["mask"][0], r[TOP]["mask"][-1])
        assert set(f["observations/images"]) == set(CAMERAS)
        for key in CAMERAS:
            ds = f["observations/images"][key]
            assert ds.shape == (n,240,320,3) and ds.dtype == "uint8"
            assert ds.compression == "lzf" and ds.chunks == (1,240,320,3)
            assert ("mask" in r[key]) == (key == TOP)
            for j, stamp in enumerate(f["time_ns"][:]):
                idx = np.flatnonzero(r[key]["time_ns"][:] <= stamp)[-1]
                rgb = read_rgb(r[key], idx)
                assert np.min(rgb) > 0
                if key == TOP:
                    rgb[r[key]["mask"][idx] != 0] = 0
                np.testing.assert_array_equal(ds[j], cv2.resize(rgb, (320,240), interpolation=cv2.INTER_AREA))
    with pytest.raises(FileExistsError):
        export(raw, training)
    with h5py.File(training, "r") as f:
        assert len(f["action"]) == n


@pytest.mark.parametrize("old_fields", [{}, {"closed_m": .0015}])
def test_controller_width_ignores_legacy_offset(tmp_path, old_fields):
    config = synthetic_config()
    del config["closed_m"]
    config.update(old_fields)
    path = tmp_path/"calibration.json"
    path.write_text(json.dumps(config))
    assert load_config(path)["closed_m"] == 0.0
    assert json.loads(path.read_text()) == config

    # Direct callers of Take may also supply an unmodified legacy configuration.
    take = Take(tmp_path/"new", config, simulated=True)
    try:
        simulate(take, 5)
        take.history[GRIP][0] = Sample(take.history[GRIP][0].stamp, (-.0002, 128, 0, -.15))
    finally:
        raw = take.finish("success")
    with h5py.File(raw, "r") as f:
        assert json.loads(f.attrs["calibration"])["closed_m"] == 0.0
        assert f["robot"][0]["gap_m"] == -.0002
        np.testing.assert_array_equal(f["robot"]["gap_m"], f["robot"]["raw_gap_m"])
    assert json.loads(path.read_text()) == config


def test_reexport_uses_historical_width(tmp_path):
    raw, _ = demo(tmp_path, frames=5)
    with h5py.File(raw, "r+") as f:
        rows = f["robot"][:]
        rows["gap_m"] = rows["raw_gap_m"] - .001
        f["robot"][:] = rows
        f.attrs["calibration"] = json.dumps(dict(synthetic_config(), closed_m=.001))
    training = export(raw, tmp_path/"legacy.hdf5")
    with h5py.File(training, "r") as f:
        assert json.loads(f.attrs["parameters"])["calibration"]["closed_m"] == .001
        np.testing.assert_array_equal(f["observations/qpos"][:, 6], rows["gap_m"][:-1].astype("f4"))
        np.testing.assert_array_equal(f["action"][:, 6], rows["gap_m"][1:].astype("f4"))


@pytest.mark.parametrize("outcome", ["failure", "interrupted"])
def test_only_success_is_exportable(tmp_path, outcome):
    take = Take(tmp_path/"test", synthetic_config(), simulated=True)
    try:
        simulate(take, 6)
    finally:
        raw = take.finish(outcome)
    with pytest.raises(ValueError):
        export(raw, tmp_path/"episode_0.hdf5")
    assert not list(tmp_path.glob("*.hdf5"))


def test_drop_stops_without_crossing_gap(tmp_path):
    take = Take(tmp_path/"test", synthetic_config(), simulated=True)
    try:
        simulate(take, 5)
        with pytest.raises(ValueError):
            take.feedback(J12, Sample(1_000_000_000, (.1, .2)))
        with pytest.raises(ValueError):
            take.frame(TOP, 1_000_000_000, 100, None)
    finally:
        raw = take.finish("interrupted")
    with h5py.File(raw, "r") as f:
        assert f.attrs["outcome"] == "interrupted"


def test_record_controls_with_fake_rig(tmp_path, monkeypatch, click):
    config = synthetic_config()
    config["sim"] = False
    frame = np.full((480,640,3), 100, np.uint8)
    rig = live.Rig()
    rig.mask = Mask(config)
    rig.frames = {k: live.Frame(0,1,frame,(0.,)*6,None) for k in CAMERAS}
    rig.latest = {GRIP: Sample(0, (.031, 0, 0, -.37))}
    monkeypatch.setattr(rig, "_ready", lambda: None)

    def drive(ui):
        ui.timer.stop()
        ui.show()
        ui.refresh()
        assert "-0.370 N" in ui.summary.text()
        assert ui.quality.currentData() == 90 and ui.immediate.isChecked()
        for outcome, choice, immediate in [("s", 0, True), ("f", 1, True),
                                           ("i", 2, True), ("s", 1, False)]:
            ui.quality.setCurrentIndex(choice)
            ui.immediate.setChecked(immediate)
            assert ui.actions["s"].text() == ("成功并导出" if immediate else "标记成功")
            assert not ui.actions["s"].isEnabled()
            click(ui, "r")
            assert not ui.quality.isEnabled() and not ui.immediate.isEnabled()
            assert rig.take.jpeg_quality == (90, 80, None)[choice]
            assert rig.take.reserve_training == immediate
            simulate(rig.take, 6)
            click(ui, "r")
            assert not ui.actions["r"].isEnabled() and rig.take is None
            assert not ui.quality.isEnabled() and not ui.immediate.isEnabled()
            click(ui, outcome)
            if ui.job is not None:
                ui.job.result(timeout=5)
                ui.refresh()
            assert ui.error is None and ui.actions["r"].isEnabled()
            assert ui.quality.isEnabled() and ui.immediate.isEnabled()
            assert "MB" in ui.info.text()
        ui.reject()

    monkeypatch.setattr(desktop.Recording, "exec_", drive)
    ui = desktop.Recording(rig, config, tmp_path)
    ui.run()
    files = list(tmp_path.glob("raw/*/raw.h5"))
    assert len(files) == 4
    outcomes = set()
    for path in files:
        with h5py.File(path, "r") as f:
            outcomes.add(f.attrs["outcome"])
    assert outcomes == {"success", "failure", "interrupted"}
    with h5py.File(tmp_path/"training/episode_0.hdf5", "r") as f:
        assert not f.attrs["sim"]
    assert not (tmp_path/"training/episode_1.hdf5").exists()


def test_autonomous_input_matches_export(tmp_path):
    from piperx_capture.episode import model_views, model_rgb
    raw, training = demo(tmp_path, frames=6)
    with h5py.File(raw, "r") as r, h5py.File(training, "r") as f:
        config = json.loads(r.attrs["calibration"])
        assert config["mask_method"] == SPLIT and config == json.loads(f.attrs["parameters"])["calibration"]
        mask = Mask(config, simulated=True)
        rgb = {k: read_rgb(r[k], 0) for k in CAMERAS}
        q = [r["robot"][0][name] for name in FIELDS[9:15]]
        np.testing.assert_array_equal(mask.stencil(q), r[TOP]["mask"][0])
        views = model_views(rgb, q, mask)
        assert rgb[TOP].min() > 0
        for k in CAMERAS:
            np.testing.assert_array_equal(views[k], f["observations/images"][k][0])
        with pytest.raises(ValueError):
            model_rgb(CAMERAS[1], rgb[CAMERAS[1]], mask.stencil(q))


def test_low_disk_rejects_take(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    take = Take(tmp_path/"test", synthetic_config(), simulated=True)
    try:
        simulate(take, 4)
    except OSError:
        pass
    with pytest.raises(OSError, match="磁盘空间不足"):
        take.finish("success")
    with h5py.File(take.path, "r") as f:
        assert f.attrs["outcome"] == "interrupted"
