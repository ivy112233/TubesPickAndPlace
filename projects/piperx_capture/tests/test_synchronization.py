"""Exercise native feedback, camera timing and offline alignment without any hardware."""
import json
import struct
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from piperx_capture import live
from piperx_capture.demo import EPOCH, demo, simulate, synthetic_config
from piperx_capture.episode import Take, aligned_views, export
from piperx_capture.recorded_mask import paired_joints
from piperx_capture.signals import (CAMERAS, GRIP, IDS, J12, LEGACY_ROBOT, STATUS,
                                    TOP, WRIST, Sample, ticks, validate)
from piperx_capture.synchronization import VERSION, _phase


def test_native_feedback_to_frame_to_training(tmp_path):
    raw, training = demo(tmp_path, frames=7)
    with h5py.File(raw) as r, h5py.File(training) as f:
        assert r.attrs["sync_version"] == VERSION
        a, rows = r["alignment"], r["robot"][:]
        t = a["time_mono_ns"][:]
        np.testing.assert_array_equal(t + r.attrs["epoch_offset_ns"], r["time_ns"][:])
        assert tuple(json.loads(a.attrs["camera_order"])) == CAMERAS
        assert json.loads(a.attrs["feedback_order"]) == [f"0x{k:03X}" for k in IDS]
        for i, key in enumerate(IDS):
            stream = r[f"feedback/0x{key:03X}"][:]
            assert len(stream) == 28
            ix = a["feedback_index"][:, i]
            np.testing.assert_array_equal(ix, np.searchsorted(stream["ready_mono_ns"], t, "right")-1)
            np.testing.assert_array_equal(a["feedback_age_ns"][:, i], t-stream["rx_mono_ns"][ix])
            if key >= J12:
                field = ("j12_ns", "j34_ns", "j56_ns", "gripper_ns")[key-J12]
                np.testing.assert_array_equal(rows[field], EPOCH+stream["ready_mono_ns"][ix])
                np.testing.assert_array_equal(f["alignment"][field][:], rows[field][:-1])
            if key == GRIP:
                assert stream["force_n"][0] == pytest.approx(-.200)
                for name in ("force_n", "status", "mode"):
                    np.testing.assert_array_equal(rows["gripper_"+name], stream[name][ix])
                    np.testing.assert_allclose(f["observations/gripper_"+name][:], stream[name][ix[:-1]])
        for col, key in enumerate(CAMERAS):
            timing = r[key]["timing"][:]
            assert np.isnan(timing["device_ms"]).all()
            assert (timing["exposure_us"] == -1).all()
            paired = r[key]["robot"][:]
            np.testing.assert_allclose(paired["gripper_force_n"], -(.2+np.arange(7)*.001))
            assert (paired["gripper_ns"] <= timing["pair_mono_ns"]+EPOCH).all()
            ix = a["frame_index"][:, col]
            assert np.all(timing["ready_mono_ns"][ix] <= t)
            np.testing.assert_array_equal(a["frame_age_ns"][:, col], t-timing["rx_mono_ns"][ix])
        all_ages = np.column_stack((a["frame_age_ns"][:], a["feedback_age_ns"][:, 4:]))
        np.testing.assert_array_equal(a["vision_robot_span_ns"][:], np.ptp(all_ages, axis=1))
        np.testing.assert_array_equal(f["alignment/action_time_ns"][:], r["time_ns"][1:])
        np.testing.assert_array_equal(f["alignment/frame_index"][:], a["frame_index"][:-1])
        assert f["action"].shape == (len(rows)-1, 7)


def test_processing_delay_uses_last_ready_image_and_exact_mask_joints(tmp_path):
    take = Take(tmp_path/"take", synthetic_config(), simulated=True, epoch_offset=EPOCH)
    send = take.frame

    def delayed(key, stamp, number, *args, **kwargs):
        if key == TOP and number == 3:
            kwargs["ready_ns"] = stamp + 15_000_000
        if number == 7:
            # Publish all last frames together, so the last tick has no spare tail.
            kwargs["ready_ns"] = 202_000_000
        send(key, stamp, number, *args, **kwargs)

    take.frame = delayed
    try:
        simulate(take, 7)
    finally:
        path = take.finish("success")
    with h5py.File(path, "r+") as r:
        t = r["time_ns"][:]
        idx = dict(aligned_views(r, t))[TOP]
        assert r[TOP]["time_ns"][2] < t[2] and idx[2] == 1
        assert r["alignment/frame_reused"][2, 0] and idx[3] == 3
        assert len(t) == 7
        assert paired_joints(r)[2, 0] == r[TOP]["robot"][2]["joint1_rad"]
    out = export(path, tmp_path/"paired.hdf5")
    with h5py.File(out) as f:
        frames = f["observations/images"][TOP]
        np.testing.assert_array_equal(frames[1], frames[2])
    with h5py.File(path, "r+") as r:
        r["alignment/frame_index"][2, 0] = 2
    with pytest.raises(ValueError, match="时间索引"):
        export(path, tmp_path/"bad.hdf5")
    assert not (tmp_path/"bad.hdf5").exists()


def test_shift_within_overlap_reduces_age_and_repeats_without_future_samples():
    grid = ticks(10_000_000, 5)
    late = grid.copy()
    late[1:] += 3_000_000
    cams = [(a, a) for a in (grid-10_000_000, grid, late)]
    can = {k: grid for k in IDS}
    _, _, baseline, spread, _, combined = _phase(grid, 0, cams, can, can)
    shift, ix, ages, spans, _, improved = _phase(grid, 3_000_000, cams, can, can)
    assert shift == 3_000_000 and np.all(np.diff(ix, axis=0) == 1)
    assert np.all(ages >= 0) and ages.max(axis=1).mean() < baseline.max(axis=1).mean()
    assert spans.mean() < spread.mean() and improved.mean() <= combined.mean()


def test_legacy_reexport_without_inventing_force(tmp_path):
    raw, original = demo(tmp_path, frames=5)
    with h5py.File(raw, "r+") as r:
        old = np.empty(len(r["robot"]), dtype=LEGACY_ROBOT)
        for key in LEGACY_ROBOT.names:
            old[key] = r["robot"][key]
        for name in ("sync_version", "epoch_offset_ns"):
            del r.attrs[name]
        for name in ("robot", "alignment", "feedback"):
            del r[name]
        for key in CAMERAS:
            del r[key]["robot"], r[key]["timing"]
        r["robot"] = old
    with h5py.File(export(raw, tmp_path/"old.hdf5")) as f, h5py.File(original) as ref:
        assert "gripper_force_n" not in f["observations"] and "alignment" not in f
        for key in ("time_ns", "observations/qpos", "action"):
            np.testing.assert_array_equal(f[key][:], ref[key][:])


def test_interrupted_before_first_image_preserves_native_samples(tmp_path):
    take = Take(tmp_path/"take", synthetic_config(), simulated=True, epoch_offset=EPOCH)
    take.feedback(GRIP, Sample(123, (.034, 64, 0, -.25), 110))
    with h5py.File(take.finish("interrupted")) as r:
        assert "alignment" not in r and r.attrs["outcome"] == "interrupted"
        s = r["feedback/0x2A8"][0]
        assert (s["rx_mono_ns"], s["ready_mono_ns"], s["force_n"]) == (110, 123, -.25)


def test_host_timing_and_device_metadata(monkeypatch):
    rig = live.Rig()
    packet = struct.pack("=IB3x8s", GRIP, 8, struct.pack(">ihBB", 55000, -285, 64, 0))

    def recv(size):
        rig.stop.set()
        return packet

    times = iter([100, 120, 130, 150, 200])
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic_ns=lambda: next(times)))
    rig.listen(SimpleNamespace(recv=recv))
    rig.stop.clear()
    assert rig.latest[GRIP].received == 100 and rig.latest[GRIP].stamp == 120
    rig.latest.update({k: Sample(90, (0., 0.)) for k in IDS if k != GRIP})
    rig.latest[STATUS] = Sample(90, (2, 0, 1, 0))
    metadata = SimpleNamespace(sensor_timestamp=1, actual_exposure=2)
    monkeypatch.setitem(sys.modules, "pyrealsense2", SimpleNamespace(frame_metadata_value=metadata))
    frame = SimpleNamespace(get_timestamp=lambda: 120.25,
                            get_frame_timestamp_domain=lambda: "timestamp_domain.hardware_clock",
                            get_frame_metadata={1: 120020, 2: 4500}.__getitem__,
                            supports_frame_metadata=lambda x: True,
                            get_frame_number=lambda: 23, get_data=lambda: np.zeros((2, 2, 3)))
    result = {}

    def save(key, rx, number, *args, **kwargs):
        rig.stop.set()
        result.update(rx=rx, number=number, **kwargs)

    rig.take = SimpleNamespace(frame=save)
    rig.camera(WRIST, SimpleNamespace(wait_for_frames=lambda ms: SimpleNamespace(get_color_frame=lambda: frame)))
    assert result["device"] == (120.25, b"hardware_clock", 120020, 4500)
    assert (result["rx"], result["pair_ns"], result["ready_ns"]) == (130, 150, 200)
    assert result["paired"][GRIP].values[3] == pytest.approx(-.285)
    stamp, *other = live.device_timing(object(), metadata)
    assert np.isnan(stamp) and other == [b"unknown", -1, -1]
    rig.latest[J12] = Sample(100, (0., 0.), -40_000_000)
    with pytest.raises(ValueError, match="过期"):
        validate(rig.latest, 150)
