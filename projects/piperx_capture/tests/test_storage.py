"""Offline checks for encoded raw frames, delayed export and old recordings."""
import cv2
import h5py
import numpy as np
import pytest

from piperx_capture import panel
from piperx_capture.demo import EPOCH, demo, simulate, synthetic_config
from piperx_capture.episode import Take, export, export_session, next_path, read_rgb
from piperx_capture.signals import CAMERAS, TOP


def test_default_storage_and_legacy_review(tmp_path):
    compressed, train = demo(tmp_path/"compressed", frames=8)
    lossless, _ = demo(tmp_path/"lossless", frames=8, jpeg_quality=None)
    with h5py.File(lossless, "r+") as old:
        assert old.attrs["rgb_codec"] == "rgb8_lzf"
        del old.attrs["rgb_codec"]  # Existing raw files have no codec metadata.
    with h5py.File(compressed, "r") as new, h5py.File(lossless, "r") as old:
        assert new.attrs["rgb_codec"] == "jpeg" and new.attrs["jpeg_quality"] == 90
        for name in ("robot", "time_ns", f"{TOP}/mask"):
            np.testing.assert_array_equal(new[name][:], old[name][:])
        for key in CAMERAS:
            assert "rgb" in old[key] and "rgb" not in new[key]
            assert len(new[key]["rgb_jpeg"]) == 8
            for name in ("time_ns", "frame_number"):
                np.testing.assert_array_equal(new[key][name][:], old[key][name][:])
            for i in (7, 2, 0):
                rgb = read_rgb(new[key], i)
                # An independent RGB reference catches channel swaps and ordering errors.
                assert cv2.PSNR(rgb, old[key]["rgb"][i]) > 30
    for path in (compressed, lossless):
        preview = path.parent/"preview.jpg"
        panel.review(path, preview)
        assert cv2.imread(str(preview)).shape == (750, 960, 3)
        copy = export(path, path.parent/"copy.hdf5")
        with h5py.File(copy, "r") as a, h5py.File(train, "r") as b:
            for name in ("time_ns", "action", "observations/qpos", "observations/qvel"):
                np.testing.assert_array_equal(a[name][:], b[name][:])


def test_batch_skips_unsuccessful_and_previously_exported(tmp_path):
    session = tmp_path/"record_1"
    for outcome, quality in [("success", 80), ("failure", 90), ("interrupted", 80), ("success", None)]:
        take = Take(next_path(session, "raw"), synthetic_config(), simulated=True,
                    epoch_offset=EPOCH, jpeg_quality=quality, reserve_training=False)
        simulate(take, 6)
        take.finish(outcome)
    external = tmp_path/"other"
    paths = list(export_session(session, external))
    assert [p.name for p in paths] == ["episode_0.hdf5", "episode_1.hdf5"]
    for i, path in zip((0, 3), paths):
        with h5py.File(path, "r") as f:
            assert f.attrs["source_episode"] == f"record_1_take_{i:04d}"
    assert list(export_session(session, external)) == []
    assert not (session/"training").exists()


def test_incomplete_jpeg_cannot_publish_a_training_file(tmp_path):
    path, _ = demo(tmp_path, frames=6)
    with h5py.File(path, "r+") as f:
        ds = f[TOP]["rgb_jpeg"]
        ds[0] = ds[0][:-8]
    with pytest.raises(ValueError, match="JPEG"):
        export(path, tmp_path/"invalid.hdf5")
    assert not (tmp_path/"invalid.hdf5").exists() and not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("value", [True, -1, 0, 101, 85.5])
def test_invalid_quality_does_not_create_folder(tmp_path, value):
    with pytest.raises(ValueError, match="JPEG"):
        Take(tmp_path/"take", synthetic_config(), simulated=True, jpeg_quality=value)
    assert not (tmp_path/"take").exists()


def test_encoder_failure_cannot_mark_success(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    take = Take(tmp_path/"take", synthetic_config(), simulated=True)
    try:
        simulate(take, 5)
    except OSError:
        pass
    with pytest.raises(OSError, match="JPEG"):
        take.finish("success")
    with h5py.File(take.path, "r") as f:
        assert f.attrs["outcome"] == "interrupted"


def test_deferred_export_low_disk_preserves_raw(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace
    raw, _ = demo(tmp_path/"session", frames=6)
    dest = tmp_path/"external"
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
        with pytest.raises(OSError, match="磁盘空间不足"):
            list(export_session(tmp_path/"session", dest))
    assert raw.is_file() and not list(dest.iterdir())
    assert list(export_session(tmp_path/"session", dest)) == [dest/"episode_0.hdf5"]
