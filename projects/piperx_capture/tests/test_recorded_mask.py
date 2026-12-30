"""An explicit D455 annotation must follow its source take through review and export."""
import hashlib
import json

import h5py
import numpy as np
import pytest

from piperx_capture import episode, panel
from piperx_capture.demo import demo
from piperx_capture.mask import Mask
from piperx_capture.recorded_mask import RecordedMasks, paired_joints, source_id
from piperx_capture.signals import CAMERAS, TOP


def test_relabel_preserves_raw_and_export_contract(tmp_path):
    path, original = demo(tmp_path, frames=12)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    samples = [dict(index=i, palm_px=[[x,175], [x+44,175], [x+48,245], [x,245]],
                    entry_px=[90, 175]) for x, i in zip((185, 295, 410), (0, 5, 11))]
    labels = dict(samples=samples, entry_edge="right", forearm_margin_px=6)
    sidecar = path.with_suffix(".d455.json")
    with h5py.File(path, "r") as raw:
        assert RecordedMasks(raw).geometry is None
        sidecar.write_text(json.dumps(dict(format="piperx_d455_relabel_v1",
                                          source_id=source_id(raw), labels=labels)))
        revised = RecordedMasks(raw)
        assert revised.geometry and revised.config["forearm_margin_px"] == 6
        grid = dict(episode.aligned_views(raw, raw["time_ns"][:]))
        i = 5
        j = grid[TOP][i]
        assert not np.array_equal(revised[j], raw[TOP]["mask"][j])
        expected = panel.mosaic({k: episode.read_rgb(raw[k], grid[k][i]) for k in CAMERAS},
                                revised[j], "test")
        np.testing.assert_array_equal(panel.view(raw, grid, i)[390:], expected[390:])
        new = episode.export(path, tmp_path/"revised.hdf5")
        with h5py.File(original, "r") as old, h5py.File(new, "r") as output:
            params = json.loads(output.attrs["parameters"])
            assert params["calibration"] == revised.config
            assert params["mask_source"] == "d455_relabel_frame_v2"
            mask = Mask(params["calibration"], simulated=True)
            rows = paired_joints(raw)
            for k in ("time_ns", "observations/qpos", "observations/qvel", "action",
                      *(f"observations/images/{cam}" for cam in CAMERAS if cam != TOP)):
                np.testing.assert_array_equal(old[k][:], output[k][:])
            for n, idx in enumerate(grid[TOP][:-1]):
                rgb = episode.read_rgb(raw[TOP], idx)
                target = episode.model_rgb(TOP, rgb, mask.stencil(rows[idx]))
                np.testing.assert_array_equal(output[f"observations/images/{TOP}"][n], target)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with h5py.File(path, "r+") as raw:
        raw[TOP]["frame_number"][0] += 1
    with pytest.raises(ValueError, match="不匹配"):
        episode.export(path, tmp_path/"wrong.hdf5")
    assert not (tmp_path/"wrong.hdf5").exists()
    sidecar.unlink()
    with h5py.File(path, "r") as raw:
        np.testing.assert_array_equal(RecordedMasks(raw)[0], raw[TOP]["mask"][0])


def test_camera_time_pairing(tmp_path):
    path, _ = demo(tmp_path, frames=6)
    with h5py.File(path, "r+") as f:
        del f.attrs["sync_version"]  # Legacy-only nearest-grid fallback.
        t = f["time_ns"][:]
        f[TOP]["time_ns"][:] = [t[0]-10, t[0]+50, t[2]-300, t[3], t[3]+5, t[4]+5]
        q = paired_joints(f)
        np.testing.assert_array_equal(q[:,0], f["robot"][:]["joint1_rad"][[0,0,2,3,3,4]])
        f[TOP]["time_ns"][0] -= 100_000_000
        with pytest.raises(ValueError, match="间隔超过"):
            paired_joints(f)
