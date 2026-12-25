"""Full offline loop with actual SDK parser, in-process VirtualBus, 2 synthetic camera processes."""

from pathlib import Path
import tempfile
import h5py
import numpy as np
from streams import Cameras
from record import Journal, new_session
from align import finish
from configuration import DRAFT_SOURCES
from station import profile
from virtual_check import check


def test(folder):
    cfg = dict(profile("B"), revision="R4", measured=False, sources=DRAFT_SOURCES,
               mass_g=138.97, camera_g=117.97, camera_mm=[63, 26, 38], closed_mm=0.0)
    root = new_session(folder, "virtual", cfg)
    with Cameras(root, cfg["serials"], simulate=True) as cam:
        with Journal(root, cam) as log:
            check("v189", False, log, software="S-V1.9-0", installation=cfg)
    assert cam.ok and log.issue is None
    out = finish(root)
    assert len(out) == 2
    for j, item in enumerate(out, 1):
        assert item["alignment"] == "PASS" and item["samples"] >= 112
        with h5py.File(root / f"episode_{j:04d}" / "aligned.h5", "r") as f:
            assert f.attrs["source"] == "virtual" and f.attrs["tcp_z_m"] == 0.1325
            gap = f["observation.state"][:, -1]
            assert gap.min() == 0 and abs(gap.max() - 0.10) < 0.0001
            assert set(f["mode"][:]) == {b"DRAG", b"HOLD"}
            assert np.ptp(f["observation.state"][:, 0]) > 0.14
            print(
                "episode",
                j,
                "gap extrema m",
                gap.min(),
                gap.max(),
                "modes",
                sorted(set(f["mode"][:])),
            )
    print("PASS virtual CAN + two child RGB simulators + record start/end + final export.")
    return root


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test(d)
