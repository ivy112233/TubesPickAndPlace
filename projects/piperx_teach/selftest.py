"""No CAN, no USB. Assemble, align, decode and validate a synthetic episode."""

import tempfile
from pathlib import Path
import io
from PIL import Image
from synthetic import demo
from align import h5py, np


def check(parent):
    root = demo(parent)
    with h5py.File(root / "episode_0001" / "aligned.h5", "r") as h:
        assert h.attrs["source"] == "synthetic"
        assert h["observation.state"].shape == (80, 7)
        assert (
            abs(h["observation.state"][:, 6].max() - 0.1) < 0.00005
            and h["observation.state"][:, 6].min() < 0.0001
        )
        assert np.array_equal(h["action"][:-1], h["observation.state"][1:])
        assert np.max(np.abs(h["sync/skew_ns"][:])) < 7_000_000
        assert set(h["mode"][:]) == {b"HOLD", b"DRAG"}
        for name in ["wrist", "global"]:
            im = Image.open(io.BytesIO(h["observation.images.camera_" + name][10].tobytes()))
            im.load()
            assert im.size == (640, 480)
    print(
        "PASS synthetic episode. 80 synchronized pairs, RGB decode, full aperture, action alignment checked."
    )
    return root


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as parent:
        check(parent)
