"""Exercise stock-teach recording with in-memory CAN and two artificial image streams."""

from pathlib import Path
import math
import sys
import threading
import time
import h5py
import numpy as np
from can.interfaces.virtual import VirtualBus
from unittest.mock import patch
from align import finish
from record import Journal, new_session
from streams import Cameras
from station import profile
from clock_io import wall_ns
from test_station import packets
from passive import record


def test(folder):
    cfg = dict(profile("A"), closed_mm=-2.7)
    root = new_session(folder, "virtual_passive", cfg)
    end = threading.Event()
    errors = []

    def emit(peer):
        try:
            t0 = time.perf_counter()
            while not end.is_set():
                t = time.perf_counter() - t0
                u = min(1.0, max(0.0, (t - 0.4) / 3.2))
                width = round(50000 * (1 - math.cos(2 * math.pi * u))) - 2700
                for msg in packets(width, stamp=wall_ns() * 1e-9):
                    peer.send(msg)
                time.sleep(0.005)
        except Exception as e:
            errors.append(e)

    name = "PIPERX_IN_MEMORY_PASSIVE"
    with Cameras(root, cfg["serials"], simulate=True) as cam, Journal(root, cam) as log:
        with VirtualBus(name, preserve_timestamps=True) as peer, VirtualBus(name) as bus:
            worker = threading.Thread(target=emit, args=(peer,), daemon=True)
            t0 = time.perf_counter()
            events = [(0.1, "r"), (3.95, "q")]

            def key():
                return (
                    events.pop(0)[1] if events and time.perf_counter() - t0 > events[0][0] else ""
                )

            worker.start()
            try:
                with patch.object(
                    bus, "send", side_effect=AssertionError("unexpected write")
                ) as send:
                    record(bus, log, key, 5.0, cfg["closed_mm"])
                    send.assert_not_called()
            finally:
                end.set()
                worker.join(2)
            assert not worker.is_alive() and not errors and peer.recv(timeout=0.0) is None
    assert cam.ok and log.issue is None
    assert [e["reason"] for e in log.events] == ["quit"]
    out = finish(root)
    assert len(out) == 1 and out[0]["alignment"] == "PASS" and out[0]["not_robot_data"]
    with h5py.File(root / "episode_0001/aligned.h5", "r") as f:
        assert f.attrs["arm"] == "A" and f.attrs["tcp_z_m"] == 0.113
        assert set(f["mode"][:]) == {b"TEACH"}
        gap = f["observation.state"][:, -1]
        assert abs(gap.min()) < 1e-6 and abs(gap.max() - 0.100) < 0.0001
        raw = f["robot_feedback/gripper_raw_m"][:]
        corrected = f["robot_feedback/gripper_pos"][:]
        assert np.allclose(corrected - raw, 0.0027)
        print(
            "PASS receive only, zero writes. Synthetic zero -2.7 mm, corrected range",
            out[0]["gripper_range_mm"],
        )
    return root


if __name__ == "__main__":
    test(Path(sys.argv[1]))
