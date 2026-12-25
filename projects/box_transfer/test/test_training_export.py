import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from export_placements import at, stream


def test_alignment_uses_only_past_real_frames_and_persists_targets(tmp_path):
    path = tmp_path / "frames.csv"
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerows([("video_index", "source_stamp_ns", "is_fill"), (0, 100, 0),
                          (1, 100, 1), (2, 135, 0), (3, 171, 0)])
    frames = stream(path, ("video_index",), real_only=True)
    np.testing.assert_array_equal(at(frames, [110, 134, 135, 160]).ravel(), [0, 0, 2, 2])
    with pytest.raises(ValueError, match="causal"):
        at(frames, [99])


def test_audit_rejects_single_unmarked_frame_in_middle_of_episode(tmp_path):
    h5py = pytest.importorskip("h5py")
    import cv2
    from audit_placements import audit_export

    path = tmp_path / "episode_0.hdf5"
    bbox = [20, 30, 220, 190]
    record = dict(source="recording", goal_xyxy=bbox, source_size=[640, 480])
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(image, (20, 30), (219, 189), (0, 255, 0), 3)
    marked = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    with h5py.File(path, "w") as f:
        f.attrs.update(source_episode="recording", goal_bbox_xyxy_px=bbox)
        f["time_ns"] = [0, 1, 2]
        for key in ("action", "observations/qpos", "observations/qvel"):
            f[key] = np.zeros((3, 7))
        f["observations/images/global_d455"] = np.stack([marked] * 3)
        f["observations/images/wrist_d435_1"] = np.zeros((3, 240, 320, 3), dtype=np.uint8)
    audit_export(path, record)
    assert record["marked_training_frames"] == 3
    with h5py.File(path, "r+") as f:
        f["observations/images/global_d455"][1] = 0
    with pytest.raises(ValueError, match="Missing green outline"):
        audit_export(path, record)
