"""Synthetic E4 replay inputs, visibility masks and diagnostics. No device access."""
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("torch")
pytest.importorskip("torchvision")
cv2 = pytest.importorskip("cv2")
PROJECT = Path(__file__).resolve().parents[1]
for folder in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(folder))

from roll_jepa.e4 import live
from roll_jepa.e4.features import mark

PROMPT = (116, 160, 214, 253)


def test_png_tracking_preserves_bgr_and_tick_order_and_rejects_incomplete_input(tmp_path):
    db = tmp_path / "test.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE ticks(tick INTEGER, d455_png BLOB)")
        for tick in (1, 0):
            image = np.full((480, 640, 3), 255, np.uint8)
            if tick == 0:
                image[160:253, 227:325] = (0, 0, 255)
            ok, png = cv2.imencode(".png", mark(image, PROMPT))
            assert ok
            conn.execute("INSERT INTO ticks VALUES (?,?)", (tick, png.tobytes()))
    conn.close()
    tracks = live.track_pngs(db, 2, live.Tracker("place", PROMPT))
    assert tracks.dtype == np.float32
    np.testing.assert_array_equal(tracks[:, :4], [[227, 160, 325, 253]] * 2)
    assert tracks[0, 4] > 0 and tracks[1, 4] == 0 and tracks[1, 5] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        live.track_pngs(db, 3, live.Tracker("place", PROMPT))
    with pytest.raises(ValueError, match="Unexpected"):
        live.track_pngs(db, 1, live.Tracker("place", PROMPT))


def test_place_coverage_excludes_held_coordinates_and_speed_needs_five_visible_frames():
    n = live.fixed.RECORDS["place"][1]
    tracks = np.zeros((n, 6), np.float32)
    tracks[1092:1102, :4] = PROMPT
    for t, dx in enumerate([5, 4, 3, 2, 1, 0, 0, 0, 0, -2], 1092):
        tracks[t, [0, 2]] += dx
    tracks[1092:1098, 4] = .75
    tracks[1098:1101, 5] = [1, 2, 3]
    tracks[1101, 4] = 1
    geo = live.geometry("place", PROMPT, tracks)
    stats, rows = live.box_report("place", geo, n)
    w = stats["near_goal"]
    assert w["valid_frames"] == 7 and w["coverage"] == pytest.approx(7 / 35)
    assert (w["first_valid_tick"], w["last_valid_tick"], w["max_age"]) == (1092, 1101, 3)
    assert (w["first_remaining_px"], w["last_remaining_px"]) == (5, -2)
    assert w["mean_remaining_px"] == pytest.approx(13 / 7)
    assert w["speed_frames"] == 2 and w["mean_speed_px_tick"] == 1
    assert len(rows) == n and len(rows[0]) == len(live.BOX_FIELDS)
    old = dict(zip(live.BOX_FIELDS, rows[1099]))
    assert old["tick"] == 1099 and old["current_x0"] == 116 and old["age"] == 2
    assert old["valid"] == old["speed_valid"] == old["remaining"] == old["speed"] == 0
    assert dict(zip(live.BOX_FIELDS, rows[1101]))["speed_valid"] == 0


def test_pick_has_its_own_stop_edge_and_causal_speed_across_window_boundary():
    n = live.fixed.RECORDS["pick"][1]
    tracks = np.zeros((n, 6), np.float32)
    tracks[716:721, :4] = [185, 160, 287, 253]
    tracks[716:721, 2] += np.arange(5)
    tracks[716:721, 4] = 1
    stats, rows = live.box_report("pick", live.geometry("pick", PROMPT, tracks), n)
    w = stats["push_out"]
    assert w["speed_frames"] == w["valid_frames"] == 1
    assert w["first_remaining_px"] == w["mean_speed_px_tick"] == 1
    row = dict(zip(live.BOX_FIELDS, rows[720]))
    assert row["target_x1"] == 292 and row["current_x1"] == 291 and row["speed_valid"]
    assert stats["stalled"]["coverage"] == 0
    assert stats["stalled"]["mean_remaining_px"] is None
    assert stats["stalled"]["mean_speed_px_tick"] is None


def test_missing_box_windows_and_actions_remain_distinct_in_summary():
    report = {}
    for task, (_, n) in live.fixed.RECORDS.items():
        chunks = np.zeros((n, 16, 7))
        if task == "place":
            chunks[:, :, 1] = .002
        diag, _ = live.previous.diagnose(task, "E2", np.zeros((n, 3)), chunks)
        report[task] = dict.fromkeys(live.MODELS, diag)
        geo = live.geometry(task, PROMPT, np.zeros((n, 6)))
        report[task]["boxes"], _ = live.box_report(task, geo, n)
    doc = live.markdown(json.loads(json.dumps(report, allow_nan=False)))
    for name in live.MODELS:
        assert doc.count(f"| {name} |") == 2
    assert doc.count("未检出") == 8
    assert "缺测" in doc and "[逐拍框与可用性](boxes.csv)" in doc
