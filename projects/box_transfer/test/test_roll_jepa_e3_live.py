"""Synthetic E3 historical replay diagnostics, with no recordings or hardware."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for folder in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(folder))

from roll_jepa.e3 import live


def synthetic(task):
    n = live.fixed.RECORDS[task][1]
    xyz, chunks = np.zeros((n, 3)), np.zeros((n, 16, 7))
    chunks[:, :, 6] = .09
    return xyz, chunks


def set_target(chunks, tick, mm):
    for lag in range(16):
        chunks[tick-lag, lag, 1] = .001 * mm


def test_positive_part_uses_full_window_and_tracks_first_step_and_sustained_stop():
    xyz, chunks = synthetic("place")
    chunks[:, :, 1] = -.002
    for t in (1092, 1097, 1127):
        set_target(chunks, t, 3.5)
    result, rows = live.diagnose("place", "E3-A", xyz, chunks)
    w = result["near_goal"]
    assert w["ensemble_positive_mean_mm"] == pytest.approx(.2)
    assert w["ensemble_mean_mm"] < 0
    assert w["first_positive"] == w["ensemble_positive"] == 2
    assert result["first_five_nonpositive"] == 1098
    sample = dict(zip(live.FIELDS, rows[1092]))
    assert len(rows[1092]) == len(live.FIELDS)
    assert sample["first_y_mm"] == pytest.approx(3.5)
    assert sample["last_y_mm"] == pytest.approx(-2)


def test_reach_requires_three_in_window_and_returns_absolute_tick():
    xyz, chunks = synthetic("pick")
    for t in (1632, 1633, 1634, 2053, 2054):
        set_target(chunks, t, 2)
    result, _ = live.diagnose("pick", "E2", xyz, chunks)
    assert result["stalled"]["ensemble_over_1mm"] == 4
    assert result["stalled"]["first_three_over_1mm"] is None
    set_target(chunks, 2055, 2)
    result, _ = live.diagnose("pick", "E2", xyz, chunks)
    assert result["stalled"]["first_three_over_1mm"] == 2053
    assert result["stalled"]["width_under_70mm"] == 0


def test_reference_requires_old_metrics_and_each_tick_including_outside_window():
    xyz, chunks = synthetic("place")
    archived = live.fixed.diagnose("place", xyz, chunks)
    rows = [row[2:] for row in live.prior.trace_rows("place", "E2", xyz, chunks)]
    live.diagnose("place", "E2", xyz, chunks, (archived, rows))
    with pytest.raises(ValueError, match="event"):
        live.diagnose("place", "E2", xyz, chunks, (dict(archived, first_five_nonpositive=None), rows))
    chunks[0, 0, 2] = .001
    with pytest.raises(ValueError, match="per-tick"):
        live.diagnose("place", "E2", xyz, chunks, (archived, rows))


def test_missing_signal_remains_null_in_json_and_visible_in_both_tables():
    data = {}
    for task in ("place", "pick"):
        xyz, chunks = synthetic(task)
        if task == "place":
            chunks[:, :, 1] = .002
        diag, _ = live.diagnose(task, "E2", xyz, chunks)
        data[task] = dict.fromkeys(live.MODELS, diag)
    doc = live.markdown(json.loads(json.dumps(data, allow_nan=False)))
    for name in live.MODELS:
        assert doc.count(f"| {name} |") == 2
    assert doc.count("未检出") == 8
