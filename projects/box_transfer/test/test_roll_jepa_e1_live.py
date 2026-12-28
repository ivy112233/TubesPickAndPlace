"""Fixed-feedback diagnostics use synthetic arrays, no camera or controller."""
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

from roll_jepa.e1_live import aligned_targets, check_baseline, diagnose


def test_cpu_replay_allows_relative_tolerance_for_rotation_only():
    xyz = np.zeros((20, 3))
    logged = np.full((20, 16, 7), .1)
    targets = aligned_targets(xyz, logged)
    pred = logged.copy()
    pred[3, 10, 5] += .00012
    assert check_baseline(xyz, pred, logged, targets)["angle_ticks_above_absolute_only"] == [3]
    pred[3, 10, 2] += .00012
    with pytest.raises(ValueError, match="CPU trace parity"):
        check_baseline(xyz, pred, logged, targets)
    targets[8, 3] += .00012
    with pytest.raises(ValueError, match="CPU trace parity"):
        check_baseline(xyz, logged, logged, targets)


def test_temporal_ensemble_uses_each_origin_and_never_future_feedback():
    xyz = np.zeros((40, 3))
    xyz[:, 1] = np.arange(40) * .001
    chunks = np.zeros((40, 16, 7))
    chunks[:, :, 1] = np.arange(16)*.002
    chunks[21:] = 999.
    aligned = aligned_targets(xyz, chunks)
    for tick in (0, 4, 20):
        age = np.arange(min(16, tick + 1))[::-1]
        assert aligned[tick, 1] == pytest.approx(
            np.average(tick*.001+age*.001, weights=np.exp(-.01*np.arange(len(age)))))


def test_place_stable_reversal_window_and_single_frame_glitch():
    chunks = np.zeros((1229, 16, 7))
    aligned = np.full(1250, .002)
    aligned[1100] = 0
    aligned[1163:1168] = -.002
    chunks[:, :, 1] = aligned[np.arange(1229)[:, None] + np.arange(16)]
    xyz = np.zeros((1229, 3))
    result = diagnose("place", xyz, chunks)
    assert result["near_goal"]["ensemble_positive"] == 34
    assert result["near_goal"]["first_positive"] == 34
    assert result["first_five_nonpositive"] == 1163
    aligned[1163] = .002
    chunks[:, :, 1] = aligned[np.arange(1229)[:, None] + np.arange(16)]
    assert diagnose("place", xyz, chunks)["first_five_nonpositive"] is None


def test_pick_uses_distinct_axes_and_counts_only_stall_ticks():
    chunks = np.zeros((2056, 16, 7))
    chunks[:, :, 1] = .002
    chunks[:, :, 2] = -.003
    chunks[:, :, 6] = .09
    result = diagnose("pick", np.zeros((2056, 3)), chunks)
    assert result["push_out"]["ensemble_positive"] == 0
    assert result["push_out"]["ensemble_mean_mm"] == pytest.approx(-3.)
    assert result["stalled"]["ensemble_over_1mm"] == 423
    assert result["stalled"]["width_under_70mm"] == 0
