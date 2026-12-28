"""Stage and timing contracts. No hardware or training caches required."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for directory in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(directory))

from roll_jepa.e2 import events as e


def test_command_grid_and_last_push(tmp_path):
    path = tmp_path / "stages.csv"
    path.write_text("stage,source_stamp_ns\nopen,201\npush,840\nclear,1500\n")
    clock = e.place_clock(path, np.arange(200)*10)
    assert e.event_ticks("place", clock) == {"release": 20, "contact_to_push": 83, "push_end": 148}
    pick = dict(push_out=83, push_clear=149, grasp=233, close_on_box=415)
    assert e.event_ticks("pick", pick) == {"contact_to_push": 83, "push_end": 148,
                                           "reach": 233, "close": 415}
    with pytest.raises(ValueError, match="Ambiguous"):
        e.place_clock(path, np.zeros(200))


def test_symmetric_weight_budget_and_overlapping_chunk_targets():
    w = e.weights(300, [60, 130])
    assert np.all(w[45:76] == 5) and np.all(w[[30, 90, 100, 160]] == 1)
    assert np.all(np.diff(w[75:91]) < 0)
    np.testing.assert_equal(w[30:61], w[90:59:-1])
    assert np.sum(w, dtype=float) == pytest.approx(300 + 2*180)
    chunks = e.chunk_weights(torch.from_numpy(w))
    assert all(chunks[60-i, i] == 5 for i in range(16))
    assert torch.count_nonzero(chunks[-1]) == 1
    for centers in ([29], [270], [30, 89], [150, 30]):
        with pytest.raises(ValueError, match="Truncated"):
            e.weights(300, centers)


def test_control_preserves_exact_distribution_by_seed_and_trial():
    ref = e.weights(840, [90, 185, 265, 590])
    centers = set()
    for task in ("place", "pick"):
        for trial in (2, 42):
            for seed in e.SEEDS:
                c = e.random_centers(840, 4, task, trial, seed)
                assert e.random_centers(840, 4, task, trial, seed) == c
                centers.add(tuple(c))
                np.testing.assert_equal(np.sort(e.weights(840, c)), np.sort(ref))
    assert len(centers) == 12
    assert e.random_centers(241, 4, "place", 1, 42) == [30, 90, 150, 210]
    with pytest.raises(ValueError, match="Too few"):
        e.random_centers(240, 4, "place", 1, 42)


def test_jaw_transition_lag_preserves_annotation_and_rejects_bad_clock():
    ep = {"time_ns": torch.arange(600), "y": torch.zeros(600, 16, 7)}
    ep["y"][240:425, 0, 6] = .09
    stages = dict(push_out=65, push_clear=145, grasp=310, close_on_box=424)
    row = dict(trial=7, stage_ticks=stages, marked_training_frames=600)
    item = e.annotate("pick", row, ep, (42,))
    assert item["events"]["close"] == 424 and item["jaw_command_minus_stage"] == 1
    stages["close_on_box"] = 422
    with pytest.raises(ValueError, match="mismatch"):
        e.annotate("pick", row, ep, ())
