"""Independent GAP cost, temporal segmentation and per-trajectory OOF checks."""
import logging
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

from roll_jepa.e3 import phase


def test_gap_prefix_costs_match_explicit_motion_comparison():
    rng = np.random.default_rng(14)
    a = rng.integers(-2, 3, (17, 7)).astype(float)
    a[2] = 0.
    result = phase.costs(a, 1.5, .002)

    def cos(u, v):
        den = np.linalg.norm(u) * np.linalg.norm(v)
        return u @ v / den if den else 0.

    for i in range(len(a)):
        for j in range(i+1, len(a)+1):
            m = a[i:j].sum(0)
            score = sum(-cos(m[:3], d[:3]) - 1.5*cos(m[3:6], d[3:6])
                        - .002*(np.sign(d[6]) == np.sign(m[6])) for d in a[i:j])
            assert result[i, j] == pytest.approx(score, abs=1e-12)


def test_dp_recovers_turns_and_respects_interval_length():
    grid = np.arange(0, 126, 5)
    a = np.zeros((25, 7))
    a[:8, 0], a[8:15, 1], a[15:, 0] = 1., 1., -1.
    cuts = phase.boundaries(grid, a, 3, phase.CONFIG)
    assert cuts == [8, 15]
    target, w = phase.phase_targets(len(a), cuts, phase.CONFIG)
    assert target.nonzero().flatten().tolist() == cuts
    assert w[8] == 1 and w[6] == .25 and w[5] == 1
    with pytest.raises(ValueError):
        phase.boundaries(grid, a, 5, phase.CONFIG)


def test_phase_normalization_and_predictions_are_out_of_fold():
    cfg = dict(phase.CONFIG, epochs=1, hidden=4)
    records = {t: (np.arange(0, 5*(20+t)+1, 5), torch.full((20+t, 7), float(t)), [9])
               for t in range(6)}
    outputs, folds = phase.crossfit(records, cfg, logging.getLogger(__name__))
    assert sorted(t for fold in folds for t in fold["held"]) == sorted(records)
    for fold in folds:
        assert not set(fold["held"]) & set(fold["fit"])
        assert set(fold["held"] + fold["fit"]) == set(records)
        train = torch.cat([records[t][1] for t in fold["fit"]])
        np.testing.assert_allclose(fold["mean"], train.mean(0))
    for t, (grid, _, _) in records.items():
        p = outputs[str(t)]
        assert p.dtype == np.float32 and len(p) == grid[-1]+1
        assert np.all((p >= 0.) & (p <= 1.))
        assert p[2] == pytest.approx(.6*p[0]+.4*p[5])
