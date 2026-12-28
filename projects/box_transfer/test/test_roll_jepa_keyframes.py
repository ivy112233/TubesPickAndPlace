"""Causality, cross-fitting, shuffled control and loss parity for E1."""
import logging
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for root in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(root))

from roll_jepa.keyframes import examples, crossfit, step_weights, chunk_weights, PROTOCOL
from roll_jepa.model import losses, Policy, Predictor
from roll_jepa.train import windows, sample
from roll_jepa.e1_audit import count_windows, expert_reach_tick


def test_reach_event_is_not_the_stage_label_or_a_single_threshold_spike():
    y = np.zeros(120)
    y[42], y[50:55], y[55:65] = 4, 2, 2.01
    assert expert_reach_tick(y, 40, 100) == 55
    with pytest.raises(ValueError, match="not observed"):
        expert_reach_tick(y, 40, 57)


def test_coverage_excludes_prefix_and_counts_command_center_once():
    weights = np.ones(56)
    weights[[9, 24, 38, 39]] = 5
    shuffled = weights.copy()
    shuffled[[24, 40]] = shuffled[[40, 24]]
    total, event = count_windows(weights, shuffled, {"push_end": np.int64(24)}, PROTOCOL["ape"])
    assert total["frames"] == 47 and total["E1"] == total["shuffle"] == 4
    assert event["frames"] == 30 and event["E1"] == 3 and event["shuffle"] == 2
    assert event["at_event"] == 1
    with pytest.raises(ValueError, match="Truncated"):
        count_windows(weights, shuffled, {"push_end": 23}, PROTOCOL["ape"])
    with pytest.raises(ValueError, match="histogram"):
        count_windows(weights, np.ones_like(weights), {}, PROTOCOL["ape"])


def test_history_is_strictly_causal_and_chronological():
    a = torch.arange(30*7).view(30, 7).float()
    x, y = examples(a, 9)
    assert torch.equal(x[0], a[:9].flatten()) and torch.equal(y, a[9:])
    assert torch.equal(x[-1], a[-10:-1].flatten())
    with pytest.raises(ValueError):
        examples(a[:9], 9)


def test_fit_excludes_the_scored_trajectory_and_step_rank_is_exact():
    cfg = dict(PROTOCOL["ape"], folds=2, epochs=1)
    actions = {i: torch.randn(59, 7) for i in range(4)}
    scores, folds = crossfit(actions, cfg, logging.getLogger(__name__))
    assert sorted(t for f in folds for t in f["held"]) == list(actions)
    for f in folds:
        assert not set(f["held"]) & set(f["fit"])
        np.testing.assert_allclose(f["mean"], torch.cat([actions[i] for i in f["fit"]]).mean(0))
    arrays = step_weights(scores, cfg)
    for i in actions:
        a, b = arrays[f"E1_{i}"], arrays[f"shuffle_{i}"]
        assert np.all(a[:9] == 1) and np.all(b[:9] == 1)
        np.testing.assert_equal(np.sort(a), np.sort(b))
    mask = np.concatenate([arrays[f"E1_{i}"][9:] for i in actions]) == 5
    all_scores = np.concatenate([scores[i] for i in actions])
    assert mask.sum() == 20 and min(all_scores[mask]) >= max(all_scores[~mask])


def test_overlapping_steps_padding_and_sampling_parity():
    w = torch.ones(37)
    w[17] = 5
    chunks = chunk_weights(w)
    labels = torch.randn(37, 16, 7)
    anchors, events, valid = windows(labels)
    assert torch.equal(chunks > 0, valid)
    assert all(chunks[17-j, j] == 5 for j in range(16))
    data = dict(anchors=anchors, events=events, x=torch.arange(37), state=labels, y=labels, valid=valid)
    a = sample(data, torch.Generator().manual_seed(42))
    b = sample(dict(data, weights=chunks), torch.Generator().manual_seed(42))
    assert all(torch.equal(u,v) for u,v in zip(a,b))
    assert torch.equal(b[4], chunks[b[0]])


def test_weighted_action_terms_do_not_reweight_latent_or_invalid_targets():
    policy, predictor = Policy(), Predictor()
    img, state = torch.rand(6, 2, 20, 256), torch.rand(6, 32)
    y = torch.randn(6, 16, 7)
    valid = torch.ones(6, 16, dtype=torch.bool)
    valid[-1, 2:] = False
    args = policy, predictor, img, state, y, valid
    baseline = losses(*args)
    w = torch.ones_like(valid, dtype=torch.float)
    for term, plain in zip(losses(*args, w), baseline):
        torch.testing.assert_close(term, plain)
    w[:, 0] = 5
    w[-1, 2:] = 1000
    a, b, future, _ = losses(*args, w)
    torch.testing.assert_close(future, baseline[2])
    errors = (policy(img, state)[0] - y).abs().mean(-1)
    for region, term in ((slice(3), a), (slice(3, None), b)):
        mask = valid[region]
        weight = w[region][mask]
        expected = (errors[region][mask]*weight).sum() / weight.sum()
        torch.testing.assert_close(term, expected)
