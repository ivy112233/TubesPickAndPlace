"""Checks for the weak-limit sampler, independent of robot data."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
for module in ("numba", "sklearn"):
    pytest.importorskip(module)

from discovery_hsmm import runs
from hdp_hsmm import Draw, _sample, chain, counts, transitions


def test_forward_probability_matches_enumeration():
    draw = Draw(np.array([.5, .5]), np.log([.4, .6]), np.array([[-np.inf, 0], [0, -np.inf]]),
                np.array([[0.], [1.]]), np.array([[.8], [.2]]), np.array([2., 1.]))
    x = np.array([[0.], [.2], [1.2], [.7], [.8]])
    obs = np.diff(draw.prefix(x), axis=0)
    dur = draw.log_duration(len(x))

    def score(z):
        states, length = runs(np.array(z))
        return (draw.initial[z[0]] + obs[np.arange(len(z)), z].sum()
                + dur[length-1, states].sum() + draw.log_a[states[:-1], states[1:]].sum())

    paths = list(product(range(2), repeat=len(x)))
    _, ll = _sample(draw.prefix(x), draw.initial, draw.log_a, dur, np.full((len(x), 2), .5))
    np.testing.assert_allclose(ll, logsumexp([score(z) for z in paths]))
    np.testing.assert_array_equal(draw.decode(x), max(paths, key=score))


def test_episode_boundaries_and_off_diagonal_transitions():
    edges = counts([np.array([0, 0, 1, 1]), np.array([2, 2, 0])], 3)
    np.testing.assert_array_equal(edges, [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 0, 1]])
    beta, initial, a = transitions(edges, np.ones(3)/3, 6., 6., np.random.default_rng(3))
    np.testing.assert_allclose([beta.sum(), np.exp(initial).sum()], 1.)
    np.testing.assert_allclose(np.exp(a).sum(axis=1), 1.)
    assert np.isneginf(a.diagonal()).all()


def test_recovers_three_recurrent_states_with_spare_capacity():
    rng = np.random.default_rng(915)
    paths = [np.repeat([0, 1, 0, 2], 1+rng.poisson([9, 6, 9, 16])) for _ in range(16)]
    centers = np.array([[-1., -1.], [1., -1.], [0., 1.]])
    data = [centers[z] + rng.normal(0, .14, (len(z), 2)) for z in paths]
    trace = []
    for model, z, ll in chain(data, 12, 42, 40):
        assert np.isfinite(ll)
        trace.append(len(np.unique(np.concatenate(z))))
    assert np.bincount(trace[20:]).argmax() == 3
    labels = model.decode(data[0])
    ids, durations = runs(labels)
    assert ids[0] == ids[2] and len(np.unique(ids)) == 3
    np.testing.assert_array_equal(durations, runs(paths[0])[1])
