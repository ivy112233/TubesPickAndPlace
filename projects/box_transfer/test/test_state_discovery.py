"""Numerical and split checks for the offline HSMM experiment."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
for module in ("h5py", "torch", "torchvision", "sklearn", "numba"):
    pytest.importorskip(module)

from discovery_data import TRAIN, VALID
from discover_states import label_triplets, temporal_pairs
from discovery_hsmm import _decode, _posterior, duration_logpmf, fit, runs
from evaluate_discovery import matches


def test_scaled_posterior_equals_enumeration():
    initial = np.array([.3, .7])
    a = np.array([[.8, .2], [.4, .6]])
    obs = np.array([[.1, .4], [.3, .8], [.9, .1], [.2, .3]])
    gamma, edges, ll = _posterior(obs, initial, a)
    g, e = np.zeros_like(gamma), np.zeros_like(edges)
    total = 0.
    for z in product(range(2), repeat=len(obs)):
        weight = initial[z[0]] * np.prod(obs[np.arange(len(z)), z]) * np.prod(a[z[:-1], z[1:]])
        total += weight
        g[np.arange(len(z)), z] += weight
        np.add.at(e, (z[:-1], z[1:]), weight)
    np.testing.assert_allclose(gamma, g/total)
    np.testing.assert_allclose(edges, e/total)
    np.testing.assert_allclose(ll, np.log(total))


def test_explicit_duration_matches_exhaustive_search():
    initial = np.log([.3, .4, .3])
    a = np.array([[-np.inf, -.7, -.7], [-.5, -np.inf, -.9], [-1., -.4, -np.inf]])
    durations = duration_logpmf(np.array([1., 4., 2.]), np.array([1., 1.5, 0.]), 6)
    np.testing.assert_allclose(np.exp(durations).sum(axis=0), 1.)
    obs = np.random.default_rng(0).normal(size=(6, 3))

    def value(z):
        states, lengths = runs(np.asarray(z))
        return (initial[z[0]] + obs[np.arange(len(z)), z].sum() + durations[lengths-1, states].sum()
                + a[states[:-1], states[1:]].sum())

    expected = max(product(range(3), repeat=len(obs)), key=value)
    prefix = np.vstack((np.zeros(3), obs.cumsum(axis=0)))
    np.testing.assert_array_equal(_decode(prefix, initial, a, durations), expected)


def test_learns_recurrent_state_without_transition_across_episodes():
    rng = np.random.default_rng(42)
    labels = np.repeat([0, 1, 0, 2], [6, 3, 6, 8])
    episodes = [labels[:, None]*5 + rng.normal(0, .1, (len(labels), 1)) for _ in range(20)]
    model = fit(episodes, 3, seed=42)
    order = model.means[:, 0].argsort()
    np.testing.assert_array_equal(model.predict(episodes[0]), order[labels])
    np.testing.assert_allclose(model.duration_mean[order], [6, 3, 8])
    np.testing.assert_allclose(model.segment_counts[order], [40, 20, 20])
    np.testing.assert_allclose(model.transition[order[0], order[1:]], [.5, .5], atol=.001)
    assert model.hmm_transition[order[2], order[0]] < .001
    np.testing.assert_allclose(model.transition.sum(axis=1), 1.)
    assert np.all(model.transition.diagonal() == 0)


def test_triplets_and_splits():
    assert set(TRAIN).isdisjoint(VALID) and sorted(TRAIN + VALID) == list(range(1, 51))
    rng = np.random.default_rng(44)
    lengths = [25, 33, 49]
    trial = np.repeat(np.arange(len(lengths)), lengths)
    a = np.arange(len(trial))
    p, n = temporal_pairs(lengths, a, rng)
    assert np.all(trial[a] == trial[p]) and np.all(trial[a] == trial[n])
    assert np.all((abs(a-p) >= 1) & (abs(a-p) <= 6))
    assert np.all((abs(a-n) >= 7) & (abs(a-n) <= 12))
    a, p, n = label_triplets(trial, rng, 5, 24).T
    assert np.all(a != p) and np.all(trial[a] == trial[p]) and np.all(trial[a] != trial[n])


def test_boundary_assignment_is_one_to_one():
    actual = np.array([100, 102, 300])
    assert len(matches(actual, np.array([101]), 5)[0]) == 1
    assert len(matches(actual, np.array([96, 101, 306]), 5)[0]) == 2
    assert len(matches(actual, np.array([], int), 5)[0]) == 0
