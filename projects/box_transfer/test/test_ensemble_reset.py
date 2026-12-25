from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
from ensemble_reset import first_run, reset_ensemble, transitions


def test_switch_only_once_after_push_and_without_backdating():
    phase = np.array([6, 5, 6, 5, 6, 6, 6, 6, 5, 6])
    active = np.arange(len(phase)) >= 7
    assert transitions(phase == 5, phase == 6, active) == dict(keep=None,first=2,stable3=6,gated=7)
    assert first_run([True, False, True], 2) is None
    assert all(t is None for t in transitions(phase == 9, phase == 6, active).values())


@pytest.mark.parametrize("cut", [None, 0, 1, 67, 124])
def test_matches_explicit_plan_queue(cut):
    chunks = np.random.default_rng(33).normal(size=(125,50))
    plans, expected = [], []
    for tick, chunk in enumerate(chunks):
        if tick == cut:
            plans.clear()
        plans.append((tick,chunk))
        plans = plans[-50:]
        values = [p[tick-t] for t,p in plans]
        expected.append(np.average(values, weights=np.exp(-.01*np.arange(len(plans)))))
    np.testing.assert_allclose(reset_ensemble(chunks,cut),expected,rtol=0,atol=1e-12)


def test_fade_is_causal_and_converges_to_ordinary_ensemble():
    chunks = np.random.default_rng(12).normal(size=(150,50))
    old = reset_ensemble(chunks)
    new = reset_ensemble(chunks,60)
    fade = reset_ensemble(chunks,60,8)
    assert new[60] == chunks[60,0]
    np.testing.assert_array_equal(fade[:60],old[:60])
    np.testing.assert_allclose(fade[60], (7*old[60]+new[60])/8)
    np.testing.assert_allclose(fade[67:], new[67:])
    np.testing.assert_array_equal(fade[109:],old[109:])
    np.testing.assert_array_equal(fade[:63],reset_ensemble(chunks[:63],60,8))
