"""Causality and stage ordering of the experimental offline handoff model."""
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from subgoal_transition import ReplayFSM, TransitionHead, histories, scores


def test_replay_score_uses_only_the_current_prefix():
    poses = np.random.default_rng(42).normal(size=(120,4))
    net = TransitionHead().eval()
    full = scores(net, poses, 305.)
    for n in [1, 20, 70]:
        np.testing.assert_allclose(scores(net, poses[:n], 305.), full[:n], atol=1e-6)
    np.testing.assert_equal(histories(poses, 305.)[0, :, 4:], 0.)
    with pytest.raises(ValueError):
        histories(poses, np.nan)


def test_replay_only_reads_active_score_then_requires_measured_withdrawal():
    ref = dict(coef_mm=[[300,400],[0,0],[0,0]])
    probs = np.full((50,2), np.nan)
    probs[:3, 0] = [.1, .3, .8]
    probs[3:5, 1] = [.1, .9]
    fsm = ReplayFSM(ref, [160,200], probs)

    def step(y, width):
        return fsm.step(fsm.last_tick+1,[300,y,124],[0,0,0,1],width)

    assert step(290, 52) == 'carry'
    assert step(290, 89) == 'carry'
    assert step(206, 89) == 'reposition'
    assert step(206, 5) == 'reposition'
    assert step(233, 40) == 'push'
    assert fsm.closed and fsm.opened_tick == 1
    for _ in range(18):
        assert step(400, 40) == 'push'
    for _ in range(15):
        assert step(355, 40) == 'push'
    assert step(355, 40) == 'done'
    assert fsm.entries == dict(carry=0,reposition=2,push=4,done=38)


def test_invalid_active_transition_rejected():
    m = ReplayFSM(dict(coef_mm=[[300,400],[0,0],[0,0]]), [160,200], [[np.nan, 0]])
    with pytest.raises(ValueError, match='score'):
        m.step(0, [300,290,113],[0,0,0,1],52)
