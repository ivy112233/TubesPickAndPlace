"""Training-environment tests. No recordings, GPU, or pretrained weights required."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("h5py", reason="Requires the ACT training environment")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for folder in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(folder))

from roll_jepa.evaluate import paired
from roll_jepa.inference import ReplayPolicy
from roll_jepa.inputs import context, HORIZON
from roll_jepa.train import windows, normalize, Policy, Predictor, losses


def test_future_loss_backpropagates_through_both_views_and_timepoints():
    torch.manual_seed(8)
    x = torch.randn(8, 2, 20, 256, requires_grad=True)
    actions = torch.randn(8, HORIZON, 7, requires_grad=True)
    policy, predictor = Policy(), Predictor()
    calls = []
    hook = predictor.update.register_forward_hook(lambda *args: calls.append(1))
    now, later, future, _ = losses(policy, predictor, x, torch.randn(8, 32), actions,
                                   torch.ones(8, HORIZON, dtype=torch.bool))
    hook.remove()
    assert len(calls) == 4
    future.backward()
    assert torch.all(x.grad.flatten(2).norm(dim=2) > 0)
    assert torch.all(actions.grad[:4].norm(dim=-1) > 0)
    assert not actions.grad[4:].any()
    assert all(p.grad is None for p in policy.head.parameters())


def test_pair_indices_never_cross_trials_and_padding_is_excluded():
    torch.manual_seed(42)
    y = torch.randn(55, HORIZON, 7)
    anchors, events, valid = windows(y)
    assert anchors.min() == 0 and anchors.max() + HORIZON == len(y) - 1
    assert torch.isin(events, anchors).all()
    assert valid[anchors].all() and valid[-1].sum() == 1
    state = torch.randn(55, 32)
    stats = normalize(state, y, valid)
    y[~valid] = 999.
    for k, value in normalize(state, y, valid).items():
        torch.testing.assert_close(value, stats[k])


def test_future_action_padding_has_no_effect_on_any_loss():
    torch.manual_seed(9)
    x = torch.randn(6, 2, 20, 256)
    state, actions = torch.randn(6, 32), torch.randn(6, HORIZON, 7)
    valid = torch.ones(6, HORIZON, dtype=torch.bool)
    valid[-1, 1:] = False
    policy, predictor = Policy(), Predictor()
    first = losses(policy, predictor, x, state, actions, valid)
    actions[~valid] = 123.
    second = losses(policy, predictor, x, state, actions, valid)
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b)


def test_state_uses_only_past_and_matches_short_online_history():
    q = np.random.default_rng(2).uniform(-.1, .1, size=(60, 7)).astype("f4")
    uv = [.2, .3]
    state = context(q, uv)
    for t in (0, 2, 5, 16, 32):
        np.testing.assert_allclose(state[t], context(q[max(0, t-16):t+1], uv)[-1], atol=1.e-7)


def test_paired_bootstrap_does_not_multiply_trials_by_seed_count():
    a = np.arange(5)[None, :]
    b = np.stack((a[0]+1, a[0]+3))
    assert paired(b, a) == dict(mean=2., ci95=[2., 2.], by_trial=[2.]*5)


def test_rgb_and_history_contract_and_width_limit():
    model = ReplayPolicy.__new__(ReplayPolicy)
    model.device = torch.device("cpu")
    model.backbone = lambda x: torch.zeros((2, 20, 256))
    raw = torch.zeros(1, 16, 7)
    raw[0, :2, 6] = torch.tensor([-.001, .099])
    model.from_features = lambda x, s: (raw.clone(), None)
    rgb = np.zeros((2, 120, 160, 3), dtype=np.uint8)
    q = np.zeros((17, 7))
    goal = [100, 120, 200, 220]
    np.testing.assert_allclose(model.predict(rgb, q, goal)[:2, 6], [0, .09])
    np.testing.assert_allclose(model.predict(rgb, q, goal, raw=True)[:2, 6], [-.001, .099])
    with pytest.raises(ValueError):
        model.predict(rgb[0], q, goal)
    with pytest.raises(ValueError):
        model.predict(rgb, q[:0], goal)
    with pytest.raises(ValueError):
        model.predict(rgb, q, [50, 80, 0, 45])
