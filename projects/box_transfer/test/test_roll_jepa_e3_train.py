"""Train-only intervention contracts, including the analytic per-example gradient."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for root in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(root))

from roll_jepa.e3.train import GradientGuide, HISTORY, LONG, mask_history


def test_gradient_preserves_forward_pose_goal_bias_and_downstream_input_gradient():
    layer = torch.nn.Linear(32, 6).double()
    x = torch.randn(7, 32, dtype=torch.double, requires_grad=True)
    ref = layer(x).detach().clone()
    g = torch.randn_like(ref)
    guide = GradientGuide()
    layer.register_forward_hook(guide)
    guide.factor = torch.tensor([1., .2, .3, 0., 0., 1., .17], dtype=torch.double)[:, None]
    y = layer(x)
    assert torch.equal(y, ref)
    y.backward(g)
    expected = g.T @ x.detach()
    expected[:, HISTORY:] = g.T @ (x.detach()[:, HISTORY:] * guide.factor)
    torch.testing.assert_close(layer.weight.grad, expected)
    torch.testing.assert_close(layer.bias.grad, g.sum(0))
    torch.testing.assert_close(x.grad, g @ layer.weight.detach())
    layer.zero_grad(set_to_none=True)
    guide.factor = None
    layer(x).backward(g)
    torch.testing.assert_close(layer.weight.grad, g.T @ x.detach())


def test_train_mask_preserves_current_values_and_uses_one_draw_per_query():
    original = torch.ones(256, 32)
    out = mask_history(original, torch.Generator().manual_seed(12), .3)
    assert torch.equal(out[:, :12], original[:, :12])
    assert (out[:, 12:] == out[:, 12:13]).all()
    assert 30 < (out[:, 12] == 0).sum() < 130
    assert torch.equal(out, mask_history(original, torch.Generator().manual_seed(12), .3))
    assert (original == 1).all()


def test_short_history_cannot_use_the_16_tick_input_after_an_optimizer_step():
    first = torch.nn.Linear(32, 128)
    assert (HISTORY, LONG) == (12, 22)
    opt = torch.optim.AdamW(first.parameters())
    with torch.no_grad():
        first.weight[:, LONG:].zero_()
    x = torch.randn(5, 32)
    x[:, LONG:] = 0.
    first(x).sum().backward()
    opt.step()
    changed = x.clone()
    changed[:, LONG:] = torch.randn_like(changed[:, LONG:]) * 100
    assert torch.equal(first(x), first(changed))
    assert not torch.count_nonzero(first.weight[:, LONG:])


def test_constant_phase_score_scales_only_history_columns():
    layer = torch.nn.Linear(32, 5).double()
    guide = GradientGuide()
    guide.factor = torch.zeros(3, 1)
    layer.register_forward_hook(guide)
    layer(torch.ones(3, 32, dtype=torch.double)).sum().backward()
    assert (layer.weight.grad[:, :12] == 3).all()
    assert (layer.weight.grad[:, 12:] == 0).all()
