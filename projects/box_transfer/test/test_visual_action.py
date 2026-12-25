from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
torch = pytest.importorskip("torch")
from visual_action import VisualResidualACT


class Stub(torch.nn.Module):
    camera_names = ["global"]

    @property
    def model(self):
        return self


def make_model(axis="y"):
    spec = dict(version=1, goals=["X","D"], confidence=.99, lookahead=1,
                phases=[dict(name="carry", routes={"x":["X"]}),
                        dict(name="push", routes={"y":["D"]}),
                        dict(name="clear", residual={"y":["D"]}), dict(name="wait")])
    return VisualResidualACT(Stub(), spec, axes=("x","y","z"), state_dim=3, horizon=5,
                             feature_dim=1, features=lambda x: x,
                             vision=dict(cameras=["global"], use_actions=True, grid=[3,2,2]),
                             residual=dict(camera="global", phases=["push","clear"], axis=axis, goal="D"))


def test_visual_residual_cannot_create_new_routes():
    with pytest.raises(ValueError, match="existing"):
        make_model("x")


@torch.no_grad()
def test_visual_heads_obey_phase_prefix_and_goal_switches():
    m = make_model().eval()
    q, marker = torch.zeros(1,3), torch.zeros(1,1)
    raw = torch.randn(1,5,3)
    maps = torch.randn(1,1,3,2,2)
    m.visual_action.branches[0][-1].bias.fill_(2.)
    m.visual_action.branches[1][-1].bias.fill_(-2.)
    m.visual_action.scale.fill_(.5)
    final = m.phase_head.classifier[-1]
    final.weight.zero_()
    for phase in range(4):
        final.bias.zero_()
        final.bias.view(5,4)[:,phase] = 20.
        final.bias.view(5,4)[3] = 0.
        out = m.decode(q, raw, marker, visual=maps)[0]
        assert torch.equal(out[...,0], raw[...,0]) and torch.equal(out[...,2], raw[...,2])
        assert torch.equal(out[:,2:], raw[:,2:])
        if phase in (1,2):
            change = (out-raw)[0,:2,1]
            assert (change.abs() <= .5).all() and ((change > 0) == (phase == 1)).all()
        else:
            assert torch.equal(out, raw)
        disabled = m.decode(q, raw, marker, visual=maps, enabled_goals=["X"])[0]
        assert torch.equal(disabled, raw)


def test_loss_uses_same_time_targets_without_crossing_trials():
    pytest.importorskip("h5py")
    from train_visual_action import blocks, ensemble_loss

    ticks = blocks(torch.ones(18, dtype=torch.long), [0, 10], torch.tensor([1]), 3, 4)
    assert ticks.tolist() == [2,3,4,5,6,12,13,14]
    err = torch.zeros(1,4,3)
    err[0,0,2], err[0,2,0], err[0,1,2] = 1., -1., 3.
    w = torch.softmax(-.01*torch.arange(3), 0)
    torch.testing.assert_close(ensemble_loss(err, 3), (4*w[0]-w[2])/2)
