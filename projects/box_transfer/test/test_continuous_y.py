from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
torch = pytest.importorskip("torch")
from visual_action import ContinuousResidualACT, continuous_prefix


class Stub(torch.nn.Module):
    @property
    def model(self):
        return self

    camera_names = ("global",)


def build(use_image):
    spec = dict(version=1, goals=["X","D"], confidence=.99, lookahead=2,
                phases=[dict(name="carry",routes={"x":["X"]}), dict(name="push",routes={"y":["D"]}),
                        dict(name="clear",residual={"y":["D"]}),dict(name="wait")])
    return ContinuousResidualACT(Stub(),spec,axes=("x","y","z"),state_dim=3,horizon=6,feature_dim=1,
                                 features=lambda x:x,vision=dict(cameras=["global"],use_actions=True,grid=[3,2,2]),
                                 residual=dict(camera="global",phases=["push","clear"],axis="y",
                                               goal="D",continuous=True,use_image=use_image)).eval()


def test_shared_prefix_ends_at_first_outside_step():
    phase = torch.tensor([[1,2,1,2,3,1],[0,1,1,2,2,2],[2,1,1,1,2,2]])
    active = continuous_prefix(phase,torch.tensor([1,2]))
    assert active.tolist() == [[True]*4+[False]*2,[False]*6,[True]*6]


@pytest.mark.parametrize("use_image",[False,True])
@torch.no_grad()
def test_replaces_y_without_dropping_transition_or_stacking_old_head(use_image):
    m = build(use_image)
    assert len(m.visual_action.branches) == 1
    q, marker, raw = torch.zeros(1,3), torch.zeros(1,1), torch.randn(1,6,3)
    maps = torch.randn(1,1,3,2,2)
    last = m.phase_head.classifier[-1]
    last.weight.zero_()
    m.local[-1].bias.fill_(3.)
    m.extra["2"][-1].bias.fill_(-2.)
    m.visual_action.branches[0][-1].bias.fill_(.5)
    seen = []
    hook = m.visual_action.register_forward_pre_hook(lambda _,args:seen.append(args[0]))
    try:
        for labels in ([1,1,2,1,2,3], [2]*6, [1]*6, [0]*6, [3]*6):
            last.bias.zero_()
            last.bias.view(6,4)[torch.arange(6),labels] = 20.
            a, _, _, d = m.decode(q, raw, marker, visual=maps)
            valid = torch.tensor([label in (1,2) for label in labels])
            torch.testing.assert_close((a-raw)[0,:,1],valid.float()*torch.tanh(torch.tensor(.5)))
            assert torch.equal(d["mask"][0,:,1],valid)
            assert torch.equal(a[...,2],raw[...,2])
            xonly = m.decode(q,raw,marker,visual=maps,enabled_goals=["X"])[0]
            assert torch.equal(a[...,0],xonly[...,0])
            assert torch.equal(xonly[...,1],raw[...,1])
        assert len(seen) == 5
        assert all(torch.equal(grid,maps[:,0] if use_image else torch.zeros_like(maps[:,0])) for grid in seen)
    finally:
        hook.remove()
