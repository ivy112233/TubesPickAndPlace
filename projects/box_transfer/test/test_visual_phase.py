import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
torch = pytest.importorskip("torch")
from visual_phase import act_with_maps, VisualPhaseHead, VisualTemplateACT


class Base(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.camera_names = ("global", "wrist")
        self.input_proj = torch.nn.Conv2d(3, 2, 1)
        self.calls = 0
        self.fail = False

    @property
    def model(self):
        return self

    def forward(self, q, images):
        features = []
        for i, _ in enumerate(self.camera_names):
            self.calls += 1
            features.append(self.input_proj(images[:, i]).mean((2,3)))
            if self.fail:
                raise RuntimeError("Test failure")
        return sum(features)[:, None].expand(-1, 5, -1)


def test_map_capture_order_single_pass_and_cleanup():
    act = Base()
    images = torch.randn(2, 2, 3, 4, 5)
    q = torch.zeros(2, 3)
    raw, maps = act_with_maps(act, q, images, ["wrist", "global"])
    assert act.calls == 2 and torch.equal(maps, images.flip(1))
    assert torch.equal(raw, act(q, images))
    act.fail = True
    with pytest.raises(RuntimeError, match="Test failure"):
        act_with_maps(act, q, images, ["global"])
    assert len(act.input_proj._forward_pre_hooks) == 0
    with pytest.raises(ValueError):
        act_with_maps(act, q, images, ["unknown"])


def test_phase_features_and_actions_are_independently_selectable():
    torch.manual_seed(4)
    q, raw = torch.randn(2, 3), torch.randn(2, 5, 2)
    maps = torch.randn(2, 1, 3, 4, 5)
    for actions in (False, True):
        head = VisualPhaseHead(["global"], actions, [3, 4, 5], 3, 2, 5, 3).eval()
        logits = head(q, raw, maps)
        assert logits.shape == (2, 5, 3)
        assert torch.equal(logits, head(q, raw, maps.half()))
        assert not torch.equal(logits, head(q, raw, maps.flip(-1)))
        assert torch.equal(logits, head(q, -raw, maps)) == (not actions)
        with pytest.raises(ValueError):
            head(q, raw, None)


def test_visual_template_single_pass_matches_cache_and_disabled_act():
    act = Base()
    spec = dict(version=1, goals=["X"], confidence=.9, lookahead=1,
                phases=[dict(name="carry", routes={"x":["X"]}), dict(name="idle")])
    vision = dict(cameras=["global"], use_actions=True, grid=[3,4,5])
    model = VisualTemplateACT(act, spec, vision=vision, axes=("x","y"), state_dim=3,
                              feature_dim=1, horizon=5, features=lambda x: x[:, 0, :1, 0, 0]).eval()
    images, q = torch.randn(3, 2, 3, 4, 5), torch.randn(3, 3)
    online = model.outputs(q, images)
    assert act.calls == 2
    cache = model.decode(q, online[3]["raw"], model.features(images), visual=images[:, :1].half())
    for a, b in zip(online[:3], cache[:3]):
        torch.testing.assert_close(a, b)
    assert torch.equal(model(q, images, enabled_goals=[]), act(q, images))
    assert not any(p.requires_grad for p in act.parameters())
