import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
torch = pytest.importorskip("torch")
from template_act import TemplateACT, parse_template


class Stub(torch.nn.Linear):
    def forward(self, q, images):
        return super().forward(q)[:, None].expand(-1, 5, -1)


def example():
    return dict(version=1, confidence=.9, lookahead=1, goals=["u", "v", "w"],
                phases=[dict(name="start", routes={"a": ["u", "w"], "b": ["v"]}),
                        dict(name="finish", routes={"a": ["v"]}), dict(name="idle")])


def policy():
    return TemplateACT(Stub(4, 2), example(), axes=("a", "b"), state_dim=4,
                       feature_dim=3, horizon=5, features=lambda x: x)


def test_reusable_dimensions_and_exact_disabled_forward():
    model = policy().train()
    assert not model.act.training and not any(p.requires_grad for p in model.act.parameters())
    q, rgb = torch.randn(2, 4), torch.randn(2, 3)
    baseline = model.act(q, None)
    assert torch.equal(model(q, None, enabled_goals=[]), baseline)
    pred, goal, logits, _ = model.outputs(q, rgb)
    assert torch.equal(pred, baseline)  # Zero-initialized residuals
    assert goal.shape == (2, 3) and logits.shape == (2, 5, 3)


def test_matrix_routes_per_phase_and_goal_subset():
    model = policy()
    phase = torch.arange(3)[:, None].expand(-1, 5)
    raw = torch.zeros(3, 5, 2)
    goal = torch.tensor([[2., 3., 4.]]).expand(3, -1)
    gain = torch.tensor([[[[1., 10., 100.], [1., 10., 100.]]]]).expand(3, 5, -1, -1)
    for enabled, expected in [(None, [[403, 31], [31, 0], [0, 0]]),
                              (["w"], [[401, 0], [0, 0], [0, 0]]),
                              ([], [[0, 0], [0, 0], [0, 0]])]:
        links, mask = model.route(phase, torch.ones_like(phase).float(), enabled)
        pred = model.correct(raw, goal, raw+1, gain, links, mask)
        assert pred[:, 0].tolist() == expected
        assert torch.equal(pred[:, -1], raw[:, -1])
        assert torch.equal(pred[~mask], raw[~mask])
    with pytest.raises(ValueError):
        model.route(phase, enabled_goals=["bad"])


def test_no_restart_across_phase_change_low_confidence_or_padding():
    model = policy()
    phase = torch.tensor([[0, 0, 1, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, -100, -100]])
    conf = torch.ones(3, 5)
    conf[1, 1] = .2
    assert model.route(phase, conf)[1].nonzero().tolist() == [[0, 0, 0], [0, 0, 1],
                                                             [2, 0, 0], [2, 1, 0]]
    assert not model.route(phase)[1][2, 3:].any()


@pytest.mark.parametrize("override", [
    dict(version=2), dict(confidence=1.1), dict(lookahead=5), dict(goals=["u", "u"]),
    dict(phases=[dict(name="a"), dict(name="a")]),
    dict(phases=[dict(name="a", routes={"z": ["u"]})]),
    dict(phases=[dict(name="a", routes={"a": ["missing"]})]),
    dict(phases=[dict(name="a", route={"a": ["u"]})]),
])
def test_invalid_config(override):
    with pytest.raises(ValueError):
        parse_template(dict(example(), **override), ("a", "b"), 5)


def test_placement_config_and_reordered_cache_labels():
    pytest.importorskip("h5py")
    from placement_template import build_placement_template
    from train_template_act import adapt
    spec = json.loads((ROOT/"config/placement_template.json").read_text())
    spec["goals"].reverse()
    spec["phases"].reverse()
    model = build_placement_template(torch.nn.Identity(), spec, dict(state_dim=7, num_queries=50))
    data = adapt(dict(phase=torch.tensor([[0, 5, 6, -100]]), target=torch.tensor([[1, 2, 3, 4]])), model)
    assert data["phase"].tolist() == [[7, 2, 1, -100]]
    assert data["target"].tolist() == [[4, 1]]
    assert model.routes.nonzero().tolist() == [[2, 1, 0], [7, 0, 1]]


@pytest.mark.parametrize("sources,expected", [([], 2.), (["w"], 14.)])
def test_phase_specific_residual_controls_only_the_configured_axis(sources, expected):
    spec = example()
    spec["phases"][2]["residual"] = {"b": sources}
    model = TemplateACT(Stub(4, 2), spec, axes=("a", "b"), state_dim=4,
                        feature_dim=3, horizon=5, features=lambda x: x)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.goal.bias[2] = 4.
        model.phase_head[-1].bias[2] = 20.
        model.extra["2"][-1].bias[4] = 2.
        model.extra["2"][-1].bias[7] = 3.
    q, features = torch.zeros(1, 4), torch.zeros(1, 3)
    raw = model.act(q, features)
    pred, _, _, info = model.outputs(q, features)
    assert pred[0, :, 1].tolist() == [expected] * 4 + [0.]
    assert torch.equal(pred[..., 0], raw[..., 0])
    assert not info["mask"][0, -1].any()
    assert torch.equal(model(q, features, enabled_goals=[]), raw)
    assert torch.equal(model.outputs(q, features, enabled_goals=[])[0], raw)
    # The same axis routed to the shared head must not use the new bias.
    with torch.no_grad():
        model.phase_head[-1].bias[0] = 50.
    assert torch.equal(model(q, features), raw)


def test_shared_and_separate_heads_cannot_claim_the_same_phase():
    spec = example()
    spec["phases"][0]["residual"] = {"b": []}
    with pytest.raises(ValueError):
        parse_template(spec, ("a", "b"), 5)


def test_temporal_error_uses_diagonal_and_oldest_query_first():
    pytest.importorskip("h5py")
    import numpy as np
    from evaluate_withdrawal import ensemble_error

    err = np.zeros((53, 50))
    err[0, 49], err[49, 0] = 1., -1.
    err[1, 49] = 3.
    weights = np.exp(-.01*np.arange(50))
    expected = [(1-weights[-1])/weights.sum(), 3/weights.sum()]
    np.testing.assert_allclose(ensemble_error(err, np.array([49, 50])), expected)
