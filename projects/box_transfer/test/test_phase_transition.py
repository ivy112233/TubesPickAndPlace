import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
torch = pytest.importorskip("torch")
from phase_transition import PhaseTransition, history_indices, observation, reroute
from template_act import TemplateACT


def test_history_has_no_future_or_previous_episode():
    index = history_indices([0, 3], 7, 3, 'cpu')
    assert index.tolist() == [[0,0,0], [0,0,1], [0,1,2], [3,3,3], [3,3,4], [3,4,5], [4,5,6]]
    assert history_indices([0,3], 7, 1, 'cpu')[:, 0].tolist() == list(range(7))
    for starts in ([], [1], [0,2,1], [0,3,3], [0,7]):
        with pytest.raises(ValueError):
            history_indices(starts, 7, 3, 'cpu')


def test_rolling_evaluation_and_per_tick_inference_match():
    torch.manual_seed(12)
    head = PhaseTransition(11, 3, 6, hidden=8).eval()
    x = torch.randn(20, 11)
    idx = history_indices([0,12], len(x), 5, 'cpu')
    batch = head(x[idx])
    buffer = []
    for tick, frame in enumerate(x):
        if tick in (0, 12):
            buffer = [frame] * 5
        else:
            buffer = buffer[1:] + [frame]
        torch.testing.assert_close(head(torch.stack(buffer)[None])[0], batch[tick])
    x[8:] = 500.
    torch.testing.assert_close(batch[:8], head(x[idx[:8]]))


def test_reroute_changes_only_selected_phase_head_and_respects_prefix():
    spec = dict(version=1, goals=["D"], confidence=.99, lookahead=1,
                phases=[dict(name="push", routes={"y": ["D"]}),
                        dict(name="clear", residual={"y": ["D"]}), dict(name="idle")])
    model = TemplateACT(torch.nn.Identity(), spec, axes=("x", "y"), state_dim=3,
                        feature_dim=1, horizon=4, features=lambda x: x)
    with torch.no_grad():
        model.local[-1].bias[2] = 1.
        model.extra["1"][-1].bias[2] = -2.
        model.extra["1"][-1].bias[3] = -1.
    q, raw, goal = torch.zeros(3, 3), torch.zeros(3, 4, 2), torch.ones(3, 1)
    phases = torch.tensor([[0,0,1,1], [1,1,1,1], [2,2,2,2]])
    logits = torch.nn.functional.one_hot(phases, 3).float()*30.
    assert observation(q, raw, goal, logits).shape == (3,19)
    action, pred, mask = reroute(model, q, raw, goal, logits)
    assert torch.equal(pred, phases)
    assert action[:, :, 1].tolist() == [[1,0,0,0], [-3,-3,-3,0], [0,0,0,0]]
    assert torch.equal(action[~mask], raw[~mask])
    logits[:, 1] = 0.
    assert not reroute(model, q, raw, goal, logits)[2].any()
