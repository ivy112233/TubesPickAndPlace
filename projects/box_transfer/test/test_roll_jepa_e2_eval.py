"""Small synthetic tests for E2 validation, with no hardware or model files."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for folder in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(folder))

from roll_jepa.e2 import evaluate as ev


@pytest.mark.parametrize("task,sign", [("place", 1), ("pick", -1)])
def test_profile_uses_earlier_anchors_and_direction(task, sign):
    truth = np.full((70, 16, 7), .007)
    pred = truth.copy()
    pred[0, 15, 1] += .002
    pred[30, 0, 1] -= .001
    pred[45, 0, 1] += .09
    curve = ev.profile(task, 30, pred, truth)
    assert [p["offset"] for p in curve] == list(range(-15, 15))
    weights = np.exp(.01*np.arange(16))
    assert curve[0]["ensemble_signed_mm"] == pytest.approx(sign*2*weights[-1]/weights.sum())
    assert curve[0]["first_abs_mm"] == 0.
    assert curve[15]["first_signed_mm"] == pytest.approx(-sign)
    assert curve[15]["ensemble_abs_mm"] == pytest.approx(1/weights.sum())
    assert curve[-1]["ensemble_abs_mm"] == 0.


def test_four_model_episode_pairing_and_incomplete_events():
    trials = (6, 11, 27, 30, 36)
    rows = []
    for m, baseline in zip(ev.MODELS, (0., 1., 0., 5.)):
        for s in ev.SEEDS:
            for i, t in enumerate(trials):
                row = dict(task="pick", model=m, seed=s, trial=t, **dict.fromkeys(ev.LABELS, 0.))
                row[ev.PRIMARY] = i+s-42 if m == "E2" else baseline
                rows.append(row)
    rows[-1]["jaw_delay_frames"] = None
    result = ev.summarize(rows, trials)
    assert result["E2"][ev.PRIMARY]["by_trial"] == [1., 2., 3., 4., 5.]
    for ref, expected in zip(ev.REFERENCES, (3., 2., -2.)):
        d = result["delta"][ref][ev.PRIMARY]
        assert d["mean"] == expected
        assert d["by_seed"] == [expected-1, expected, expected+1]
        assert d["by_trial"] == list(np.arange(expected-2, expected+3))
        assert d["ci95"] == pytest.approx([expected-1.2, expected+1.2])
    assert result["delta"]["random_window"]["jaw_delay_frames"] is None
    assert result["delta"]["E0"]["jaw_delay_frames"]["mean"] == 0.
    assert "14/15" in ev.markdown({"place": result, "pick": result})
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="four models"):
        ev.summarize(rows+[rows[-1]], trials)
    with pytest.raises(ValueError, match="four models"):
        ev.summarize(rows[:-1], trials)
    rows[-1][ev.PRIMARY] = None
    with pytest.raises(ValueError, match="Invalid metric"):
        ev.summarize(rows, trials)


def test_history_checks_clock_model_and_metrics():
    previous = dict(policy_sha256="base", push_tick="32", x="5.00", y="")
    ev.check_replay(previous, "base", 32, dict(x=5, y=None))
    for model, tick, x, y in (("other", 32, 5, None), ("base", 31, 5, None),
                              ("base", 32, 6, None), ("base", 32, 5, 0)):
        with pytest.raises(ValueError, match="Historical"):
            ev.check_replay(previous, model, tick, dict(x=x, y=y))


def test_training_budget_normalization_and_frozen_backbone():
    def policy(step=1, state=1., backbone=1.):
        cfg = dict.fromkeys(("batch", "peak_lr", "weight_decay", "block", "width", "inference_parameters",
                            "training_frames", "pairs", "near_switch", "optimized_parameters",
                            "selection", "backbone_sha256"), step)
        visual = SimpleNamespace(state_dict=lambda: {"v": torch.tensor(backbone)})
        return SimpleNamespace(config=cfg, stats={"s": torch.tensor(state)}, backbone=visual)

    ev.check_pair(policy(), policy())
    for model in (policy(step=2), policy(state=2), policy(backbone=2)):
        with pytest.raises(ValueError):
            ev.check_pair(policy(), model)
