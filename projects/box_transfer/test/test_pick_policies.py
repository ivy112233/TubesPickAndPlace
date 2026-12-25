"""Offline invariants for pick export and phase correction."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
pytest.importorskip("torch")
pytest.importorskip("h5py")
from evaluate_picks import timing
from export_picks import STAGES
from train_pick_act import manifest
from train_pick_v8c import PHASES, SELECTED, endpoint_fit, phases, template


def test_pick_split_is_the_plan_not_the_placement_holdout(tmp_path):
    val = [6, 11, 27, 30, 36]
    rows = [dict(trial=i, split="validation" if i in val else "train") for i in range(1, 51)]
    audit = tmp_path/"audit.json"
    audit.write_text(json.dumps(dict(episodes=rows)))
    _, train, held, _ = manifest(tmp_path)
    assert len(train) == 45 and held == val and not set(train).intersection(held)
    rows[5]["split"] = "train"
    audit.write_text(json.dumps(dict(episodes=rows)))
    with pytest.raises(ValueError):
        manifest(tmp_path)


def test_phase_horizon_never_crosses_episode_and_routes_only_xy():
    names = ["push_out", "push_clear", "grasp_above", "handover"]
    forecast = phases(np.array([STAGES.index(s) for s in names]))
    assert forecast[0,:4].tolist() == [PHASES.index(s) for s in names]
    assert np.all(forecast[-1,1:] == -100)
    routes = {p["name"]:p["routes"] for p in template()["phases"] if "routes" in p}
    assert routes.pop("back_above") == {"x":["X"]}
    assert routes == {s:{"y":["D"]} for s in SELECTED}


def test_robust_y_fit_limits_early_different_push_geometry():
    uv = np.random.default_rng(42).uniform(.2, .5, (45,2))
    y = 416 + uv[:,0] - uv[:,1]
    first = y.copy()
    first[:5] -= 10
    coef, err = endpoint_fit(uv,first)
    assert err[:5].min() > 9.5 and err[5:].mean() < .2
    assert np.allclose(coef[0]+uv@coef[1:],y,atol=.3)
    with pytest.raises(ValueError):
        endpoint_fit(np.ones_like(uv),y)


def test_jaw_midpoint_requires_three_ticks_and_preserves_early_closure():
    jaw = np.r_[np.full(13,39.3), np.full(13,90.), np.full(12,50.)]
    jaw[2:4] = 90.
    assert timing(jaw,10,30) == dict(open_delay=3,close_delay=-4)
    assert timing(np.full_like(jaw,90.),10,30)["close_delay"] is None
