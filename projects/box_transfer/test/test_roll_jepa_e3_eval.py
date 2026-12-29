"""Synthetic E3 pairing and event-detection checks, with no models or hardware."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("h5py")
pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for root in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(root))

from roll_jepa.e3 import evaluate as ev


TRIALS = [6, 11, 27, 30, 36]


def fake_rows(task):
    rows = []
    for label, baseline in zip(ev.MODELS, [1., 2., 3., 4., 7.]):
        for s in ev.SEEDS:
            for i, t in enumerate(TRIALS):
                r = dict(task=task, model=label, seed=s, trial=t, **dict.fromkeys(ev.LABELS, 0.))
                val = i+s-42 if label == "E3-C" else baseline
                r[ev.PRIMARY] = val
                if task == "pick":
                    r.update(reach_abs_delay_frames=val, reach_delay_frames=-val, reach_miss=0)
                rows.append(r)
    return rows


@pytest.mark.parametrize("task,key", [("place", "push_y_mae_mm"), ("pick", "reach_abs_delay_frames")])
def test_episode_pairing_and_direct_gap_contrast(task, key):
    res = ev.summarize(fake_rows(task)[::-1], TRIALS)
    assert res["primary"] == key
    assert res["E3-C"][key]["by_seed"] == [2., 3., 4.]
    assert res["E3-C"][key]["by_trial"] == [1., 2., 3., 4., 5.]
    assert res["delta"]["E3-C"][key]["mean"] == 2.
    assert res["delta"]["C-random"][key]["mean"] == 6.
    direct = res["delta"]["E3-C_minus_C-random"][key]
    assert direct["by_trial"] == [-6., -5., -4., -3., -2.]
    assert direct["by_seed"] == [-5., -4., -3.]
    assert direct["ci95"] == pytest.approx([-5.2, -2.8])
    assert ("reach_miss" in res["E3-A"]) == (task == "pick")


def test_reach_misses_keep_denominator_and_exclude_incomplete_delay_pairs():
    rows = fake_rows("pick")
    for row in rows:
        if row["model"] == "E3-A" or (row["model"] == "E3-C" and row["trial"] == 6 and row["seed"] == 42):
            row.update(reach_delay_frames=None, reach_abs_delay_frames=None, reach_miss=1)
    res = ev.summarize(rows, TRIALS)
    key = res["primary"]
    assert res["E3-C"][key]["n"] == 14
    assert res["E3-A"][key]["mean"] is None
    assert res["E3-C"]["reach_miss"]["mean"] == pytest.approx(1/15)
    assert res["delta"]["E3-A"]["reach_miss"]["mean"] == 1.
    assert res["delta"]["E3-C"][key] is None
    assert res["delta"]["E3-C_minus_C-random"][key] is None
    assert res["delta"]["C-random"][key] is not None
    place = ev.summarize(fake_rows("place"), TRIALS)
    summary = dict(place=place, pick=res)
    json.dumps(summary, allow_nan=False)
    report = ev.markdown(summary)
    assert "14/15" in report and "未检出 (0/15)" in report
    assert "**伸爪绝对时差 / 拍**" in report and "**推送转折窗 Y MAE / mm**" in report


def test_reject_duplicate_missing_and_inconsistent_records():
    rows = fake_rows("pick")
    for broken in (rows[:-1], rows+[rows[-1]], rows[:-1]+rows[:1]):
        with pytest.raises(ValueError, match="five models"):
            ev.summarize(broken, TRIALS)
    rows[-1]["reach_miss"] = 1
    with pytest.raises(ValueError, match="Inconsistent"):
        ev.summarize(rows, TRIALS)


def test_e2_baseline_checks_prediction_digest_and_metrics():
    previous = dict(policy_sha256="m", prediction_sha256="p", push_tick="400", value="1.25")
    ev.check_baseline(previous, "m", 400, {"value": 1.25}, "p")
    with pytest.raises(ValueError, match="bytes"):
        ev.check_baseline(previous, "m", 400, {"value": 1.25}, "other")
    with pytest.raises(ValueError, match="Historical"):
        ev.check_baseline(previous, "m", 400, {"value": 1.4}, "p")
