"""Synthetic CPU-only tests of E4 contrasts, archived E2 replay, and outputs."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for root in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(root))

from roll_jepa.e4 import evaluate as ev

HELD = [6, 11, 27, 30, 36]


def records(task):
    rows = []
    for m, value in zip(ev.MODELS, (4, 7, 3, 2, 1)):
        for seed in ev.SEEDS:
            for i, trial in enumerate(HELD):
                row = dict(task=task, model=m, seed=seed, trial=trial, **dict.fromkeys(ev.METRICS, 0.))
                error = value + (i + seed - 42 if m == "E4-C" else 0)
                row["push_y_mae_mm"] = error
                if task == "pick":
                    row.update(reach_delay_frames=-error, reach_abs_delay_frames=error)
                rows.append(row)
    return rows


@pytest.mark.parametrize("task,key", [("place", "push_y_mae_mm"), ("pick", "reach_abs_delay_frames")])
def test_matched_seeds_and_paired_trial_intervals(task, key):
    result = ev.summarize(records(task)[::-1], HELD)
    assert result["primary"] == key
    delta = result["delta"]
    assert {k: d[key]["mean"] for k, d in delta.items()} == {
        "E4-0": 3., "E4-A": -1., "E4-B": -2., "E4-C": 0.,
        "E4-A_minus_E4-0": -4., "E4-B_minus_E4-A": -1., "E4-C_minus_E4-B": 2.,
    }
    direct = delta["E4-C_minus_E4-B"][key]
    assert direct["by_trial"] == [0., 1., 2., 3., 4.]
    assert direct["by_seed"] == [1., 2., 3.]
    assert direct["ci95"] == pytest.approx([.8, 3.2])
    assert ("reach_miss" in result["E2"]) == (task == "pick")


def test_missing_event_omits_only_affected_timing_contrasts():
    rows = records("pick")
    rows[-1].update(reach_delay_frames=None, reach_abs_delay_frames=None, reach_miss=1)
    result = ev.summarize(rows, HELD)
    key, delta = result["primary"], result["delta"]
    assert result["E4-C"][key]["n"] == 14
    assert result["E4-C"]["reach_miss"]["mean"] == pytest.approx(1/15)
    assert delta["E4-C"][key] is None and delta["E4-C_minus_E4-B"][key] is None
    assert delta["E4-B_minus_E4-A"][key] is not None
    assert delta["E4-C_minus_E4-B"]["reach_miss"]["mean"] == pytest.approx(1/15)
    report = ev.markdown(dict(place=ev.summarize(records("place"), HELD), pick=result))
    assert "14/15" in report and "E4-A−E4-0" in report and "E4-C−E4-B" in report
    assert "**伸爪绝对时差 / 拍**" in report and "**推送转折窗 Y MAE / mm**" in report


def test_incomplete_pairs_and_inconsistent_detections_fail():
    rows = records("pick")
    for broken in (rows[:-1], rows+[rows[0]], rows[:-1]+rows[:1]):
        with pytest.raises(ValueError, match="five models"):
            ev.summarize(broken, HELD)
    rows[0]["reach_miss"] = 1
    with pytest.raises(ValueError, match="Inconsistent"):
        ev.summarize(rows, HELD)


def test_cli_separates_baseline_and_prompted_observations(tmp_path, monkeypatch):
    # A fake checkpoint per label. Only E4 inputs should pass through episode().
    class FakeModel:
        def __init__(self, path, task, device):
            assert device == "cpu"
            base = path.is_relative_to(ev.E2)
            self.label = "E2" if base else path.parents[2].name
            self.config = dict(experiment=self.label, seed=int(path.parent.name.split("_")[-1]),
                               variant="roll", steps=4000, train_trials=[1], validation_trials=HELD,
                               events_sha256="ok", manifest_sha256="ok", design_sha256="ok", e2_sha256="ok")

        def episode(self, run, trial, ep):
            assert self.label != "E2" and run == tmp_path and trial in HELD
            return ev.MODELS.index(self.label), ep["state"]

        def from_features(self, x, state):
            assert x == ev.MODELS.index(self.label)
            return torch.zeros(30, 16, 7), None

    episode = dict(x=0, state=0, y=torch.zeros(30, 16, 7))
    historical = dict.fromkeys(ev.METRICS, "0")
    historical.update(policy_sha256="ok", push_tick="15",
                      prediction_sha256=hashlib.sha256(episode["y"].numpy().tobytes()).hexdigest())
    previous = {(task, s, t): historical for task in ev.SOURCES for s in ev.SEEDS for t in HELD}
    monkeypatch.setattr(ev, "history", lambda: previous)
    monkeypatch.setattr(ev, "manifest", lambda task: (None, [dict(trial=t) for t in HELD], HELD))
    monkeypatch.setattr(ev, "split", lambda *args: ([1], HELD))
    monkeypatch.setattr(ev, "episodes", lambda *args: dict.fromkeys(HELD, episode))
    monkeypatch.setattr(ev, "sha256", lambda path: "ok")
    monkeypatch.setattr(ev, "measure", lambda *args: (15, dict.fromkeys(ev.METRICS, 0.)))
    monkeypatch.setattr(ev, "ReplayPolicy", FakeModel)
    monkeypatch.setitem(sys.modules, "roll_jepa.e4.policy", SimpleNamespace(
        Replay=FakeModel, check_pair=lambda a, b: (a.config, b.config)))
    monkeypatch.setattr(ev, "configure_logging", lambda *args, **kw: SimpleNamespace(info=lambda *a: None))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(sys, "argv", ["evaluate", str(tmp_path)])
    ev.main()
    out = tmp_path / "eval"
    assert json.loads((out / "summary.json").read_text())["pick"]["E4-B"]["reach_miss"]["mean"] == 0
    assert "E4-C−E4-B" in (out / "README.md").read_text()
    for table, n in (("per_trial.csv", 150), ("profiles.csv", 4500)):
        with (out / table).open() as stream:
            assert sum(1 for _ in csv.DictReader(stream)) == n
    with pytest.raises(SystemExit):
        ev.main()
