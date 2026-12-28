"""Synthetic, offline checks for paired command-clock transition evaluation."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for folder in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(folder))

from roll_jepa import e1_eval as ev


def test_last_push_is_on_command_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(ev.metrics, "PLACEMENTS", tmp_path)
    (tmp_path / "trial").mkdir()
    (tmp_path / "trial/stages.csv").write_text("source_stamp_ns,stage\n20,open\n60,clear\n")
    times = np.arange(100)
    labels = np.zeros((100, 16, 7))
    labels[20:90, 0, 6] = .09
    row = dict(source="trial", stage_ticks={"push_clear": 59})
    for task in ("place", "pick"):
        assert ev.command_window(task, row, times, labels) == 58
    row["stage_ticks"]["push_clear"] = 15
    with pytest.raises(ValueError, match="Incomplete"):
        ev.command_window("pick", row, times, labels)


@pytest.mark.parametrize("task,sign", [("place", 1), ("pick", -1)])
def test_directed_peak_is_difference_of_maxima_and_window_is_half_open(task, sign):
    y = np.zeros(130)
    y[40] = 5 * sign
    y[42] = 4 * sign
    y[98:] = 10
    err = np.zeros((130, 3))
    err[25, 2] = -3
    err[42, 1] = 2 * sign
    err[54, 1] = sign
    err[[24, 55]] = 100
    result = ev.transition(task, 40, y, err, dict(grasp=88, close_on_box=125))
    assert result["peak_signed_mm"] == 1
    assert result["push_y_mae_mm"] == pytest.approx(.1)
    assert result["push_z_mae_mm"] == pytest.approx(.1)
    err[40, 1] = -3 * sign
    err[42, 1] = 0
    result = ev.transition(task, 40, y, err, dict(grasp=88, close_on_box=125))
    assert result["peak_signed_mm"] == -1
    assert result["peak_abs_mm"] == 1


def test_reach_timing_requires_three_samples_before_close():
    y = np.zeros(130)
    y[95:] = 10
    err = np.zeros((130, 3))
    err[87:89, 1] = 3
    err[90:95, 1] = 2
    err[95:100, 1] = -10
    stages = dict(grasp=88, close_on_box=120)
    assert ev.transition("pick", 40, y, err, stages)["reach_delay_frames"] == 5
    err[95:118, 1] = -10
    assert ev.transition("pick", 40, y, err, stages)["reach_delay_frames"] is None


@pytest.mark.parametrize("challenger", ["E1", "shuffle"])
def test_valid_pairs_bootstrap_over_episodes_and_no_missing_event_imputation(challenger):
    held = [1, 18, 27, 35, 45]
    rows = []
    for model in ("E0", challenger):
        for seed in ev.SEEDS:
            for idx, trial in enumerate(held):
                values = {k: 0. for k in ev.LABELS}
                values[ev.PRIMARY] = (idx + seed - 42) * (model == challenger)
                rows.append(dict(task="place", model=model, seed=seed, trial=trial, **values))
    rows[-1]["jaw_delay_frames"] = None
    result = ev.summarize(rows, held, challenger)
    assert result["delta"][ev.PRIMARY]["mean"] == 3.
    assert result["delta"][ev.PRIMARY]["by_trial"] == [1., 2., 3., 4., 5.]
    assert result["delta"][ev.PRIMARY]["by_seed"] == [2., 3., 4.]
    assert result["delta"]["jaw_delay_frames"] is None
    assert result[challenger]["jaw_delay_frames"]["n"] == 14
    text = ev.markdown({"place": result, "pick": result}, challenger)
    assert f"{challenger}−E0" in text and "14/15" in text
    with pytest.raises(ValueError, match="one paired"):
        ev.summarize(rows + [rows[0]], held, challenger)
