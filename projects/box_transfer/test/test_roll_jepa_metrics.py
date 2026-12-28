import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from ensemble_reset import reset_ensemble
from roll_jepa import metrics


N, OPEN, CLOSE = 64, 21, 43
TIME = np.arange(N) * 10**9 // 30
STEPS = np.arange(N)[:, None] + np.arange(16)
QPOS = np.zeros((N, 7))
ROW = dict(marked_training_frames=N, source="synthetic", stage_ticks=dict(push_clear=13))


def chunks(task, opened=OPEN, closed=CLOSE):
    actions = np.zeros((N, 16, 7), np.float32)
    before, after = (.05, 0.) if task == "place" else (.0393, .05)
    actions[:, :, 6] = np.where(STEPS < opened, before, np.where(STEPS < closed, .09, after))
    return actions


@pytest.fixture
def placement(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "PLACEMENTS", tmp_path)
    folder = tmp_path / ROW["source"]
    folder.mkdir()
    (folder / "stages.csv").write_text(
        f"source_stamp_ns,stage\n{TIME[OPEN]+1},open\n{TIME[49]},clear\n")


def test_dense_and_act_windows_exclude_padding_and_use_distinct_angles():
    truth = chunks("pick")
    truth[:, :, 3] = np.deg2rad(179)
    pred = truth.copy()
    pred[:, :, :2] = [.003, -.004]
    pred[:, :, 3] *= -1
    pred[STEPS >= N] = np.nan
    result = metrics.score("pick", ROW, TIME, truth, pred, QPOS)
    json.dumps(result, allow_nan=False)
    assert result["xyz8_mm"] == pytest.approx(5.)
    assert result["xyz8_p95_mm"] == pytest.approx(5.)
    assert result["xyz8_axis_mm"] == pytest.approx(7/3)
    assert result["act32_axis_mm"] == pytest.approx(7/3)
    assert result["so3_8_deg"] == pytest.approx(2., abs=1.e-5)
    assert result["act32_rotvec_axis_deg"] == pytest.approx(358/3)
    assert result["jaw_oob_rate"] == result["jaw_delay_frames"] == 0


def test_late_starts_count_only_in_dense_metrics_and_bounds_use_all_valid_steps():
    truth = chunks("pick")
    pred = truth.copy()
    pred[-1, 0, 0] = .001
    pred[0, 15, 6] = -.001
    pred[-1, 0, 6] = .091
    result = metrics.score("pick", ROW, TIME, truth, pred, QPOS)
    assert result["xyz8_mm"] == pytest.approx(1 / (STEPS[:, :8] < N).sum())
    assert result["act32_axis_mm"] == result["act32_gripper_mm"] == 0
    assert result["jaw_oob_rate"] == pytest.approx(2 / (STEPS < N).sum())


@pytest.mark.parametrize("task,event,end", [("place", OPEN+1, 48), ("pick", CLOSE, 12)])
def test_event_alignment_matches_act_time_ensemble(placement, task, event, end):
    truth = chunks(task)
    pred = truth.copy()
    pred[:, :, :3] = np.random.default_rng(7).normal(0, .002, (N, 16, 3))
    result = metrics.score(task, ROW, TIME, truth, pred, QPOS)
    mm = np.column_stack([reset_ensemble(pred[:, :, j]) for j in range(3)]) * 1000
    assert result["event_xyz_mm"] == pytest.approx(np.linalg.norm(mm[event]))
    assert result["event_x_mm"] == pytest.approx(abs(mm[event, 0]))
    assert result["push_end_xyz_mm"] == pytest.approx(np.linalg.norm(mm[end]))
    assert result["push_end_y_mm"] == pytest.approx(abs(mm[end, 1]))


@pytest.mark.parametrize("task,delay", [("place", -3), ("pick", 5)])
def test_timing_ignores_two_frame_flicker_and_detects_missed_edges(placement, task, delay):
    truth = chunks(task)
    pred = chunks(task, OPEN-3, CLOSE+5)
    flicker = 9 if task == "place" else 30
    pred[:, :, 6][(STEPS >= flicker) & (STEPS < flicker+2)] = .09 if task == "place" else .05
    result = metrics.score(task, ROW, TIME, truth, pred, QPOS)
    assert result["jaw_delay_frames"] == delay
    assert result["jaw_abs_delay_frames"] == abs(delay)
    pred[:, :, 6] = .05
    missed = metrics.score(task, ROW, TIME, truth, pred, QPOS)
    assert missed["jaw_delay_frames"] is missed["jaw_abs_delay_frames"] is None


def test_invalid_frames_fail_closed():
    truth = chunks("pick")
    pred = truth.copy()
    pred[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        metrics.score("pick", ROW, TIME, truth, pred, QPOS)
    with pytest.raises(ValueError, match="timestamps"):
        metrics.score("pick", ROW, TIME[::-1], truth, truth, QPOS)
