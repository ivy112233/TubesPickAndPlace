"""Stage isolation and ordered, causal feedback routing for multi-stage ACT."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
pytest.importorskip("h5py")
torch = pytest.importorskip("torch")

from evaluate_multistage import handoff_metrics, load_stage, metrics
from multistage_fsm import PlacementFSM, CONFIRM, TIMEOUT
import placement_inference_worker as worker
from relative_tcp import valid_labels
from train_multistage import (ACT, CAMERAS, HORIZON, NAME, STAGES, V2_NAME, V2_STAGES,
                              stage_episode, stage_slice, stage_spec)
from train_placement import transition_points
from tube_box_transfer.policy.multistage import StationTrialV2, push_progress
from ensemble_reset import reset_ensemble


@pytest.mark.parametrize("stage", list(STAGES))
def test_interval_end_and_padded_chunks_are_stage_local(stage):
    ticks = dict(carry=0, open=11, retreat_open=14, push=27, clear=42)
    first, end_event = STAGES[stage]
    # At observation end-1 the label already carries the next stage's command.
    n = ticks["clear"] + 1
    xy = np.zeros((n, 7), dtype="f")
    xy[:, 6] = np.arange(n) / 1000
    episode = dict(qpos=xy, action=xy, **{c: np.arange(n) for c in CAMERAS})
    segment = stage_episode(episode, ticks, stage)
    length = ticks[end_event] - ticks[first] - 1
    assert len(segment["action"]) == length
    assert segment[CAMERAS[0]][0] == ticks[first]
    chunks = segment["relative_chunks"]
    assert chunks.shape == (length, HORIZON, 7)
    assert np.max(chunks[:, :, 6]) == xy[ticks[end_event]-2, 6]
    assert len(valid_labels(segment)) == length*(length+1)//2
    with pytest.raises(ValueError):
        stage_slice({**ticks, end_event: ticks[first]+1}, stage)


def fsm():
    pose = dict(yz_mm=[290, 113], quat=[0., 0., 0., 1.])
    ref = dict(coef_mm=[[300, 400], [0, 0], [0, 0]], release=pose,
               contact=dict(pose, yz_mm=[233, 124]))
    return PlacementFSM(ref, [150, 150])


def feed(machine, n, y, z, jaw, center=None):
    for _ in range(n):
        machine.step(machine.last_tick+1, [300, y, z], [0, 0, 0, 1], jaw, center)
    return machine.stage


def test_feedback_order_and_peak_after_switch():
    m = fsm()
    assert feed(m, 30, 400, 124, 40, [150, 150]) == "carry"
    assert feed(m, 20, 290, 113, 52) == "open"
    assert feed(m, CONFIRM["open"], 290, 113, 89) == "reposition"
    assert feed(m, 30, 233, 124, 40) == "reposition"  # Must observe closing first.
    feed(m, 3, 180, 124, 3)
    assert feed(m, 25, 233, 124, 40) == "push"
    assert feed(m, 4, 397.5, 124, 40, [160, 150]) == "push"
    assert feed(m, 2, 397.5, 124, 40, [150, 150]) == "push"
    assert feed(m, 2, 397.5, 124, 40, None) == "push"
    assert feed(m, 3, 397.5, 124, 40, [150, 150]) == "clear"
    # The controller was still moving forwards when the visual decision fired.
    assert feed(m, 3, 400, 124, 40) == "clear"
    assert feed(m, 10, 356, 124, 40) == "done"
    assert feed(m, 1, 290, 113, 52) == "done"


def test_feedback_breaks_and_timeout_latch_stop():
    m = fsm()
    assert m.step(1, [300, 290, 113], [0, 0, 0, 1], 52) == "stopped"
    assert feed(m, 40, 290, 113, 52) == "stopped"
    m = fsm()
    assert feed(m, TIMEOUT["carry"]+1, 230, 113, 52) == "stopped"
    assert m.reason == "timeout_carry"
    m = fsm()
    assert feed(m, 1, np.nan, 113, 52) == "stopped"


def test_ensemble_excludes_padding():
    err = np.zeros((60, HORIZON, 7))
    err[..., 1] = .002
    err[np.arange(60)[:, None] + np.arange(HORIZON) >= 60] = 99
    scores = metrics(err, "push")
    assert scores["endpoint_axis_mm"] == pytest.approx(2.)
    assert scores["xyz8_mm"] == pytest.approx(2./3.)


def test_position_ramp_rejoins_push_without_altering_predictions():
    route = np.array(["reposition"] + ["push"]*16)
    targets = np.zeros((17, 3))
    targets[1:, 1] = .008
    before = targets.copy()
    report = handoff_metrics(targets, targets, route)
    assert report["direct"]["first_mm"] == pytest.approx(8.)
    assert report["ramp"]["max_mm"] == pytest.approx(1.)
    assert handoff_metrics(targets, targets, route[:10]) is None
    np.testing.assert_array_equal(targets, before)


def test_reject_wrong_stage_and_single_policy_worker(monkeypatch):
    meta = dict(kind="act", config=ACT, action_representation="relative_tcp", stage_spec={"stage": "push"},
                audit_sha256="x", train_trials=[2], validation_trials=[1], segments_sha256="x")
    def fake(path):
        return None, None, meta
    monkeypatch.setattr(worker, "load_checkpoint", fake)
    with pytest.raises(ValueError, match="FSM"):
        worker.load_model("act-relative", Path("push.pt"))
    monkeypatch.setattr("evaluate_multistage.load_checkpoint", fake)
    with pytest.raises(ValueError, match="mismatched"):
        load_stage(Path("push.pt"), "carry", meta)


def test_v2_first_close_belongs_only_to_reposition():
    ticks = dict(carry=0, open=37, retreat_open=44, close_command=65, close=66,
                 push=85, clear=104, wait_for_box_to_settle=122)
    actions = np.zeros((130, 7), dtype="f")
    actions[:36, 6] = .050
    actions[36:65, 6] = .090
    actions[72:, 6] = .040
    actions[121:, 6] = .01
    ep = dict(qpos=actions.copy(), action=actions, **{c: np.arange(130) for c in CAMERAS})
    carry, reposition, push = [stage_episode(ep, ticks, name, V2_STAGES) for name in V2_STAGES]
    assert (carry["transition_tick"], carry["transition_axis"]) == (36, 6)
    assert carry[CAMERAS[0]][-1] == 64 and reposition[CAMERAS[0]][0] == 65
    np.testing.assert_allclose(carry["relative_chunks"][-1, :, 6], .09)
    assert reposition["relative_chunks"][0, 0, 6] == 0
    assert "transition_tick" not in reposition
    assert push["transition_tick"] == 19 and push["transition_axis"] == 1
    assert push[CAMERAS[0]][-1] == 120
    np.testing.assert_allclose(push["relative_chunks"][-1, :, 6], .04)
    points = transition_points(np.random.default_rng(42), {1: carry}, [1], 16)
    assert points[:2] == [(1, 36)]*2
    actions[62, 6] = 0
    with pytest.raises(ValueError, match="opening"):
        stage_episode(ep, ticks, "carry", V2_STAGES)


def test_v2_push_features_are_causal_and_paired_with_the_right_weights():
    y = np.array([233., 280., 300., 297., 271.])
    obs = push_progress(y, np.maximum.accumulate(y), 301.)
    for i in range(len(y)):
        np.testing.assert_allclose(obs[i], push_progress(y[i], y[:i+1].max(), 301.))
    assert obs[2, 1] == 0 and obs[3, 1] > 0
    v2 = dict(name=V2_NAME, segments_sha256="new",
              reuse=dict(stage="push", name=V2_NAME, segments_sha256="original"))
    assert stage_spec(v2, "carry")["events"] == ["carry", "close_command"]
    assert stage_spec(v2, "push")["segments_sha256"] == "original"
    assert stage_spec(v2, "push", True)["segments_sha256"] == "new"
    assert "progress" in stage_spec(v2, "push", True)
    with pytest.raises(ValueError, match="requires V2"):
        stage_spec(dict(name=NAME), "push", True)


def test_v2_offline_and_live_push_aggregation_match():
    rng = np.random.default_rng(123)
    y = rng.normal(0, .012, (80, 50))
    measured = np.arange(80)*.001+.232
    expected = measured + reset_ensemble(StationTrialV2.push_offsets(y))
    trial = StationTrialV2.__new__(StationTrialV2)
    plans = []
    for t, anchor in enumerate(measured):
        plan = np.zeros((50, 8))
        plan[:, 1] = y[t] + anchor
        plans.append((t, plan))
        target = trial.aggregate_push(t, plans[-50:], [0, anchor], np.zeros(8))
        assert target[1] == pytest.approx(expected[t], abs=1e-10)
