"""Acceptance tests on archived values. No simulator, camera or control session."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from ppo import live
from v5_dual.route import turn
from v5_dual.servo import confirm_close
from v10_dual_p13.archive import events, read_start, read_survey
from v10_dual_p13.controller import prepare
from v10_dual_p13.frames import DESCENT_BIAS_MM
from v10_dual_p13.gui import sequence, session
from v10_dual_p13.gui.window import Window
from v10_dual_p13.paired import PAIR, paired_path
from v10_dual_p13.policy import Policy
from v10_dual_p13.replay import replay

RUN = Path(
    "output/ppo/v10_dual_p0/20261227_165442_313481_v10_gui/20261227_165515_224735_AF4_BE4_pick"
)
HERE = Path(__file__).resolve().parent
POSITIVE = json.loads((HERE / "archived_gate_vectors.json").read_bytes())


@pytest.fixture(scope="module")
def net():
    return Policy()


@pytest.fixture(scope="module")
def trace(net):
    return replay(RUN, net)["predictions"]


@pytest.fixture(scope="module")
def plan(net):
    cfg, _, profile = live.settings()
    survey = read_survey(RUN, ("AF4", "BE4"), net)
    return prepare(cfg, survey, read_start(RUN), profile)


def test_z_calibration_is_from_actual_old_transmissions_only():
    samples = json.loads((HERE.parent / "pick_tracking.json").read_bytes())["samples"]
    all_errors = []
    for r in samples:
        d = Path("output/ppo") / r["order"]
        assert d.name.startswith("20261225_")
        path = d / "pick_evidence/after_descent.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["feedback_sha256"]
        assert hashlib.sha256((d / "live.jsonl").read_bytes()).hexdigest() == r["log_sha256"]
        feedback = json.loads(path.read_bytes())["verified_feedback"]
        last = next(
            t
            for t in reversed(events(d))
            if t["kind"] == "command" and t["t"] <= feedback["captured_at"]
        )
        assert feedback["tcp_pose"][2] * 1000 == r["settled_z_mm"]
        assert last["pose"][2] * 1000 == r["target_z_mm"]
        all_errors.append(r["settled_z_mm"] - r["target_z_mm"])
    assert len(all_errors) == 6
    assert DESCENT_BIAS_MM == (max(all_errors) + min(all_errors)) / 2


def test_af4_feedback_network_and_alignment_guard_are_real(trace, plan):
    logged = [t for t in events(RUN) if t["kind"] == "v10_rgb"]
    assert len(logged) == len(trace) == 6
    for recorded, new in zip(logged, trace):
        for key in ("memory", "hidden_norm", "recurrent_mm", "raw_mm"):
            np.testing.assert_array_equal(new[key], recorded[key])
        np.testing.assert_array_equal(recorded["pick_rim"]["rim_uv"], new["pick_rim"]["rim_uv"])
        np.testing.assert_allclose(
            recorded["control_mm"][:2], new["pick_rim"]["p0_xy_mm"], atol=1e-6
        )
        if new["k"] == 0:
            np.testing.assert_array_equal(recorded["control_mm"], new["control_mm"])
        if new["k"] == 2:
            h = plan.planes.height_mm(0, 2, np.asarray(recorded["after_inference_pose"]))
            assert new["confirmation_height_mm"] == h
            assert h > 0.32
            assert new["control_mm"][2] == recorded["raw_mm"][2] < -0.30
            assert not new["frame_confirmation_only"]
            assert not confirm_close(new["control_mm"], h)
            assert np.linalg.norm(recorded["control_mm"][:2]) > 0.48
    assert np.linalg.norm(trace[3]["control_mm"][:2]) == pytest.approx(0.677818, abs=1e-5)
    assert np.linalg.norm(trace[5]["control_mm"][:2]) == pytest.approx(0.485978, abs=1e-5)


def test_feedforward_scope_reference_and_existing_bounds(plan, trace):
    z = plan.planes.flange_m.copy()
    assert z[0, 2] * 1000 == pytest.approx(220.32)
    for t in trace:
        k = t["k"]
        q = t["flange_pose_m_rad"].copy()
        params = [0, k, q, t["bounded_mm"], turn("AF4")]
        old = plan.planes.correction(*params)
        new = plan.planes.correction(*params, straight_pick=True)
        assert old["descent_bias_mm"] == 0
        assert new["descent_bias_mm"] == (DESCENT_BIAS_MM if k == 1 else 0)
        np.testing.assert_array_equal(old["target_xy_m"], new["target_xy_m"])
        if k != 1:
            assert new["target_z_m"] == old["target_z_m"]
        else:
            h = q[2] * 1000 - z[0, 1] * 1000
            expected = np.clip(h + t["bounded_mm"][2] - DESCENT_BIAS_MM, -0.26, 0.26)
            assert new["target_z_m"] * 1000 == pytest.approx(220.32 + expected)
            assert 220.06 - 1e-9 <= new["target_z_m"] * 1000 <= 220.58 + 1e-9
        dest = [1, k, q, t["bounded_mm"], turn("BE4")]
        a = plan.planes.correction(*dest)
        b = plan.planes.correction(*dest, straight_pick=True)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(plan.planes.flange_m, z)


@pytest.mark.parametrize("part", [3, 4, 6])
def test_early_pair_preserves_endpoint_and_no_return_leg(part):
    rows = events(RUN)
    data = [r for r in rows if r["kind"] == "command" and r["k"] == part]
    record = next(r for r in rows if r["kind"] == "p0_pair" and r["k"] == part)
    start = np.asarray(data[0]["measured_q"])
    previous = start.copy()
    previous[PAIR] = record["previous_rad"]
    knots = np.asarray([r["q"] for r in data])
    lead = 7 if part == 3 else 4
    _, paired, path = paired_path(previous, start, knots, lead=lead)
    np.testing.assert_array_equal(paired[:, 1:5], knots[:, 1:5])
    np.testing.assert_allclose(path[-1], knots[-1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        path[lead + 1 :, PAIR],
        np.tile(knots[-1, PAIR], (len(path) - lead - 1, 1)),
        rtol=0,
        atol=1e-12,
    )


class AtGraspBoundary(Exception):
    """The next live action would be close_and_lift. Stop before entering it."""


def check_dispatch(rows, stop):
    it = iter(rows)
    current = None
    arm = Mock()

    def observe(stage, k):
        nonlocal current
        current = next(it)
        assert stage == 0 and k == current["k"]
        return np.asarray(current["control_mm"] if "control_mm" in current else current["raw_mm"])

    arm.observe.side_effect = observe
    arm.height_mm.side_effect = lambda stage, k: current["confirmation_height_mm"]
    arm.close_and_lift.side_effect = AtGraspBoundary()
    with pytest.raises(stop) as exc:
        sequence.staged_cycle(arm, Mock(), Mock())
    assert next(it, None) is None
    arm.return_loaded.assert_not_called()
    arm.insert_release_press.assert_not_called()
    if stop is ValueError:
        assert str(exc.value) == "close_not_confirmed"
        arm.close_and_lift.assert_not_called()
        arm.retry.assert_called_once_with(0)
    else:
        arm.close_and_lift.assert_called_once_with()
        arm.retry.assert_not_called()
    return arm


def test_real_order_never_reaches_grip(trace):
    check_dispatch(trace, ValueError)


@pytest.mark.parametrize("record", POSITIVE, ids=[v["archive"].split("/")[-2] for v in POSITIVE])
def test_original_accepted_trace_reaches_pre_grip_boundary(record):
    # Existing simulator logs only. Test the shared state machine, not P3 vision or physics.
    arm = check_dispatch(record["decisions"], AtGraspBoundary)
    assert [entry.args[1] for entry in arm.correct.call_args_list] == (
        [0, 1, 2] if record["refined"] else [0, 1]
    )


def test_decision_shows_post_inference_sample_without_connecting(trace):
    sample = trace[3]
    original = next(
        e for e in events(RUN) if e.get("label") == sample["label"] and e["kind"] == "v10_rgb"
    )
    fields = {k: original[k] for k in ("label", "part", "k", "pose", "after_inference_pose")}
    fields.update(
        {k: sample[k] for k in ("raw_mm", "control_mm", "confirmation_height_mm", "pick_rim")}
    )
    log = object.__new__(session.PanelIO)
    log.rig = Mock()
    ui = Mock(stopping=False)
    with (
        patch.object(session.Station, "record"),
        patch.object(session, "snapshots", return_value={}),
        patch.object(session, "emit") as emit,
    ):
        session.PanelIO.record(log, "v10_rgb", **fields)
        event = emit.call_args.kwargs
        assert event["checked_z"] == 1000 * original["after_inference_pose"][2]
        Window.receive(ui, dict(kind="decision", **event))
        notes = [r.args[0] for r in ui.note.call_args_list]
        assert any("0.678" in line and "0.403" in line for line in notes)
        assert any("推理后" in line and f"{event['checked_z']:.3f}" in line for line in notes)
