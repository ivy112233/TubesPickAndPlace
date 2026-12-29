"""Only archived RGB, feedback logs, numeric checks and static path checks."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from ppo import live
from ppo.motion import JOINT_RATE, LOCAL_SPEED
from ppo.policy_io import ga
from ppo.spline import PERIOD
from v5_dual.servo import confirm_close
from v10_dual_p17.archive import events, read_start, read_survey, rgb
from v10_dual_p17.controller import prepare
from v10_dual_p17.gui.planning import select_order
from v10_dual_p17.gui.protocol import DEFAULT_ARCHIVE
from v10_dual_p17.paired import PAIR, paired_path
from v10_dual_p17.pick_optics import REFERENCE
from v10_dual_p17.policy import YAW, History, Policy
from v10_dual_p17.replay import replay

V = DEFAULT_ARCHIVE
PAIR_ID = ("AF5", "BE4")


@pytest.fixture(scope="module")
def net():
    return Policy()


@pytest.fixture(scope="module")
def plan(net):
    cfg, _, profile = live.settings()
    return prepare(cfg, read_survey(V, PAIR_ID, net), read_start(V), profile)


@pytest.fixture(scope="module")
def frames(net):
    return replay(V, net)["predictions"]


def test_original_features_and_no_false_promotion(frames):
    original = [z for z in events(V) if z["kind"] == "v10_rgb"]
    assert len(frames) == len(original) == 6
    for row, prior in zip(frames, original, strict=True):
        for key in ("raw_mm", "memory", "recurrent_mm", "hidden_norm"):
            np.testing.assert_array_equal(row[key], prior[key])
        assert row["raw_mm"][2] == row["control_mm"][2]
        assert json.loads(ga.encode(row))["pick_rim"]["rim_uv"]
    for row in (frames[3], frames[5]):
        assert not row["frame_confirmation_only"]
        assert not row["network_confirmation_only"]
        assert np.linalg.norm(row["control_mm"][:2]) > 0.154
    assert frames[0]["control_mm"][0] < 0 < frames[0]["control_mm"][1]


def test_original_windows_held():
    assert confirm_close(np.array([0.154, 0, 0.30]), -0.32)
    for x, z, h in [(0.15401, 0, 0), (0, 0.30001, 0), (0, 0, 0.32001)]:
        assert not confirm_close(np.array([x, 0, z]), h)


def test_calibration_only_uses_archived_lifts():
    assert len(REFERENCE["anchors"]) == 4
    for r in REFERENCE["anchors"]:
        d = Path("output/ppo") / r["order"]
        assert json.loads((d / "io.json").read_bytes())["lift_confirmed"]
        assert (
            hashlib.sha256((d / "pick_evidence/after_descent.png").read_bytes()).hexdigest()
            == r["sha256"]
        )
        assert "AF5" not in d.name


def test_fixed_pre_grip_reference_and_height_calibrated_approach(plan, frames):
    eye = plan.optics
    for row in (frames[3], frames[5]):
        height = 1000 * row["flange_pose_m_rad"][2]
        point = eye.intersect(eye.close_uv, height)
        np.testing.assert_allclose(eye.pixel(point, height), eye.close_uv, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            row["pick_rim"]["search_axis_uv"], eye.close_uv, rtol=0, atol=1e-10
        )
        assert row["pick_rim"]["reference"] == "pre_grip_uv"
        np.testing.assert_allclose(row["pick_rim"]["axis_uv"], eye.close_uv, rtol=0, atol=1e-10)
        expected = eye.intersect(row["pick_rim"]["rim_uv"], height) - point
        np.testing.assert_allclose(row["control_mm"][:2], expected, rtol=1e-6, atol=1e-8)
    for row in (frames[2], frames[4]):
        assert row["pick_rim"]["reference"] == "approach_uv"
        np.testing.assert_allclose(row["pick_rim"]["axis_uv"], eye.approach_uv, rtol=0, atol=1e-10)


def test_failed_lip_fit_never_substitutes_an_easy_decision(plan, net):
    with patch("v10_dual_p17.pick_optics.wrist.find_mouth", side_effect=ValueError("no rim")):
        actor = History(net, plan.order)
        e = next(z for z in events(V) if z.get("label") == "pick_03_K2" and z["kind"] == "v10_rgb")
        with pytest.raises(ValueError, match="no rim"):
            plan.decision(
                actor,
                np.array(e["pose"]),
                2,
                rgb(V / "pick_03_K2_wrist.png"),
                rgb(V / "pick_03_K2_side.png"),
            )


def test_no_pick_adjustment_after_policy_handoff(plan, net):
    # Exercise the interface on archived paired images, not a placement score.
    a = History(net, plan.order)
    a.handoff()
    with (
        patch.object(plan.optics, "measure", side_effect=AssertionError("pick estimator in placement")),
        patch.object(plan.place, "measure", return_value={"xy_mm": np.array([0.24, -0.09])}),
    ):
        z = plan.decision(
            a,
            read_start(V).pose,
            1,
            rgb(V / "pick_02_K1_wrist.png"),
            rgb(V / "pick_02_K1_side.png"),
        )
    np.testing.assert_array_equal(z["control_mm"][:2], np.asarray([0.24, -0.09], dtype=np.float32))
    assert z["raw_mm"][2] == z["control_mm"][2]
    assert z["fine"] == "field_join" and z["pick_rim"] is None


def test_rotated_source_does_not_use_vertical_reference(net):
    cfg, _, profile = live.settings()
    survey = read_survey(V, PAIR_ID, net)
    source = next(s for s in YAW if s[0] == "A" and YAW[s] != 0 and survey.inventory["A"][s[1:]])
    selected = select_order(survey, (source, "BE4"))
    p = prepare(cfg, selected, read_start(V), profile)
    assert p.optics is None


def test_pair_preserves_endpoint_and_other_axes():
    logged = [z for z in events(V) if z["kind"] == "command"]
    for k in range(1, 7):
        prev = np.asarray([z["q"] for z in logged if z["k"] == k - 1][-1])
        part = [z for z in logged if z["k"] == k]
        rest = np.array(part[0]["measured_q"])
        # Exercise the interpolator with the archived vector endpoints.
        knots = np.array([z["q"] for z in part])
        origin, new, path = paired_path(prev, rest, knots)
        np.testing.assert_array_equal(new[:, 1:5], knots[:, 1:5])
        np.testing.assert_array_equal(origin[1:5], rest[1:5])
        np.testing.assert_allclose(path[-1], knots[-1], rtol=0, atol=1e-14)
        assert np.max(abs(path[0, PAIR] - prev[PAIR])) / PERIOD <= JOINT_RATE[LOCAL_SPEED] + 1e-7
        assert np.max(abs(path[0] - rest)) / PERIOD <= JOINT_RATE[LOCAL_SPEED] + 1e-7
        if k in (2, 3, 4):
            assert np.all(path[0, PAIR] >= prev[PAIR])


def test_no_impossible_bridge():
    rows = [z for z in events(V) if z["kind"] == "command"]
    with pytest.raises(ValueError, match="slew"):
        paired_path(
            np.array(rows[0]["q"]),
            np.array(rows[-1]["measured_q"]),
            np.array([r["q"] for r in rows[-8:]]),
        )


def test_gui_records_commanded_and_measured_changes(monkeypatch, frames, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from v5_dual.station import Station
    from v10_dual_p17.gui import session

    emit = Mock()
    saved = Mock()
    monkeypatch.setattr(session, "emit", emit)
    monkeypatch.setattr(Station, "record", saved)
    io = object.__new__(session.PanelIO)
    io.rig = SimpleNamespace(out=tmp_path)
    snap = frames[3]
    io.record(
        "v10_rgb",
        pose=snap["flange_pose_m_rad"],
        after_inference_pose=snap["flange_pose_m_rad"],
        **snap,
    )
    assert emit.call_args.kwargs["network_norm"] == pytest.approx(
        np.linalg.norm(snap["raw_mm"][:2])
    )
    assert emit.call_args.kwargs["control_norm"] == pytest.approx(
        np.linalg.norm(snap["control_mm"][:2])
    )
    obs = [e for e in events(V) if e["kind"] == "command" and e["k"] == 2]
    target = 1000 * (np.array(obs[-1]["q"]) - obs[0]["measured_q"])[PAIR]
    measured = 1000 * (np.array(obs[-1]["measured_q"]) - obs[0]["measured_q"])[PAIR]
    io.record(
        "p0_response", k=2, segment_name="micro", requested_mrad=target, observed_mrad=measured
    )
    emit.assert_called_with("pair_response", k=2, target=target.tolist(), feedback=[0.0, 0.0])
    assert saved.call_count == 2


def test_unchanged_actor_and_guard_boundaries():
    from v10_dual_p17.fingerprint import identity

    from v10_dual.fingerprint import identity as original

    baseline, current = original(), identity()
    for group in ("weights", "v5", "station"):
        assert baseline[group] == current[group]
    for f in ("policy.py", "survey.py", "press.py", "profile.json", "bridge.py", "geometry.py"):
        assert current["v10"][f] == baseline["v10"][f]
    # Only the place authorization moves to loaded OBS3. Pin every other
    # dispatch in the same order, including the previous P1 alignment import.
    expected = Path("v10_dual/gui/sequence.py").read_text(encoding="utf8")
    expected = expected.replace("from v5_dual.workflow import align", "from ..alignment import align")
    expected = expected.replace("arm, pause, progress", "arm, authorize_place, progress")
    expected = expected.replace('pause("loaded", "align", arm)', 'authorized_pair = authorize_place(arm)')
    expected = expected.replace(
        '    pause("aligned", "insert", arm)\n'
        '    progress("insert", "执行浅插、松爪、上撤、闭指和竖直按压")\n'
        '    arm.insert_release_press()',
        '    progress("align", "下降后已完成末段纠偏。停稳复拍，复核通过将自动浅插。")\n'
        '    arm.insert_release_press(authorized_pair=authorized_pair)',
    )
    assert expected == Path(__file__).resolve().parents[1].joinpath("gui", "sequence.py").read_text(encoding="utf8")
