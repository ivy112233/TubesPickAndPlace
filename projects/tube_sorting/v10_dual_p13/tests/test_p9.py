"""P9 first-stop review. Recorded files only. No real I/O or plant dynamics."""
from copy import copy, deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import torch
from ppo import live
from v5_dual.servo import confirm_close
from v10_dual_p8.tests.test_p5 import dispatch as dispatch8

from v10_dual_p13 import controller
from v10_dual_p13.archive import events, read_start, read_survey, rgb
from v10_dual_p13.capture import CAL, STILL_LABELS, calibrated_review as first_review, still_result
from v10_dual_p13.gui import session
from v10_dual_p13.pick_optics import REFERENCE
from v10_dual_p13.policy import History, Policy
from v10_dual_p13.replay import replay
from v10_dual_p13.tests.test_p5 import dispatch, AE4
from v10_dual_p13.tests.test_p6 import images
from v10_dual_p13.tests.test_p8 import ORDER as AE4_BD4

ORDER = Path("output/ppo/v10_dual_p8/20261227_223554_780051_v10_gui/20261227_223625_392378_AF5_BF3_pick")
REF = "20261215_164745_789734_G4_E4"


def inspect_first(folder, net):
    """For diagnosis only. The first K2 never counts as a new still."""
    cfg, _, profile = live.settings()
    start = read_start(folder)
    import json
    pair = tuple(json.loads((folder / "config_snapshot.json").read_bytes())["pair"])
    plan = controller.prepare(cfg, read_survey(folder, pair, net), start, profile)
    actor = History(net, plan.order, low=plan.planes.low)
    for row in events(folder):
        if row["kind"] != "v10_rgb":
            continue
        k, pose = row["k"], np.array(row["pose"])
        source = images(folder, row["label"])
        if k == 2:
            break
        plan.decision(actor, pose, k, *source)
    probe = []
    saved = actor.hidden.clone()
    for seed in (False, True):
        d = plan.decision(copy(actor), pose, k, *source, at_rest=True, bank_seed=seed)
        d["confirmation_height_mm"] = plan.planes.height_mm(0, 2, np.array(row["after_inference_pose"]))
        probe.append(dict(label=row["label"], **d))
        np.testing.assert_array_equal(saved, actor.hidden)
    return SimpleNamespace(**locals())


@pytest.fixture(scope="module")
def net():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return Policy()


@pytest.fixture(scope="module")
def af(net):
    return inspect_first(ORDER, net)


def test_p8_failure_and_p9_stops_at_first_k2(net):
    a = dispatch8(ORDER, net)
    b = dispatch(ORDER, net, first_stop=True)
    assert a["branch"] == "close_not_confirmed" and a["steps"].count("retry") == 1
    assert a["point_tests"] == [False, False] and not a["paired_capture"]["confirmed"]
    assert b["branch"] == "new_stills_required" and "retry" not in b["steps"]
    assert b["images"] == a["images"][:4] and b["point_tests"] == [False]
    assert b["static_grip_check"] and b["cell_valid"]
    assert b["pick_calls"] == a["pick_calls"] == 0
    assert not b["jaw_sent"] and not b["hardware_operated"]


def test_full_archive_no_borrowing_a_retry_or_invented_closure(net):
    historical = replay(ORDER, net)
    assert historical["counts"] == [6, 0] and historical["source_error"].endswith("close_not_confirmed")
    assert not historical["source_io"]["grip_attempted"]
    assert historical["still_review"] is None and historical["still_frames"] == []
    assert not historical["first_review"]["recorded"] and not historical["first_review"]["fresh_count"]
    first, second = [v for v in historical["predictions"] if v["k"] == 2]
    for r, old, new, v in ((first, .357, .046, 406.963), (second, .262, .104, 409.417)):
        assert np.linalg.norm(r["control_mm"][:2]) == pytest.approx(old, abs=.00051)
        rim = r["pick_rim"]
        assert np.linalg.norm(rim["height_xy_mm"]) == pytest.approx(new, abs=.00051)
        assert rim["height_axis_uv"][1] == pytest.approx(v, abs=.001)
        assert not r["frame_confirmation_only"]
    assert first_review(first)["parent"] == "pick_03_K2"
    assert second["confirmation_height_mm"] == pytest.approx(-.350)
    assert first_review(second) is None


def test_geometric_reference_uses_individual_heights_and_keeps_original_aim(af):
    eye = af.plan.optics
    refs = REFERENCE["anchors"]
    assert len(refs) == 4 and all("AF5" not in r["order"] for r in refs)
    line = np.mean([eye.intersect(r["uv"], r["z_mm"]) for r in refs], axis=0)
    np.testing.assert_array_equal(line, eye.close_line_mm)
    for r in refs:
        np.testing.assert_allclose(eye.intersect(eye.pixel(line, r["z_mm"]), r["z_mm"]), line)
    a, b = af.probe
    np.testing.assert_array_equal(a["pick_rim"]["rim_uv"], af.row["pick_rim"]["rim_uv"])
    for key in ("raw_mm", "recurrent_mm", "hidden_norm", "memory"):
        np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a[key], af.row[key])
    np.testing.assert_array_equal(a["control_mm"], af.row["control_mm"])
    assert b["pick_rim"]["fit"] == "reference_zero_prior"
    np.testing.assert_allclose(b["pick_rim"]["hint_uv"], eye.close_uv)
    np.testing.assert_allclose(b["pick_rim"]["actor_hint_uv"], a["pick_rim"]["hint_uv"])
    # Preserve the original half-contrast measurements as a separate baseline.
    from v10_dual_p9.capture import witness as previous
    for d, prior, current in (
        (a, [.1567, .0183], [.1656, .0138]), (b, [.1388, .0396], [.1467, .0086])
    ):
        legacy = previous(af.source[0], d["pick_rim"], eye, af.pose[2] * 1000, at_rest=True)
        for cap, target in ((legacy, prior), (d["pick_capture"], current)):
            residual = np.linalg.norm(cap["registered_mm"][REF], axis=1)
            np.testing.assert_allclose(residual, target, atol=.00012)
    # No alternate search or selection of a more favorable sample.
    assert a["rgb_sha256"] == b["rgb_sha256"]
    assert still_result([a], [b], .146)["reason"] == "missing_pair"


def test_bank_fit_keeps_actor_identity_radius(af):
    eye = af.plan.optics
    values = af.probe[1]["pick_rim"]
    displaced = np.array(values["actor_hint_uv"]) + [values["pitch_px"], 0]
    with patch("v10_dual_p13.pick_optics.wrist.find_mouth",
               return_value={"pixel_uv": displaced.tolist(), "confidence": 1}) as find:
        with pytest.raises(ValueError, match="identity-preserving"):
            eye.measure(af.source[0], af.pose[2] * 1000, 0., np.zeros(2), bank_seed=True)
    find.assert_called_once()


def test_first_stop_uses_original_bounds_no_model_only_grant(af):
    v = deepcopy(af.probe[0])
    assert first_review(v)
    assert first_review(dict(v, pick_rim=None)) is None
    assert first_review(dict(v, control_mm=np.zeros(3))) is None
    # Use the exact float64 boundaries for this numerical contract. A float32
    # model value stored as 0.3000000119 must not be rounded down for the gate.
    v["raw_mm"] = v["raw_mm"].astype(float)
    v["raw_mm"][2] = np.float32(.30)
    assert first_review(v) is None
    for sign in (-1, 1):
        for excess in (0, 1.e-6):
            for index in range(3):
                bounds = np.array([.154, .30, .32])
                bounds[index] += excess
                v["pick_rim"]["height_xy_mm"] = np.array([sign * bounds[0], 0.])
                v["raw_mm"][2] = sign * bounds[1]
                v["confirmation_height_mm"] = sign * bounds[2]
                assert bool(first_review(v)) == bool(excess == 0)


def test_p3_original_path_and_p7_first_stop_difference(net):
    assert dispatch(AE4, net)["branch"] == "Station.pick"
    older = dispatch8(AE4_BD4, net)
    current = dispatch(AE4_BD4, net, first_stop=True)
    assert older["branch"] == "Station.pick" and "retry" in older["steps"]
    assert current["branch"] == "new_stills_required" and "retry" not in current["steps"]
    assert current["pick_calls"] == 0


class StopFiles:
    """Replay the first raw pair twice as an explicit duplicate-negative test."""
    def __init__(self, stop_at=None, fixture=False, drift=False):
        self.stop_at = stop_at
        self.fixture = fixture
        self.drift = drift
        self.checks = 0
        self.labels = []
        self.rows = []

    def connect(self, io, arm, start):
        assert start["first_stop"] and start["parent"] == "pick_03_K2"
        self.start = start
        self.arm = arm
        self.anchor = arm.current
        self.pre = arm.before_k2.hidden.clone()
        self.post = arm.actor.hidden.clone()
        assert len(arm.pick_views) == 1 and not arm.capture_confirmed
        original = arm.plan.decision

        def stopped(state):
            assert state is self.anchor
            self.checks += 1
            if self.checks == self.stop_at:
                raise InterruptedError("stop at first review")
            if self.drift and self.checks == 5:
                pose = self.anchor.pose.copy()
                pose[2] += .0002
                return SimpleNamespace(pose=pose)
            return self.anchor

        def photo(label, state):
            assert state is self.anchor
            assert label == STILL_LABELS[len(self.labels)]
            self.labels.append(label)
            return images(ORDER, "pick_03_K2")

        def numerical_fixture(*args, **kw):
            # Synthetic independent IDs isolate ONLY the branch to the station interface.
            # The duplicate negative test above uses real hashes without modification.
            d = original(*args, **kw)
            d["rgb_sha256"] = [f"fixture-{len(self.labels)}-{ch}" for ch in ("w", "s")]
            return d

        def journal(kind, **data):
            assert kind in ("pick_still_frame", "pick_still_result")
            self.rows.append(dict(kind=kind, **data))

        if self.fixture:
            arm.plan.decision = numerical_fixture
        io.stationary, io.photo, io.record = stopped, photo, journal


def test_first_stills_share_final_pose_and_incoming_gru_no_reused_images(net):
    src = StopFiles()
    out = dispatch(ORDER, net, review=src, first_stop=True)
    assert out["branch"] == "close_not_confirmed" and "retry" not in out["steps"]
    assert out["pick_calls"] == 0 and src.labels == list(STILL_LABELS)
    assert src.rows[-1]["reason"] == "reused_exposure"
    assert src.checks == 5 and not src.arm.review_at_rest()
    for view in src.rows[:2]:
        assert view["pick_rim"]["fit"] == "reference_zero_prior"
        for key in ("raw_mm", "memory", "recurrent_mm", "hidden_norm", "rgb_sha256"):
            np.testing.assert_array_equal(view[key], src.arm.pick_views[0][key])
    np.testing.assert_array_equal(src.arm.actor.hidden, src.post)
    np.testing.assert_array_equal(src.arm.before_k2.hidden, src.pre)


@pytest.mark.parametrize("drift", [True, False])
def test_numeric_contract_to_station_boundary_without_transport(net, drift):
    src = StopFiles(fixture=True, drift=drift)
    out = dispatch(ORDER, net, review=src, first_stop=True)
    assert src.rows[-1]["reason"] == ("height_or_z" if drift else "matched")
    if not drift:
        assert [m["reference"] for m in src.rows[-1]["matches"]] == [REF]
    assert out["pick_calls"] == int(not drift) and "retry" not in out["steps"]
    assert not out["jaw_sent"] and not out["hardware_operated"]


def test_one_bad_side_or_frame_prevents_station_grip(af):
    parent, measured = af.probe
    pair = [deepcopy(measured), deepcopy(measured)]
    for i, d in enumerate(pair):
        d.update(label=STILL_LABELS[i], rgb_sha256=[f"fixture-w{i}", f"fixture-s{i}"])
    def check(rows):
        return still_result([parent], rows, .146)
    assert [r["reference"] for r in check(pair)["matches"]] == [REF]
    for i in (0, 1):
        for side in (0, 1):
            t = deepcopy(pair)
            t[i]["pick_capture"]["registered_mm"][REF][side] = [.154001, 0]
            assert check(t)["reason"] == "no_shared_reference"
            t = deepcopy(pair)
            t[i]["rgb_sha256"][side] = parent["rgb_sha256"][side]
            assert check(t)["reason"] == "reused_exposure"
        t = deepcopy(pair)
        t[i]["pick_capture"] = None
        assert check(t)["reason"] == "finger_edges"
        t = deepcopy(pair)
        t[i]["raw_mm"][2] = .300001
        assert check(t)["reason"] == "height_or_z"
        t = deepcopy(pair)
        t[i]["confirmation_height_mm"] = -.320001
        assert check(t)["reason"] == "height_or_z"
        # Each frame has a two-sided match but they are different samples.
        t = deepcopy(pair)
        r = t[i]["pick_capture"]["registered_mm"]
        r[CAL["references"][0]["id"]], r[REF] = r[REF], [[1., 0.], [1., 0.]]
        assert check(t)["reason"] == "no_shared_reference"


def test_operator_stop_before_images_between_them_and_after_them(net):
    for i in (1, 3, 5):
        src = StopFiles(stop_at=i)
        with pytest.raises(InterruptedError, match="stop at first review"):
            dispatch(ORDER, net, review=src, first_stop=True)
        assert len(src.labels) == (i - 1) // 2 and not src.arm.gate.closed


def test_archive_rebuilds_only_first_parent_stills_and_rejects_duplicates(net):
    from v10_dual_p13 import replay as mod
    src = StopFiles()
    dispatch(ORDER, net, review=src, first_stop=True)
    log = events(ORDER)
    idx = next(i for i, e in enumerate(log)
               if e["kind"] == "v10_rgb" and e["label"] == "pick_03_K2")
    journal = log[:idx+1] + [dict(kind="pick_still_start", **src.start)] + src.rows

    def archive(p):
        if p.name.startswith("pick_still"):
            p = p.with_name("pick_03_K2_" + p.name.rsplit("_", 1)[-1])
        return rgb(p)

    with patch.object(mod, "events", return_value=journal), patch.object(mod, "rgb", side_effect=archive):
        result = replay(ORDER, net)
    assert result["counts"] == [4, 0]
    assert result["first_review"]["recorded"] and result["first_review"]["fresh_count"] == 2
    assert result["still_review"]["reason"] == "reused_exposure"
    for a, b in zip(result["still_frames"], src.rows[:2], strict=True):
        assert a["pick_rim"]["fit"] == "reference_zero_prior"
        for k in ("raw_mm", "memory", "hidden_norm", "rgb_sha256"):
            np.testing.assert_array_equal(a[k], b[k])


def test_gui_decision_explains_height_never_reports_a_grip(af):
    panel = object.__new__(session.PanelIO)
    panel.rig = Mock()
    panel.stream = StringIO()
    # Pass the actual pre-serialization decision. Archived JSON has lists and
    # a timestamp already supplied by Station.record, unlike this live boundary.
    row = af.plan.decision(copy(af.actor), af.pose, 2, *af.source)
    row.update(label=af.row["label"], q=np.array(af.row["q"]), pose=af.pose,
               after_inference_pose=np.array(af.row["after_inference_pose"]),
               confirmation_height_mm=af.row["confirmation_height_mm"])
    row["first_review"] = first_review(row)
    with patch.object(session, "snapshots", return_value={}), patch.object(session, "emit") as send:
        panel.record("v10_rgb", **row)
    message = send.call_args_list[0].kwargs["message"]
    assert "首次停稳" in message and "0.046" in message and "待原位复拍" in message
    assert "闭爪" not in message and "first_review" in panel.stream.getvalue()
