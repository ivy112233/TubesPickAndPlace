"""AF5 to BE5. Stop at a mocked Station.pick with no gripper or arm."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import hashlib
import json

import numpy as np
import pytest
import torch

from v10_dual_p13.tests.test_p5 import dispatch as before
from v10_dual_p14.archive import events, rgb
from v10_dual_p14.capture import still_result, witness
from v10_dual_p14.policy import Policy
from v10_dual_p14.replay import replay
from v10_dual_p14.tests import test_p10
from v10_dual_p14.tests.test_p5 import dispatch

ORDER = Path("output/ppo/v10_dual_p13/20261228_215810_434505_v10_gui/20261228_215840_108258_AF5_BE5_pick")
AG5 = "20261228_003830_363350_AG5_BF3_pick"


def read(p):
    return json.loads(p.read_bytes())


@pytest.fixture(scope="module")
def case():
    net = Policy()
    a, b = test_p10.PairFiles(), test_p10.PairFiles()
    with patch.object(test_p10, "ORDER", ORDER):
        old = before(ORDER, net, review=a)
        new = dispatch(ORDER, net, review=b)
    return old, new, a, b, net


def test_two_original_pairs_advance_only_to_station_pick(case):
    old, new, a, b, _ = case
    assert not read(ORDER / "io.json")["jaw_requests"]
    assert old["branch"] == "close_not_confirmed" and old["pick_calls"] == 0
    assert a.rows[-1]["reason"] == "no_shared_reference"
    assert a.rows[-1]["closest"]["worst_mm"] == pytest.approx(.432068, abs=1e-6)
    assert new["branch"] == "Station.pick" and new["pick_calls"] == 1
    assert new["static_grip_check"] and new["cell_valid"]
    assert not new["jaw_sent"] and not new["hardware_operated"] and new["physical_result"] is None
    assert new["steps"].count("retry") == 1 and new["point_tests"] == [False, False]
    for key in ("steps", "images", "paired_capture", "pose_xy_mm", "pose_z_mm", "point_tests"):
        assert old[key] == new[key]
    assert a.count == b.count == 5 and a.labels == b.labels == ["pick_still_01", "pick_still_02"]
    assert torch.equal(b.before, b.arm.before_k2.hidden)
    assert torch.equal(b.after, b.arm.actor.hidden)
    assert not b.arm.review_at_rest()
    match = b.rows[-1]
    assert match["confirmed"] and match["reason"] == "matched"
    assert [m["reference"] for m in match["matches"]] == [AG5]
    np.testing.assert_allclose(match["matches"][0]["left_right_mm"],
                               [[.1066, .1258], [.0924, .1032]], atol=.00006)

    assert match["method"] == "same_plane_d415" and match["prior_closest"] == a.rows[-1]["closest"]


def test_unaltered_recurrent_readings_and_image_pixels(case):
    _, _, _, b, net = case
    r = replay(ORDER, net)
    assert not r["hardware_operated"] and not r["source_io"]["grip_attempted"]
    assert r["closed_loop_outcome"] is None and r["counts"] == [6, 0]
    assert r["source_error"].endswith("close_not_confirmed")
    assert r["still_review"]["matches"] == b.rows[-1]["matches"]
    assert r["still_review"]["method"] == "same_plane_d415"
    raw = [e for e in events(ORDER) if e["kind"] in ("v10_rgb", "pick_still_frame")]
    assert len(raw) == 8
    for old, after in zip(raw, r["predictions"] + r["still_frames"], strict=True):
        for key in ("label", "raw_mm", "control_mm", "hidden_norm", "memory", "recurrent_mm", "bounded_mm"):
            np.testing.assert_array_equal(after[key], old[key])
        if after["k"] == 2:
            assert after["rgb_sha256"] == old["rgb_sha256"]
            np.testing.assert_array_equal(after["pick_rim"]["rim_uv"], old["pick_rim"]["rim_uv"])
        if old["kind"] == "pick_still_frame":
            prior = old["pick_capture"]
            for key in ("registered_mm", "errors_mm"):
                for ref, val in prior[key].items():
                    np.testing.assert_array_equal(after["pick_capture"][key][ref], val)
        else:
            assert "same_plane_mm" not in (after["pick_capture"] or {})


def test_preclose_references_are_separate_verified_carries(case):
    from v10_dual_p14.capture import HELD

    eye = case[3].arm.plan.optics
    assert {r["id"] for r in HELD} == {AG5, "20261227_184830_244933_AE4_BE4_pick"}
    active = read(ORDER / "config_snapshot.json")["station"]
    for ref in HELD:
        f = Path(ref["folder"])
        assert f.name == ref["id"] and f.name[:22] < ORDER.name[:22]
        for key, digest in ref["sha256"].items():
            assert hashlib.sha256((f / key).read_bytes()).hexdigest() == digest
        cfg = read(f / "config_snapshot.json")["station"]
        for key in ("weights", "station", "v5"):
            assert active[key] == cfg[key]
        for name in ("station_alignment.json", "pick_reference.json", "policy.py"):
            assert active["v10"][name] == cfg["v10"][name]
        result = read(f / "io.json")
        assert result["grip_attempted"] and result["contact_confirmed"] and result["lift_confirmed"]
        assert result["contact"]["outcome"] == "likely_held"
        assert result["loaded_obs3"] and result["lift_confirmation"] == ref["support"] == "d415"
        image = f / "pick_evidence/after_descent.png"
        w = rgb(image)
        z = read(image.with_suffix(".json"))["verified_feedback"]["tcp_pose"][2] * 1000
        assert z == ref["z_mm"] and abs(z - 220.320) <= .320
        rim = eye.measure(w, z, 0., np.zeros(2), bank_seed=True)
        np.testing.assert_allclose(rim["rim_uv"], ref["rim_uv"], rtol=0, atol=1.e-10)
        for height in (z, 220.056, 220., 220.640):
            verify = witness(w, rim, eye, height, at_rest=True)
            np.testing.assert_array_equal(verify["stationary_offsets_px"], ref["stationary_offsets_uv"])
            np.testing.assert_allclose(verify["same_plane_mm"][ref["id"]], 0., atol=1.e-10)
        # The same readout remains sensitive to a displacement of the mouth.
        for direction in ([-2., 0.], [2., 0.], [0., 2.], [0., -2.]):
            shifted = dict(rim, rim_uv=np.asarray(rim["rim_uv"]) + direction)
            verify = witness(w, shifted, eye, z, at_rest=True)
            assert np.min(np.linalg.norm(verify["same_plane_mm"][ref["id"]], axis=1)) > .154


def test_same_result_on_fixed_crop_without_changing_live_fit(case):
    # Sensitivity check only. The application never chooses the best of two crops.
    b = case[3]
    eye = b.arm.plan.optics
    for row in b.rows[:2]:
        z = row["pose"][2] * 1000
        w = rgb(ORDER / (row["label"] + "_wrist.png"))
        alt = eye.measure(w, z, 0., np.zeros(2), bank_seed=True)
        readout = witness(w, alt, eye, z, at_rest=True)
        assert max(np.linalg.norm(readout["same_plane_mm"][AG5], axis=1)) <= .154


@pytest.mark.parametrize("frame", [0, 1])
@pytest.mark.parametrize("side", [0, 1])
def test_one_side_boundary_and_reference_identity(case, frame, side):
    b = case[3]
    views, z = b.arm.pick_views, b.rows[-1]["stopped_height_mm"]
    rows = deepcopy(b.rows[:2])
    values = rows[frame]["pick_capture"]["same_plane_mm"]
    values[AG5][side] = [.154, 0.]
    assert still_result(views, rows, z)["confirmed"]
    values[AG5][side] = [np.nextafter(.154, np.inf), 0.]
    bad = still_result(views, rows, z)
    assert not bad["confirmed"] and bad["reason"] == "no_shared_reference"
    assert bad["same_plane_closest"]["reference"] == AG5
    other, = set(values) - {AG5}
    values[other][side] = [0., 0.]
    assert not still_result(views, rows, z)["confirmed"]
    values[other][1-side] = [0., 0.]
    assert not still_result(views, rows, z)["confirmed"]


def test_preserve_legacy_pair_and_reject_inconsistent_assignments(case):
    b = case[3]
    views, z = b.arm.pick_views, b.rows[-1]["stopped_height_mm"]
    rows = deepcopy(b.rows[:2])
    refs = [r["pick_capture"]["registered_mm"] for r in rows]
    ref1, ref2 = list(refs[0])[:2]
    refs[1][ref1] = [[.01, 0.], [.01, 0.]]
    for key in (None, ref2):
        if key is not None:
            refs[0][key] = [[.01, 0.], [.01, 0.]]
        check = still_result(views, rows, z)
        assert not check["confirmed"] and check["reference_disagreement"]
    refs[0][ref1] = refs[1][ref1]
    check = still_result(views, rows, z)
    assert check["confirmed"] and "method" not in check
    assert [r["reference"] for r in check["matches"]] == [ref1]
    rows = deepcopy(b.rows[:2])
    del rows[0]["pick_capture"]["same_plane_mm"]
    assert not still_result(views, rows, z)["confirmed"]


def test_fresh_pairs_model_z_stopped_height_and_both_channels(case):
    b = case[3]
    past, pair, z = b.arm.pick_views, b.rows[:2], b.rows[-1]["stopped_height_mm"]
    for absent in ([], pair[:1], pair[::-1], pair + pair):
        assert still_result(past, absent, z)["reason"] == "missing_pair"
    assert still_result(past, pair, None)["reason"] == "missing_stop"
    for sign in (1, -1):
        assert still_result(past, pair, sign*.320001)["reason"] == "height_or_z"
        for i in (0, 1):
            for channel in (0, 1):
                for stale in [pair[1-i], *past]:
                    t = deepcopy(pair)
                    t[i]["rgb_sha256"][channel] = stale["rgb_sha256"][channel]
                    assert still_result(past, t, z)["reason"] == "reused_exposure"
            t = deepcopy(pair)
            t[i]["pick_capture"] = None
            assert still_result(past, t, z)["reason"] == "finger_edges"
            t = deepcopy(pair)
            t[i]["confirmation_height_mm"] = sign*.320001
            assert still_result(past, t, z)["reason"] == "height_or_z"
            t = deepcopy(pair)
            t[i]["raw_mm"][2] = sign*.300001
            assert still_result(past, t, z)["reason"] == "height_or_z"


@pytest.mark.parametrize("stop", range(5))
def test_interrupt_during_review_ends_before_station_pick(case, stop):
    source = test_p10.PairFiles(abort=stop)
    with patch.object(test_p10, "ORDER", ORDER), pytest.raises(InterruptedError, match="operator stop"):
        dispatch(ORDER, case[-1], review=source)
    assert not source.arm.review_at_rest()
    assert not source.arm.gate.closed


def test_original_moved_before_grasp_is_still_enforced(case):
    from ppo.motion import TOL

    b = case[3]
    assert test_p10.interlock(b, np.zeros(3)) == "boundary"
    for axis, drift in enumerate((.002, .002, 2*TOL)):
        for sign in (-1, 1):
            assert test_p10.interlock(b, sign*np.eye(3)[axis]*drift) == "Moved before grasp"


def test_removing_only_supported_carry_prevents_grip(case):
    from v10_dual_p14 import capture
    b = case[3]
    old_refs = [r for r in capture.HELD if r["id"] != AG5]
    with patch.object(capture, "HELD", old_refs):
        verdict = still_result(b.arm.pick_views, b.rows[:2], b.rows[-1]["stopped_height_mm"])
    assert not verdict["confirmed"] and verdict["reason"] == "no_shared_reference"


def test_station_pair_events_are_json_not_jaw_events(case):
    from io import StringIO
    from unittest.mock import Mock
    from v10_dual_p14.gui import session
    from v10_dual_p14.gui.window import Window

    panel = object.__new__(session.PanelIO)
    panel.stream = StringIO()
    panel.rig = Mock()
    with patch.object(session, "snapshots", return_value={}), patch.object(session, "emit") as emit:
        for row in case[3].rows:
            panel.record(**row)
    log = [json.loads(s) for s in panel.stream.getvalue().splitlines()]
    assert [r["kind"] for r in log] == ["pick_still_frame", "pick_still_frame", "pick_still_result"]
    assert log[-1]["method"] == "same_plane_d415"
    assert log[-1]["prior_closest"]["worst_mm"] == pytest.approx(.432068, abs=1.e-6)
    ui = Mock(stopping=False)
    ui.show_still_review.side_effect = lambda result, replay: Window.show_still_review(ui, result, replay=replay)
    ui.show_capture.side_effect = lambda result, replay: Window.show_capture(ui, result, replay=replay)
    for event in emit.call_args_list:
        data = dict(kind=event.args[0], **event.kwargs)
        Window.receive(ui, json.loads(json.dumps(data, allow_nan=False)))
    notes = "\n".join(r.args[0] for r in ui.note.call_args_list)
    assert "同平面候选 0.125823 mm" in notes and "同平面双指复核" in notes and AG5 in notes
    assert "已请求抓取闭爪" not in notes and "等待工位闭爪检查" in notes
