"""Check P11 against AF4 field files. No transport, hardware or plant model."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
from v5_dual.policy import station_rgb
from v10_dual_p10.tests.test_p5 import dispatch as previous
from v10_dual_p15 import controller
from v10_dual_p15.archive import events
from v10_dual_p15.capture import STILL_LABELS, calibrated_review, frame_hashes, still_result
from v10_dual_p15.policy import Policy
from v10_dual_p15.replay import replay, _corrected_stop
from v10_dual_p15.tests.test_p5 import dispatch
from v10_dual_p15.tests.test_p6 import images
from v10_dual_p15.tests.test_p10 import ORDER as FIXTURE, interlock

ORDER = Path("output/ppo/v10_dual_p10/20261227_235812_455536_v10_gui/20261228_000041_476045_AF4_BF3_pick")
P3 = Path("output/ppo/v10_dual_p3/20261227_184654_911437_v10_gui/20261227_184830_244933_AE4_BE4_pick")


class PostFiles:
    """An explicit negative (old views) or test-only image pair from a DIFFERENT run."""
    def __init__(self, *, reuse=False, abort=None):
        self.reuse = reuse
        self.abort = abort
        self.count = 0
        self.labels, self.rows = [], []

    def connect(self, io, arm, start):
        assert not self.rows and start["parent"] == "pick_06_K2"
        assert start["after_correction"] and not start["first_stop"]
        self.start, self.arm, self.anchor = start, arm, arm.current
        self.before = arm.before_k2.hidden.clone()
        self.after = arm.actor.hidden.clone()
        assert len(arm.pick_views) == 3 and arm.after_pick_correction

        def stationary(anchor):
            assert anchor is self.anchor
            idx = self.count
            self.count += 1
            if idx == self.abort:
                raise InterruptedError("offline stop")
            assert idx < 5
            return anchor

        def photo(label, state):
            idx = len(self.labels)
            assert state is self.anchor and label == STILL_LABELS[idx]
            self.labels.append(label)
            path, name = (ORDER, ("pick_05_K2", "pick_06_K2")[idx]) if self.reuse else (FIXTURE, label)
            w, s = images(path, name)
            pair = station_rgb(cv2.cvtColor(w, cv2.COLOR_RGB2BGR), s)
            assert frame_hashes(*pair) == frame_hashes(w, s)
            return pair

        def record(kind, **row):
            self.rows.append(dict(kind=kind, **row))

        io.stationary, io.photo, io.record = stationary, photo, record


def compare(net):
    a, b = previous(ORDER, net), dispatch(ORDER, net)
    assert a["branch"] == "close_not_confirmed" and b["branch"] == "new_stills_required"
    assert a["pick_calls"] == b["pick_calls"] == 0
    assert a["point_tests"] == [False, True, False]
    assert a["steps"].count("retry") == a["steps"].count("correct_0_2") == 1
    assert a["steps"][-1] == "correct_0_2" and len(a["images"]) == 7
    assert a["paired_capture"] is None and a["static_grip_check"] and a["cell_valid"]
    assert {**a, "branch": b["branch"]} == b
    bad, good = PostFiles(reuse=True), PostFiles()
    n, p = [dispatch(ORDER, net, review=f) for f in (bad, good)]
    for z, f in ((n,bad), (p,good)):
        assert z["steps"] == a["steps"] and z["images"] == a["images"]
        assert not z["jaw_sent"] and not z["hardware_operated"]
        assert tuple(f.labels) == STILL_LABELS and f.count == 5
        assert [e["kind"] for e in f.rows] == ["pick_still_frame"]*2 + ["pick_still_result"]
        assert torch.equal(f.before, f.arm.before_k2.hidden)
        assert torch.equal(f.after, f.arm.actor.hidden)
        assert not f.arm.review_at_rest()
    assert n["branch"] == "close_not_confirmed" and n["pick_calls"] == 0
    assert bad.rows[-1]["reason"] == "reused_exposure"
    assert p["branch"] == "Station.pick" and p["pick_calls"] == 1, good.rows[-1]
    assert good.rows[-1]["reason"] == "matched" and good.rows[-1]["confirmed"]
    return a, b, n, p, bad, good


@pytest.fixture(scope="module")
def net():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    return Policy()


@pytest.fixture(scope="module")
def run(net):
    return compare(net)


def test_only_post_correction_review_is_new(run, net):
    r = replay(ORDER, net)
    assert not r["source_io"]["grip_attempted"] and r["source_error"].endswith("close_not_confirmed")
    assert not r["first_review"] and not r["still_frames"] and not r["still_review"]
    assert r["counts"] == [7,0] and r["closed_loop_outcome"] is None
    last = r["correction_review"]
    assert last["parent"] == "pick_06_K2" and not last["recorded"] and last["fresh_count"] == 0
    np.testing.assert_allclose([last["fixed_mm"],last["calibrated_mm"],last["height_mm"]],
                               [.183166,.141909,-.103], atol=6e-7,rtol=0)
    good = run[-1]
    assert interlock(good, np.zeros(3)) == "boundary"
    for delta in .002*np.eye(3):
        for sign in (-1,1):
            assert interlock(good, sign*delta) == "Moved before grasp"


def test_already_successful_correction_stays_direct(net):
    a, b = previous(P3, net), dispatch(P3, net)
    assert a == b and b["branch"] == "Station.pick" and b["point_tests"] == [True, True]
    assert b["steps"].count("correct_0_2") == 1 and b["pick_calls"] == 1
    assert not replay(P3, net)["correction_review"]


@pytest.mark.parametrize("idx", range(5))
def test_stationary_interrupt_propagates(net, idx):
    f = PostFiles(abort=idx)
    with pytest.raises(InterruptedError, match="offline stop"):
        dispatch(ORDER,net,review=f)
    assert f.count == idx+1 and not f.arm.review_due
    assert all(row["kind"] != "pick_still_result" for row in f.rows)


def test_post_correction_cap_outside_existing_limits(net, run):
    s = run[-1]
    last = deepcopy(s.arm.pick_views[-1])
    assert calibrated_review(last) and not calibrated_review(s.arm.pick_views[-2])
    assert not calibrated_review(dict(last, pick_rim=None))
    for sign in (-1,1):
        for edge, value in (("height", .32), ("model", .30), ("xy", .154)):
            row = deepcopy(last)
            if edge == "height":
                row["confirmation_height_mm"] = sign*(value+.000001)
            elif edge == "model":
                row["raw_mm"][2] = row["control_mm"][2] = sign*(value+.000001)
            else:
                row["pick_rim"]["height_xy_mm"] = np.array([sign*(value+.000001), 0.])
            assert not calibrated_review(row)
    original = controller.Prepared.decision

    def outside(*args, **kwargs):
        out = original(*args, **kwargs)
        if out.get("rgb_sha256") == last["rgb_sha256"]:
            out["pick_rim"]["height_xy_mm"] = np.array([.154001, 0.])
        return out

    with patch.object(controller.Prepared, "decision", outside):
        result = dispatch(ORDER, net)
    assert result["branch"] == "close_not_confirmed" and not result["pick_calls"]
    assert result["steps"] == run[0]["steps"]


def test_same_run_cannot_supply_two_new_pairs(run):
    _, _, _, _, old, new = run
    past = new.arm.pick_views
    fresh = new.rows[:2]
    z = new.rows[-1]["stopped_height_mm"]
    assert still_result(past, [], z)["reason"] == "missing_pair"
    assert still_result(past, fresh[:1], z)["reason"] == "missing_pair"
    assert still_result(past, fresh, None)["reason"] == "missing_stop"
    assert still_result(past, fresh, .320001)["reason"] == "height_or_z"
    for i in (0,1):
        for channel in (0,1):
            for ref in [old.rows[i], fresh[1-i], *past]:
                test = deepcopy(fresh)
                test[i]["rgb_sha256"][channel] = ref["rgb_sha256"][channel]
                assert still_result(past, test, z)["reason"] == "reused_exposure"
        for field in ("height", "z", "edges"):
            test = deepcopy(fresh)
            if field == "z":
                test[i]["raw_mm"][2] = -.300001
            elif field == "height":
                test[i]["confirmation_height_mm"] = -.320001
            else:
                test[i]["pick_capture"] = None
            assert not still_result(past, test, z)["confirmed"]
        for side in (0,1):
            test = deepcopy(fresh)
            for val in test[i]["pick_capture"]["registered_mm"].values():
                val[side] = [.154001, 0.]
            assert still_result(past, test, z)["reason"] == "no_shared_reference"
    test = deepcopy(fresh)
    for i in range(2):
        for j, val in enumerate(test[i]["pick_capture"]["registered_mm"].values()):
            val[:] = np.full((2,2), 0. if i == j else 1.)
    assert still_result(past, test, z)["reason"] == "no_shared_reference"


def test_replay_scopes_images_to_the_selected_stop(net, run):
    rows = events(ORDER)
    r = replay(ORDER,net)
    v = [x for x in r["predictions"] if x["k"] == 2]
    old = run[-2]
    start = dict(kind="pick_still_start", **old.start)
    assert _corrected_stop(rows,v) == (calibrated_review(v[-1]),None)
    for change in ({"parent": "pick_05_K2"}, {"after_correction": False}):
        assert _corrected_stop(rows+[dict(start,**change)]+old.rows,v)[1] is None
    for boundary in ("command","segment","v10_rgb","pick_still_start","correction"):
        event = {"kind": "v10_rgb", "part": 1, "k": 0} if boundary == "v10_rgb" else {"kind": boundary}
        _, seq = _corrected_stop(rows+[start,old.rows[0],event]+old.rows,v)
        assert len(seq) == 1
    assert _corrected_stop([e for e in rows if e["kind"] != "correction"], v) == (None,None)
    assert _corrected_stop(rows+[start]+old.rows*2,v)[1] == old.rows
    from v10_dual_p15.archive import rgb

    def archived(path):
        return rgb(path.with_name(path.name.replace("pick_still_01", "pick_05_K2")
                                      .replace("pick_still_02", "pick_06_K2")))

    with patch("v10_dual_p15.replay.events",return_value=rows+[start]+old.rows), \
            patch("v10_dual_p15.replay.rgb",archived):
        test = replay(ORDER,net)
    assert test["correction_review"]["recorded"] and len(test["still_frames"]) == 2
    assert test["still_review"]["reason"] == "reused_exposure" and not test["still_review"]["confirmed"]

def test_p1_on_first_descent_can_also_review(net,run):
    # Counterfactual only. Inject AF4's terminal optical result at the *first*
    # descent's recheck, retaining the P3 case's actual model Z and height.
    rows = events(P3)
    last = next(e for e in rows if e["kind"] == "v10_rgb" and e["label"] == "pick_04_K2")
    ref = run[-1].arm.pick_views[-1]
    last["rgb_sha256"] = frame_hashes(*images(P3, last["label"]))
    last["control_mm"][:2] = ref["control_mm"][:2]
    real = controller.Prepared.decision

    def recheck(*args, **kwargs):
        d = real(*args, **kwargs)
        if d.get("rgb_sha256") == last["rgb_sha256"]:
            d["control_mm"][:2] = ref["control_mm"][:2]
            d["pick_rim"]["height_xy_mm"] = ref["pick_rim"]["height_xy_mm"]
        return d

    with patch.object(controller.Prepared, "decision", recheck), \
            patch("v10_dual_p15.tests.test_p5.events",return_value=rows):
        result = dispatch(P3,net)
    assert result["point_tests"] == [True, False] and result["branch"] == "new_stills_required"
    assert result["pick_calls"] == 0 and "retry" not in result["steps"]


def test_live_explanation_is_not_a_grip(run):
    from io import StringIO
    from unittest.mock import Mock
    from v10_dual_p15.gui import session
    panel = object.__new__(session.PanelIO)
    panel.rig = Mock()
    panel.stream = StringIO()
    f = run[-1]
    row = dict(f.arm.pick_views[-1], q=f.anchor.q,pose=f.anchor.pose,
               after_inference_pose=f.anchor.pose,correction_review=calibrated_review(f.arm.pick_views[-1]))
    with patch.object(session, "snapshots", return_value={}), patch.object(session, "emit") as send:
        panel.record("correction",stage=0,k=2)
        panel.record("v10_rgb",**row)
    a,b = [m.kwargs["message"] for m in send.call_args_list[:2]]
    assert "尚未闭爪" in a and "末段微调复检" in b and "待原位复拍两组" in b
    assert "0.183166" in b and "0.141909" in b and "correction_review" in panel.stream.getvalue()
