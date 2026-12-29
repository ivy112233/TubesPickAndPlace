"""AF4 → BF3. Recorded exposures and feedback only, no device or physics."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import hashlib
import json

import cv2
import numpy as np
import pytest
import torch
from ppo.hardware import Live
from ppo.motion import TOL
from v5_dual.policy import station_rgb
from v10_dual_p9.capture import CAL as OLD_CAL
from v10_dual_p9.tests.test_p5 import dispatch as previous
from v10_dual_p14.archive import events, rgb
from v10_dual_p14.capture import (
    CAL, frame_hashes, stationary_edge, still_result, transition, witness,
)
from v10_dual_p14.gui.window import Window
from v10_dual_p14.policy import Policy
from v10_dual_p14.replay import replay
from v10_dual_p14.tests.test_p5 import dispatch
from v10_dual_p14.tests.test_p6 import images

ORDER = Path("output/ppo/v10_dual_p9/20261227_231649_644580_v10_gui/20261227_231719_451879_AF4_BF3_pick")
H3 = "20261215_184153_878026_H3_D9"


class PairFiles:
    """Feed the original two pairs only after the original second K2."""
    def __init__(self, abort=None):
        self.count = 0
        self.rows = []
        self.labels = []
        self.abort = abort

    def connect(self, io, arm, start):
        self.arm, self.start, self.anchor = arm, start, arm.current
        assert start["parent"] == "pick_05_K2" and not start["first_stop"]
        self.before = arm.before_k2.hidden.clone()
        self.after = arm.actor.hidden.clone()
        log = events(ORDER)
        exposures = [r for r in log if r["kind"] == "pick_still_frame"]
        stop = next(r for r in log if r["kind"] == "pick_still_result")

        def stationary(anchor):
            assert anchor is self.anchor
            i = self.count
            self.count += 1
            if self.abort == i:
                raise InterruptedError("operator stop fixture")
            if i < 4:
                m = exposures[i // 2]
                assert np.array_equal(anchor.pose, m[("pose", "after_inference_pose")[i % 2]])
                assert np.array_equal(anchor.q, m["q"])
            else:
                assert i == 4
                assert arm.plan.planes.height_mm(0, 2, anchor.pose) == stop["stopped_height_mm"]
            return anchor

        def photo(label, state):
            m = exposures[len(self.labels)]
            assert label == m["label"] and state is self.anchor
            self.labels.append(label)
            w, s = images(ORDER, label)
            frames = station_rgb(cv2.cvtColor(w, cv2.COLOR_RGB2BGR), s)
            assert frame_hashes(*frames) == frame_hashes(w, s) == m["rgb_sha256"]
            return frames

        def record(kind, **row):
            self.rows.append(dict(kind=kind, **row))

        io.stationary, io.photo, io.record = stationary, photo, record


def compare(net):
    old, new = PairFiles(), PairFiles()
    a = previous(ORDER, net, review=old)
    b = dispatch(ORDER, net, review=new)
    assert a["branch"] == "close_not_confirmed" and a["pick_calls"] == 0
    assert old.rows[-1]["reason"] == "no_shared_reference"
    assert b["branch"] == "Station.pick" and b["pick_calls"] == 1
    assert b["static_grip_check"] and b["cell_valid"]
    assert not b["jaw_sent"] and not b["hardware_operated"]
    for k in ("steps", "point_tests", "paired_capture", "images", "pose_xy_mm", "pose_z_mm"):
        assert a[k] == b[k]
    assert a["steps"].count("retry") == 1 and a["point_tests"] == [False, False]
    assert new.count == old.count == 5
    assert torch.equal(new.before, new.arm.before_k2.hidden)
    assert torch.equal(new.after, new.arm.actor.hidden)
    assert not new.arm.review_at_rest()
    assert [m["reference"] for m in new.rows[-1]["matches"]] == [H3]
    for u, v in zip(old.rows[:2], new.rows[:2], strict=True):
        for k in ("raw_mm", "memory", "recurrent_mm", "hidden_norm", "control_mm",
                  "bounded_mm", "rgb_sha256", "pose", "q", "confirmation_height_mm"):
            np.testing.assert_array_equal(u[k], v[k])
        for ref in CAL["references"]:
            key = ref["id"]
            np.testing.assert_array_equal(
                u["pick_capture"]["errors_mm"][key], v["pick_capture"]["errors_mm"][key]
            )
    return a, b, old, new


@pytest.fixture(scope="module")
def net():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return Policy()


@pytest.fixture(scope="module")
def run(net):
    return compare(net)


def test_unchanged_network_and_jaw_boundary(run, net):
    a, b, old, new = run
    replayed = replay(ORDER, net)
    assert replayed["counts"] == [6, 0]
    assert replayed["source_error"].endswith("close_not_confirmed")
    assert not replayed["source_io"]["grip_attempted"] and replayed["closed_loop_outcome"] is None
    assert replayed["still_review"]["confirmed"] and not replayed["first_review"]
    assert not json.loads((ORDER / "io.json").read_bytes())["jaw_requests"]
    before = [e for e in events(ORDER) if e["kind"] in ("v10_rgb", "pick_still_frame")]
    after = replayed["predictions"] + replayed["still_frames"]
    assert len(before) == 8
    for u, v in zip(before, after, strict=True):
        for k in ("raw_mm", "recurrent_mm", "control_mm", "bounded_mm", "memory", "hidden_norm"):
            np.testing.assert_array_equal(u[k], v[k])
        if u["k"] == 2:
            assert u["rgb_sha256"] == v["rgb_sha256"]
    assert len(set(v["rgb_sha256"][0] for v in after if v["k"] == 2)) == 4
    assert len(set(v["rgb_sha256"][1] for v in after if v["k"] == 2)) == 4
    for src, expected in [(old, [[.154217, .116124], [.169166, .128130]]),
                          (new, [[.1334, .1006], [.1475, .1173]])]:
        values = [np.linalg.norm(v["pick_capture"]["registered_mm"][H3], axis=1) for v in src.rows[:2]]
        np.testing.assert_allclose(values, expected, atol=(6e-7 if src is old else 5.1e-5), rtol=0)
    for v, fixed in zip(new.rows[:2], replayed["still_frames"], strict=True):
        assert v["pick_capture"]["estimator"] == "moment_1d"
        for k in ("stationary_edges_px", "stationary_offsets_px"):
            np.testing.assert_array_equal(v["pick_capture"][k], fixed["pick_capture"][k])


def test_old_reference_integrity_no_self_training(run):
    eye = run[-1].arm.plan.optics
    assert len(CAL["references"]) == len(OLD_CAL["references"]) == 7
    for ref, prior in zip(CAL["references"], OLD_CAL["references"], strict=True):
        assert {k: ref[k] for k in prior} == prior and "20261227" not in ref["id"]
        f = Path(ref["folder"]) / "after_descent.png"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == ref["sha256"][f.name]
        measured = witness(rgb(f), ref, eye, ref["z_mm"], at_rest=True)
        np.testing.assert_allclose(measured["offsets_px"], ref["offsets_uv"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            measured["stationary_offsets_px"], ref["stationary_offsets_uv"], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(measured["registered_mm"][ref["id"]], 0, atol=1e-10)


@pytest.mark.parametrize("boundary", [1, 4, 11, 19, 23])
def test_step_moments_against_exact_analytic_edge(boundary):
    p = np.where(np.arange(24) < boundary, 9., 106.)
    for levels in (p, 1.35 * p + 19, 217 - p):
        s = 1 if levels[-1] > levels[0] else -1
        image = np.tile(levels, (9, 1))
        rect = (0, 0, 24, 9)
        assert transition(image, rect, 0, s) is not None
        assert stationary_edge(image, rect, 0, s) == pytest.approx(boundary - .5)
        assert stationary_edge(image.T, (0, 0, 9, 24), 1, s) == pytest.approx(boundary - .5)


def test_bad_edges_cannot_be_rescued_by_moments(run):
    eye = run[-1].arm.plan.optics
    frame = run[-1].rows[0]
    for box in CAL["vertical_edges"] + CAL["shoulders"]:
        img = rgb(ORDER / "pick_still_01_wrist.png")
        x, y, u, v = box
        img[y:v, x:u] = 0
        assert witness(img, frame["pick_rim"], eye, frame["pose"][2]*1000, at_rest=True) is None
    assert transition(np.array([[0., 100., 0., 100.]]), (0, 0, 4, 1), 0, 1) is None


def check(src, frames, z=None):
    if z is None:
        z = src.rows[-1]["stopped_height_mm"]
    return still_result(src.arm.pick_views, frames, z)


def test_each_image_both_sides_same_reference_and_original_limits(run):
    old, src = run[-2:]
    p = src.rows[:2]
    rejected = check(src, old.rows[:2])
    assert rejected["reason"] == "no_shared_reference"
    closest = rejected["closest"]
    assert (closest["reference"], closest["frame"], closest["side"]) == (H3, "pick_still_02", "left")
    assert closest["worst_mm"] == pytest.approx(.1691657, abs=1e-7)
    notes = []
    Window.show_still_review(SimpleNamespace(note=notes.append), rejected, replay=False)
    note = "\n".join(notes)
    assert "第 2 组左指" in note and "0.154217" in note and "0.169166" in note
    assert not check(src, p[:1])["confirmed"] and not check(src, p[::-1])["confirmed"]
    assert not check(src, p, .320001)["confirmed"]
    for i in (0, 1):
        for side in (0, 1):
            test = deepcopy(p)
            err = test[i]["pick_capture"]["registered_mm"][H3]
            err[side] = [.154, 0.]
            assert check(src, test)["confirmed"]
            err[side] = [np.nextafter(.154, np.inf), 0.]
            assert not check(src, test)["confirmed"]
            test = deepcopy(p)
            test[i]["rgb_sha256"][side] = p[1-i]["rgb_sha256"][side]
            assert check(src, test)["reason"] == "reused_exposure"
            for view in src.arm.pick_views:
                test[i]["rgb_sha256"][side] = view["rgb_sha256"][side]
                assert check(src, test)["reason"] == "reused_exposure"
        for sign in (-1, 1):
            test = deepcopy(p)
            test[i]["confirmation_height_mm"] = sign*.320001
            assert check(src, test)["reason"] == "height_or_z"
            test = deepcopy(p)
            test[i]["raw_mm"][2] = sign*.300001
            assert check(src, test)["reason"] == "height_or_z"
    other = deepcopy(p)
    mapping = other[1]["pick_capture"]["registered_mm"]
    mapping[CAL["references"][0]["id"]], mapping[H3] = mapping[H3], [[.8, 0.], [.8, 0.]]
    assert not check(src, other)["confirmed"]


@pytest.mark.parametrize("stop", [0, 1, 2, 3, 4])
def test_feedback_failure_stops_before_pick(net, stop):
    src = PairFiles(abort=stop)
    with pytest.raises(InterruptedError, match="operator stop fixture"):
        dispatch(ORDER, net, review=src)
    assert len(src.labels) == (stop+1)//2 and not src.arm.gate.closed
    assert not src.arm.review_at_rest()


class EndOfEvidence(Exception):
    """No recorded response exists beyond the hardware boundary."""


def interlock(src, shift):
    # Numerical boundary check only. No Station, driver, evidence hardware or grip instance.
    state = src.anchor
    now = deepcopy(state)
    now.pose[:3] += shift
    jaw = Mock(side_effect=EndOfEvidence)
    evidence = SimpleNamespace(checkpoint=Mock(), target_m=object())
    stub = SimpleNamespace(
        reg=src.arm.reg, stationary=Mock(return_value=now), grip_type=Mock(),
        evidence=evidence, jaw=jaw, opts={}, profile={}, report={},
    )
    try:
        Live.close_grip(stub, "clamp", state)
    except EndOfEvidence:
        jaw.assert_called_once_with("clamp", evidence.target_m, close=True)
        assert stub.report["grip_attempted"]
        return "boundary"
    except ValueError as exc:
        assert str(exc) == "Moved before grasp"
        jaw.assert_not_called()
        assert not stub.report.get("grip_attempted")
        return str(exc)
    raise AssertionError("No contact or lift response is available")


def test_actual_pregrip_pose_check_on_stubs(run):
    src = run[-1]
    assert interlock(src, np.zeros(3)) == "boundary"
    for axis, delta in enumerate((.002, .002, 2*TOL)):
        for sign in (-1, 1):
            assert interlock(src, sign * np.eye(3)[axis] * delta) == "Moved before grasp"
