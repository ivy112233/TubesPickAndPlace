"""P6 final-position review. Files, classification fixtures and call ordering only."""

from __future__ import annotations

import json
from copy import copy, deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import torch
from ppo import live
from v5_dual.servo import STROKE, confirm_close
from v10_dual_p5.tests.test_p5 import dispatch as baseline
from v10_dual_p14 import controller
from v10_dual_p14.archive import events, read_start, read_survey, rgb
from v10_dual_p14.capture import (
    CAL,
    STILL_LABELS,
    height_and_z,
    needs_still_review,
    still_result,
    witness,
)
from v10_dual_p14.gui import session
from v10_dual_p14.gui.window import Window
from v10_dual_p14.policy import History, Policy
from v10_dual_p14.replay import replay
from v10_dual_p14.tests.test_p5 import dispatch, AE4

CURRENT = Path(
    "output/ppo/v10_dual_p5/20261227_205757_988364_v10_gui/20261227_205831_368884_AE4_BF4_pick"
)
REF = CAL["references"][0]["id"]
OTHER = CAL["references"][1]["id"]


@pytest.fixture(scope="module")
def net():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    return Policy()


def images(folder, label):
    return tuple(rgb(folder / (label + "_" + side + ".png")) for side in ("wrist", "side"))


def inspect_last(net):
    """One unmodified P5 final photo. Never used as either newly required exposure."""
    cfg, _, profile = live.settings()
    survey = read_survey(CURRENT, ("AE4", "BF4"), net)
    plan = controller.prepare(cfg, survey, read_start(CURRENT), profile)
    history = History(net, plan.order, low=plan.planes.low)
    frames = [r for r in events(CURRENT) if r["kind"] == "v10_rgb"]
    for old in frames[:-1]:
        plan.decision(history, np.asarray(old["pose"]), old["k"], *images(CURRENT, old["label"]))
    old = frames[-1]
    pose = np.asarray(old["pose"])
    w, s = images(CURRENT, old["label"])
    hidden = history.hidden.clone()
    decision = plan.decision(copy(history), pose, 2, w, s, at_rest=True)
    np.testing.assert_array_equal(hidden, history.hidden)
    for key in ("memory", "raw_mm", "recurrent_mm", "control_mm", "hidden_norm"):
        np.testing.assert_array_equal(decision[key], old[key])
    height = plan.planes.height_mm(0, 2, np.asarray(old["after_inference_pose"]))
    cap = decision["pick_capture"]
    table = {}
    for field in ("errors_mm", "registered_mm"):
        table[field] = {name: np.linalg.norm(v, axis=1).tolist() for name, v in cap[field].items()}
    # Vary initial search seeds within the original K2 stroke. One photo throughout.
    sweep = []
    for prior in [
        np.zeros(2),
        *[STROKE[2][0] * np.array([np.cos(t), np.sin(t)]) for t in np.arange(8) * np.pi / 4],
    ]:
        mouth = plan.optics.measure(w, pose[2] * 1000, 0.0, prior)
        out = witness(w, mouth, plan.optics, pose[2] * 1000, at_rest=True)
        accepted = [
            k
            for k, lr in out["registered_mm"].items()
            if all(confirm_close(np.r_[side, decision["raw_mm"][2]], height) for side in lr)
        ]
        sweep.append(dict(seed=prior, rim_uv=mouth["rim_uv"], references=accepted))
    return dict(
        original=old["label"],
        single_view_only=True,
        new_exposures=0,
        confirmed=False,
        height_mm=height,
        model_z_mm=decision["raw_mm"][2],
        search=sweep,
        **table,
    )


def test_user_ae4_boundary_and_no_invented_exposure(net):
    a, b = baseline(CURRENT, net), dispatch(CURRENT, net)
    assert a["branch"] == "close_not_confirmed"
    assert b["branch"] == "new_stills_required"
    assert a["steps"] == b["steps"] and a["images"] == b["images"]
    assert a["pick_calls"] == b["pick_calls"] == 0 and b["static_grip_check"] and b["cell_valid"]
    data = replay(CURRENT, net)
    assert data["still_frames"] == [] and data["still_review"]["reason"] == "missing_pair"
    a, b = data["predictions"][3::2]
    assert not height_and_z(a) and height_and_z(b)
    assert not data["paired_capture"]["confirmed"] and needs_still_review(
        [a, b], data["paired_capture"]
    )
    assert not needs_still_review([a, b], dict(confirmed=True))
    assert not needs_still_review([b, a], None)
    assert not needs_still_review([b, dict(b, pick_rim=None)], None)
    assert not needs_still_review([a, dict(b, control_mm=np.array([0.05, 0, 0]))], None)
    view = inspect_last(net)
    assert min(max(t) for t in view["errors_mm"].values()) > 0.154
    assert max(view["registered_mm"][REF]) < 0.154
    assert not view["confirmed"] and not view["new_exposures"]


def fixture_rows():
    """Independent scalar inputs for classifier tests. These are not trial data."""
    rows = []
    for i, key in enumerate(STILL_LABELS):
        values = {ref["id"]: [[0.50, 0], [0, 0.50]] for ref in CAL["references"]}
        values[REF] = [[0.1, 0], [0, -0.12]]
        rows.append(
            dict(
                label=key,
                raw_mm=[0.5, 0.5, -0.21],
                confirmation_height_mm=0.199,
                rgb_sha256=[f"w{i}", f"s{i}"],
                pick_capture=dict(registered_mm=values),
            )
        )
    return rows


def test_two_sided_same_sample_only_and_no_cross_frame_pooling():
    pair = fixture_rows()
    result = still_result([], pair, 0.213)
    assert result["confirmed"] and [v["reference"] for v in result["matches"]] == [REF]
    for i in (0, 1):
        t = deepcopy(pair)
        volt = t[i]["pick_capture"]["registered_mm"]
        volt[REF], volt[OTHER] = volt[OTHER], volt[REF]
        assert still_result([], t, 0.213)["reason"] == "no_shared_reference"
        for j in (0, 1):
            t = deepcopy(pair)
            t[i]["pick_capture"]["registered_mm"][REF][j] = [0.154001, 0]
            assert not still_result([], t, 0.213)["confirmed"]
        t = deepcopy(pair)
        t[i]["pick_capture"] = None
        assert still_result([], t, 0.213)["reason"] == "finger_edges"


def test_fresh_pair_must_exclude_the_original_low_captures():
    pair = fixture_rows()
    for n in (0, 1, 3):
        assert not still_result([], (pair + pair)[:n], 0.213)["confirmed"]
    assert not still_result([], pair[::-1], 0.213)["confirmed"]
    for ch in (0, 1):
        for i in (0, 1):
            t = deepcopy(pair)
            t[i]["rgb_sha256"][ch] = t[1 - i]["rgb_sha256"][ch]
            assert still_result([], t, 0.213)["reason"] == "reused_exposure"
            old = deepcopy(t[1 - i])
            old["rgb_sha256"][ch] = pair[i]["rgb_sha256"][ch]
            old["rgb_sha256"][1 - ch] = "other"
            assert still_result([old], pair, 0.213)["reason"] == "reused_exposure"


@pytest.mark.parametrize("field,bound", [("confirmation_height_mm", 0.32), ("raw_mm", 0.30)])
def test_use_original_height_and_model_z_on_both_frames(field, bound):
    for i in (0, 1):
        for sign in (-1, 1):
            for delta in (0, 1.0e-6):
                pair = fixture_rows()
                val = sign * (bound + delta)
                if field == "raw_mm":
                    pair[i][field][2] = val
                else:
                    pair[i][field] = val
                assert height_and_z(pair[i]) == confirm_close(
                    [0, 0, pair[i]["raw_mm"][2]], pair[i]["confirmation_height_mm"]
                )
                assert still_result([], pair, 0.213)["confirmed"] == (delta == 0)


class Files:
    """Feed separately labelled test inputs, no physical time or equipment."""

    def __init__(self, *, fail_at=None, repeat=False):
        self.labels = []
        self.rows = []
        self.checks = 0
        self.fail_at = fail_at
        self.repeat = repeat

    def connect(self, io, arm, start):
        self.arm = arm
        self.anchor = arm.current
        self.hidden_before = arm.before_k2.hidden.clone()
        self.hidden_after = arm.actor.hidden.clone()
        assert start["parent"] == "pick_05_K2"

        def fixed(state):
            assert state is self.anchor
            self.checks += 1
            if self.checks == self.fail_at:
                raise InterruptedError("stop during review")
            return self.anchor

        def read_frames(label, sample):
            assert label == STILL_LABELS[len(self.labels)]
            assert sample is self.anchor
            self.labels.append(label)
            # Real images for an interface test only. Different orders cannot supply
            # evidence of two actual new exposures at this stop.
            if self.repeat:
                return images(CURRENT, "pick_05_K2")
            return images(AE4, ["pick_03_K2", "pick_04_K2"][len(self.labels) - 1])

        def journal(kind, **data):
            assert kind in ("pick_still_frame", "pick_still_result")
            self.rows.append((kind, data))

        io.photo = read_frames
        io.stationary = fixed
        io.record = journal


def test_review_consumes_exactly_two_without_motion_or_gru_mutation(net):
    files = Files(repeat=True)
    row = dispatch(CURRENT, net, review=files)
    assert row["branch"] == "close_not_confirmed" and row["pick_calls"] == 0
    assert files.rows[-1][1]["reason"] == "reused_exposure"
    assert files.labels == list(STILL_LABELS) and files.checks == 5
    assert len(files.rows) == 3 and row["steps"].count("retry") == 1
    assert not files.arm.review_at_rest()
    np.testing.assert_array_equal(files.arm.before_k2.hidden, files.hidden_before)
    np.testing.assert_array_equal(files.arm.actor.hidden, files.hidden_after)
    recorded = [v for v in events(CURRENT) if v["kind"] == "v10_rgb"][-1]
    for _, v in files.rows[:2]:
        for k in ("memory", "hidden_norm", "raw_mm", "recurrent_mm", "control_mm"):
            np.testing.assert_array_equal(v[k], recorded[k])


def test_ordering_only_after_successful_review_no_automatic_extra_attempt(net):
    for passed in (True, False):
        source = Files()
        # Isolate dispatch from its independently tested numerical classifier.
        with patch.object(
            controller, "still_result", return_value={"confirmed": passed}
        ) as verdict:
            r = dispatch(CURRENT, net, review=source)
        assert (
            verdict.call_count == 1
            and len(verdict.call_args.args[0]) == len(verdict.call_args.args[1]) == 2
        )
        assert r["pick_calls"] == int(passed) and not r["jaw_sent"]
        assert source.labels == list(STILL_LABELS) and len(source.rows) == 3
        assert source.checks == 5 and r["steps"][-1] == "correct_0_1"
        assert r["steps"] == [v["name"] for v in events(CURRENT) if v["kind"] == "segment"]
        assert not source.arm.review_at_rest()


def test_stop_propagates_before_first_pair_between_pairs_and_before_pick(net):
    for step in (1, 3, 5):
        src = Files(fail_at=step)
        with patch.object(controller, "still_result", return_value={"confirmed": True}):
            with pytest.raises(InterruptedError, match="stop during review"):
                dispatch(CURRENT, net, review=src)
        assert len(src.labels) == (step - 1) // 2


def test_gui_and_stream_distinguish_repeat_and_close(net):
    files = Files(repeat=True)
    dispatch(CURRENT, net, review=files)
    panel = object.__new__(session.PanelIO)
    panel.rig = Mock()
    panel.stream = StringIO()
    ui = Mock(stopping=False)
    ui.show_still_review.side_effect = lambda *args, **kwargs: Window.show_still_review(
        ui, *args, **kwargs
    )
    with (
        patch.object(session, "snapshots", return_value={}),
        patch.object(session, "emit") as emitter,
    ):
        for key, data in files.rows:
            panel.record(key, **data)
        for call in emitter.call_args_list:
            msg = json.loads(json.dumps(dict(kind=call.args[0], **call.kwargs), allow_nan=False))
            Window.receive(ui, msg)
    assert len(panel.stream.getvalue().splitlines()) == 3 and ui.photos.new.call_count == 2
    notes = [c.args[0] for c in ui.note.call_args_list]
    assert "重复画面" in notes[-1] and all("已请求抓取闭爪" not in s for s in notes)
    ui.show_capture.side_effect = lambda *args, **kwargs: Window.show_capture(ui, *args, **kwargs)
    Window.receive(ui, dict(kind="still_review", result=still_result([], fixture_rows(), 0.213)))
    assert "等待工位闭爪检查" in ui.note.call_args.args[0]


def test_final_stop_is_required_and_must_still_be_in_band():
    rows = fixture_rows()
    assert still_result([], rows, None)["reason"] == "missing_stop"
    for sign in (-1, 1):
        assert still_result([], rows, sign * 0.32)["confirmed"]
        assert still_result([], rows, sign * 0.320001)["reason"] == "height_or_z"


def test_integrated_classifier_to_grip_boundary_and_stop_drift(net):
    """Numerical decision fixtures only. The real station transport is absent."""
    from types import SimpleNamespace
    from v10_dual_p14.capture import frame_hashes

    class Inputs(Files):
        def connect(self, io, arm, start):
            super().connect(io, arm, start)
            decisions = iter(fixture_rows())

            def next_row(actor, pose, k, wrist, side, *, at_rest, bank_seed):
                assert at_rest and k == 2 and not bank_seed
                row = next(decisions)
                row.pop("label")
                row.pop("confirmation_height_mm")
                row["rgb_sha256"] = frame_hashes(wrist, side)
                return row

            arm.plan.decision = next_row
            fixed = io.stationary

            def measurement(anchor):
                v = fixed(anchor)
                if self.checks == 5 and drift:
                    pose = v.pose.copy()
                    pose[2] += 0.00012
                    return SimpleNamespace(pose=pose)
                return v

            io.stationary = measurement

    for drift in (False, True):
        fixture = Inputs()
        boundary = dispatch(CURRENT, net, review=fixture)
        assert fixture.rows[-1][0] == "pick_still_result"
        assert fixture.rows[-1][1]["reason"] == ("height_or_z" if drift else "matched")
        assert boundary["pick_calls"] == int(not drift) and not boundary["jaw_sent"]


def test_replay_preserves_the_two_extra_frame_records_and_rejects_duplicates(net):
    """Replay cannot manufacture a second still by pointing at the last K2 twice."""
    from v10_dual_p14 import replay as review_module

    out = Files(repeat=True)
    dispatch(CURRENT, net, review=out)
    journal = events(CURRENT)
    extra = [dict(kind=kind, **v) for kind, v in out.rows]

    def archived(p):
        if p.name.startswith("pick_still"):
            p = p.with_name("pick_05_K2_" + p.name.rsplit("_", 1)[-1])
        return rgb(p)

    with (
        patch.object(review_module, "events", return_value=journal + extra),
        patch.object(review_module, "rgb", side_effect=archived),
    ):
        fixed = replay(CURRENT, net)
    assert len(fixed["still_frames"]) == 2 and fixed["counts"] == [6, 0]
    assert fixed["still_review"]["reason"] == "reused_exposure"
    for a, b in zip(fixed["still_frames"], extra[:2], strict=True):
        for field in ["raw_mm", "hidden_norm", "memory", "rgb_sha256"]:
            np.testing.assert_array_equal(a[field], b[field])


def test_registered_projection_uses_both_measured_heights(net):
    """Check the hand-eye formula on measured image points, including the Z term."""
    from v10_dual_p14.pick_optics import PickOptics

    survey = read_survey(CURRENT, ("AE4", "BF4"), net)
    eye = PickOptics(survey)
    row = [x for x in events(CURRENT) if x["kind"] == "v10_rgb"][-1]
    uv = np.array(row["pick_rim"]["rim_uv"])
    z = row["pose"][2] * 1000
    wrist, _ = images(CURRENT, row["label"])
    measured = witness(wrist, row["pick_rim"], eye, z, at_rest=True)
    origin = eye.origin

    def metric(point, mm):
        direction = eye.rotation @ np.linalg.solve(eye.matrix, np.r_[point, 1.0])
        distance = (mm - eye.datum - origin[2]) / direction[2]
        return (origin + distance * direction)[:2] * [1.0, -1.0]

    for ref in CAL["references"]:
        target = np.asarray(ref["stationary_offsets_uv"]) + uv - measured["stationary_offsets_px"]
        for k, pt in enumerate(target):
            expected = metric(uv, z) - metric(pt, ref["z_mm"])
            np.testing.assert_allclose(
                measured["registered_mm"][ref["id"]][k], expected, rtol=0, atol=1e-10
            )
            p5 = row["pick_capture"]["errors_mm"][ref["id"]][k]
            np.testing.assert_allclose(measured["errors_mm"][ref["id"]][k], p5, rtol=0, atol=1e-10)


def test_no_point_only_override_of_two_still_decision():
    a, b = fixture_rows()
    for row in (a, b):
        row["control_mm"] = [0.0, 0.0, 0.0]
        assert confirm_close(row["control_mm"], row["confirmation_height_mm"])
    b["pick_capture"]["registered_mm"][REF][0] = [0.2, 0]
    assert not still_result([], [a, b], 0.2)["confirmed"]
