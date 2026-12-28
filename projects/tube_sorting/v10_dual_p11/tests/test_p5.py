"""P5 field regressions. Use recorded dual-camera images and readings, never a transport."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import torch

from ppo import live
from ppo.motion import TOL
from ppo.policy_io import Reading
from tube_sorting.common.workflow.central_grip import ForceGrip
from v5_dual.servo import confirm_close
from v10_dual_p4 import controller as old
from v10_dual_p4.gui.sequence import staged_cycle as old_sequence
from v10_dual_p11 import controller
from v10_dual_p11.archive import events, read_start, read_survey, rgb
from v10_dual_p11.capture import CAL, paired_capture, transition, witness
from v10_dual_p11.gui import session
from v10_dual_p11.gui.sequence import staged_cycle
from v10_dual_p11.gui.window import Window
from v10_dual_p11.pick_optics import PickOptics
from v10_dual_p11.policy import Policy
from v10_dual_p11.replay import replay

AD4 = Path(
    "output/ppo/v10_dual_p4/20261227_193000_892678_v10_gui/20261227_193030_477515_AD4_BD3_pick"
)
AE4 = Path(
    "output/ppo/v10_dual_p3/20261227_184654_911437_v10_gui/20261227_184830_244933_AE4_BE4_pick"
)
H3 = "20261215_184153_878026_H3_D9"


class NewStillsRequired(Exception):
    """Do not fill an unrecorded control step from a different pose."""


class GripBoundary(Exception):
    """The first request to Station.pick is intercepted before any equipment call."""


def dispatch(folder, net, baseline=False, *, review=None, first_stop=False):
    cfg, _, profile = live.settings()
    mod, run = (old, old_sequence) if baseline else (controller, staged_cycle)
    pair = tuple(json.loads((folder / "config_snapshot.json").read_bytes())["pair"])
    start = read_start(folder)
    plan = mod.prepare(cfg, read_survey(folder, pair, net), start, profile)
    log = events(folder)
    frames = [r for r in log if r["kind"] == "v10_rgb" and r["part"] == 0]
    if first_stop:
        # A retry in an older run is not a fresh image at the first K2 position.
        frames = frames[:next(i for i, r in enumerate(frames) if r["k"] == 2) + 1]
    widths = {r["k"]: r["width_m"] for r in log if r["kind"] == "command"}
    readings = iter(
        Reading(np.array(r.get(key, r["pose"])), np.array(r["q"]), widths[i + 1], r["t"])
        for i, r in enumerate(frames)
        for key in ("pose", "after_inference_pose")
    )
    pictures, decisions, corrections, steps, entry = [], [], [], [], []

    def photo(label, current):
        assert label == frames[len(pictures)]["label"]
        pictures.append(label)
        return [rgb(folder / f"{label}_{camera}.png") for camera in ("wrist", "side")]

    def record(kind, **row):
        if kind == "pick_still_start":
            if review is None:
                raise NewStillsRequired
            review.connect(io, arm, row)
            return
        assert kind in ("v10_rgb", "correction")
        (decisions if kind == "v10_rgb" else corrections).append(row)

    def pick(state):
        entry.append(state)
        raise GripBoundary

    def no_next(*args, **kwargs):
        raise AssertionError("Unexpected transport, operator prompt or invented feedback")

    io = SimpleNamespace(
        profile=profile, stationary=lambda _: next(readings), photo=photo, record=record, pick=pick
    )
    arm = mod.Cycle(cfg, plan, start, io, net)
    arm.approach = lambda: steps.extend(["approach", "source_view"])
    arm.trim = lambda *args: steps.append("micro")
    arm.move = lambda name, *args: steps.append(name)
    arm.send = no_next
    try:
        run(arm, no_next, lambda *_: None)
    except NewStillsRequired:
        branch = "new_stills_required"
    except GripBoundary:
        branch = "Station.pick"
    except ValueError as exc:
        if str(exc) != "close_not_confirmed":
            raise
        branch = str(exc)
    else:
        raise AssertionError("No recorded downstream inputs")
    assert len(decisions) == len(frames) == len(pictures)
    assert len(entry) == int(branch == "Station.pick")
    assert next(readings, None) is None
    if folder in (AD4, AE4) or folder.parent.parent.name in ("v10_dual_p5", "v10_dual_p10"):
        for row, logged in zip(decisions, frames, strict=True):
            for k in (
                "control_mm",
                "raw_mm",
                "hidden_norm",
                "memory",
                "recurrent_mm",
                "bounded_mm",
            ):
                np.testing.assert_array_equal(row[k], logged[k])
        commands = [r for r in log if r["kind"] == "correction" and r["stage"] == 0]
        for row, logged in zip(corrections, commands, strict=True):
            for k in ("target_xy_m", "target_z_m", "base_xy_mm", "local_mm"):
                np.testing.assert_array_equal(row[k], logged[k])
    state = arm.current
    xy = np.linalg.norm(plan.reg.rack_xyz(state.pose)[:2] - plan.reg.axis[0]) * 1000
    dz = (state.pose[2] - plan.reg.grip_z_m) * 1000
    return dict(
        folder=folder.name,
        branch=branch,
        pick_calls=len(entry),
        steps=steps,
        images=pictures,
        pose_xy_mm=xy,
        pose_z_mm=dz,
        static_grip_check=bool(xy <= 1 and abs(dz) <= 1000 * TOL),
        cell_valid=plan.reg.valid_slot(0, plan.reg.rack_xyz(state.pose)[:2]),
        paired_capture=decisions[-1].get("paired_capture"),
        point_tests=[
            confirm_close(e["control_mm"], e["confirmation_height_mm"])
            for e in decisions
            if e["k"] == 2
        ],
        hardware_operated=False,
        physical_result=None,
        jaw_sent=False,
    )


@pytest.fixture(scope="module")
def model5():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    return Policy()


@pytest.fixture(scope="module")
def frames(model5):
    return replay(AD4, model5)["predictions"]


def test_real_ad4_before_after(model5, frames):
    before, after = dispatch(AD4, model5, True), dispatch(AD4, model5)
    assert before["branch"] == "close_not_confirmed" and before["pick_calls"] == 0
    assert after["branch"] == "Station.pick" and after["pick_calls"] == 1
    assert before["images"] == after["images"] and len(after["images"]) == 6
    assert (
        before["steps"]
        == after["steps"]
        == [r["name"] for r in events(AD4) if r["kind"] == "segment"]
    )
    assert after["steps"].count("retry") == 1 and "correct_0_2" not in after["steps"]
    assert after["point_tests"] == before["point_tests"] == [False, False]
    assert after["cell_valid"] and after["static_grip_check"]
    assert after["paired_capture"] == paired_capture(frames[3::2])
    (m,) = after["paired_capture"]["matches"]
    assert m["reference"] == H3
    np.testing.assert_allclose(np.max(m["left_right_mm"], axis=1), [0.091, 0.067], atol=0.001)
    assert after["hardware_operated"] is False and after["physical_result"] is None
    assert not json.loads((AD4 / "io.json").read_bytes())["grip_attempted"]


def test_successful_ae4_uses_original_extra_k2_and_lift_entry(model5):
    before, after = dispatch(AE4, model5, True), dispatch(AE4, model5)
    assert before == after
    assert after["point_tests"] == [True, True] and after["paired_capture"] is None
    assert after["steps"].count("correct_0_2") == 1 and after["branch"] == "Station.pick"
    assert json.loads((AE4 / "io.json").read_bytes())["lift_confirmed"]


def test_training_reference_provenance_no_v10_orders(model5):
    assert len(CAL["references"]) == 7
    eye = PickOptics(read_survey(AD4, ("AD4", "BD3"), model5))
    for r in CAL["references"]:
        p = Path(r["folder"])
        assert r["id"].startswith(("20261215_", "20261225_"))
        assert 220 <= r["z_mm"] <= 220.64
        for name, digest in r["sha256"].items():
            assert hashlib.sha256((p / name).read_bytes()).hexdigest() == digest
        img = rgb(p / "after_descent.png")
        rim = eye.measure(img, r["z_mm"], 0.0, np.zeros(2))
        out = witness(img, rim, eye, r["z_mm"])
        np.testing.assert_allclose(rim["rim_uv"], r["rim_uv"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(out["offsets_px"], r["offsets_uv"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(out["errors_mm"][r["id"]], 0, atol=1e-6)


def test_each_frame_is_necessary_and_each_side_must_fit(frames):
    a, b = frames[3::2]
    assert paired_capture([a, a]) is None and paired_capture([a]) is None
    assert paired_capture([a, b, b]) is None
    for i in (0, 1):
        for side in (0, 1):
            pair = deepcopy([a, b])
            pair[i]["pick_capture"]["errors_mm"][H3][side] = [0, 0.154001]
            assert not paired_capture(pair)["confirmed"]
        for sign in [-1, 1]:
            pair = deepcopy([a, b])
            pair[i]["raw_mm"][2] = sign * 0.3001
            assert not paired_capture(pair)["confirmed"]
            pair = deepcopy([a, b])
            pair[i]["confirmation_height_mm"] = sign * 0.3201
            assert not paired_capture(pair)["confirmed"]
        pair = deepcopy([a, b])
        pair[i]["pick_capture"] = None
        assert paired_capture(pair) is None
    # No agreement by pooling a good left/right side across different templates.
    pair = deepcopy([a, b])
    err = pair[0]["pick_capture"]["errors_mm"]
    another = next(t for t in err if t != H3)
    err[H3], err[another] = err[another], err[H3]
    assert not paired_capture(pair)["confirmed"]


def test_real_edge_ambiguity_and_neighbors_cannot_confirm(model5, frames):
    assert transition(np.zeros((10, 10)), [0, 0, 10, 10], 0, 1) is None
    eye = PickOptics(read_survey(AD4, ("AD4", "BD3"), model5))
    pair = deepcopy(frames[3::2])
    for row in pair:
        rgb0 = rgb(AD4 / (row["label"] + "_wrist.png"))
        rim = row["pick_rim"]
        z = row["flange_pose_m_rad"][2] * 1000
        assert witness(np.zeros_like(rgb0), rim, eye, z) is None
        row["pick_capture"] = witness(rgb0, {"rim_uv": [344.6, 460.9]}, eye, z)
    assert not paired_capture(pair)["confirmed"]


def test_no_force_baseline_in_unexecuted_ad4():
    _, opts, profile = live.settings()
    assert not (AD4 / "pick_evidence/feedback.jsonl").read_bytes()
    with pytest.raises(ValueError, match="缺少闭爪前空爪基线"):
        ForceGrip(SimpleNamespace(samples=[], target_m=profile["grip_width_m"]), opts, profile, {})


def test_capture_ui_distinguishes_proof_from_clamp(frames):
    pair = paired_capture(frames[3::2])
    io = object.__new__(session.PanelIO)
    io.rig = Mock()
    row = frames[-1]
    with (
        patch.object(session.Station, "record"),
        patch.object(session, "snapshots", return_value={}),
        patch.object(session, "emit") as send,
    ):
        io.record(
            "v10_rgb",
            pose=row["flange_pose_m_rad"],
            after_inference_pose=row["flange_pose_m_rad"],
            paired_capture=pair,
            **row,
        )
        d = dict(kind=send.call_args.args[0], **send.call_args.kwargs)
    ui = Mock(stopping=False)
    ui.show_capture.side_effect = lambda *a, **kw: Window.show_capture(ui, *a, **kw)
    Window.receive(ui, json.loads(json.dumps(d, allow_nan=False)))
    notes = [r.args[0] for r in ui.note.call_args_list]
    assert any("双帧条件通过" in s for s in notes)
    assert all("已请求抓取闭爪" not in s for s in notes)
    Window.receive(ui, dict(kind="jaw", phase="clamp", width=5.1))
    assert "已请求抓取闭爪" in ui.note.call_args.args[0]


def test_capture_is_identifiable_not_average_or_ground_truth(frames):
    rows = frames[3::2]
    original = paired_capture(rows)
    assert [m["reference"] for m in original["matches"]] == [H3]
    reduced = [r for r in CAL["references"] if r["id"] != H3]
    with patch.dict(CAL, references=reduced):
        assert not paired_capture(rows)["confirmed"]
    # Changing the test label is insufficient to turn one image into two independent exposures.
    same = deepcopy(rows[0])
    same["label"] = rows[1]["label"]
    assert paired_capture([rows[0], same]) is None


def test_live_journal_writes_new_measurements_as_json(frames):
    from io import StringIO

    packet = frames[-1]
    stream = StringIO()
    io = object.__new__(session.PanelIO)
    io.stream = stream
    io.rig = Mock()
    evidence = paired_capture(frames[3::2])
    with patch.object(session, "snapshots", return_value={}), patch.object(session, "emit"):
        io.record(
            "v10_rgb",
            pose=packet["flange_pose_m_rad"],
            after_inference_pose=packet["flange_pose_m_rad"],
            paired_capture=evidence,
            **packet,
        )
    logged = json.loads(stream.getvalue())
    assert logged["paired_capture"] == evidence
    assert len(logged["pick_capture"]["errors_mm"]) == len(CAL["references"])


def test_no_early_capture_or_confirmation_on_p1_recheck(frames):
    from v10_dual_p11.alignment import align
    from v5_dual.servo import clip_step

    # Existing P1 requires a fresh K2 after a verified same-direction correction.
    a = Mock()
    a.capture_confirmed = True
    a.height_mm.return_value = 0.0
    x = np.asarray([0.08, 0.0, 0.0])
    a.observe.side_effect = [np.zeros(3), x, x, frames[-1]["control_mm"]]
    with pytest.raises(ValueError, match="close_not_confirmed"):
        align(a, 0)
    assert a.correct.call_count == 3 and a.correct.call_args.args[:2] == (0, 2)
    np.testing.assert_array_equal(a.correct.call_args.args[2], clip_step(2, x))
    a.retry.assert_not_called()


def test_stop_and_motion_fault_propagate_to_original_caller():
    from v10_dual_p11.alignment import align

    for exc in (InterruptedError("operator stop"), ValueError("stationary failed")):
        arm = Mock()
        arm.capture_confirmed = True
        arm.observe.side_effect = exc
        with pytest.raises(type(exc), match=str(exc)):
            align(arm, 0)
        arm.retry.assert_not_called()
        arm.close_and_lift.assert_not_called()
