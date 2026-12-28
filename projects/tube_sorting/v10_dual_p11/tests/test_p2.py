"""Real recorded AF4 inputs only. No driver, plant, synthetic frames, or actual outputs."""

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from ppo import live
from ppo.motion import TOL
from ppo.policy_io import Reading
from tube_sorting.common.workflow.central_grip import ForceGrip
from v5_dual.servo import confirm_close
from v10_dual_p1 import controller as previous
from v10_dual_p2 import controller as current
from v10_dual_p11.archive import events, read_start, read_survey, rgb
from v10_dual_p11.gui import session
from v10_dual_p11.gui.window import Window
from v10_dual_p11.policy import Policy
from v10_dual_p11.replay import replay

RUN = Path(
    "output/ppo/v10_dual_p1/20261227_174849_503629_v10_gui/20261227_174918_058367_AF4_BE3_pick"
)
OLD = Path("output/ppo/20261225_233919_555528_AF4_BD3_single")


class PickBoundary(Exception):
    """Stop before the first live-only acquisition or gripper operation."""


class NewStillsRequired(Exception):
    """This archive ends before the additional exposures."""


class Inputs:
    """Only archived image/feedback reads and a record of non-device calls."""

    def __init__(self, plan, folder, reference):
        self.reference = reference
        self.profile = plan.profile
        self.folder = folder
        rows = events(folder)
        self.real = [r for r in rows if r["kind"] == "v10_rgb"]
        self.corrections = [r for r in rows if r["kind"] == "correction"]
        self.widths = {r["k"]: r["width_m"] for r in rows if r["kind"] == "command"}
        self.decisions = []
        self.movements = []
        self.sample_count = 0
        self.frame_count = 0
        self.axes = []
        self.boundary = None

    def stationary(self, current):
        i, after = divmod(self.sample_count, 2)
        r = self.real[i]
        self.sample_count += 1
        pose = r["after_inference_pose"] if after else r["pose"]
        return Reading(np.asarray(pose), np.asarray(r["q"]), self.widths[i + 1], r["t"])

    def photo(self, name, current):
        assert self.real[self.frame_count]["label"] == name
        self.frame_count += 1
        return [rgb(self.folder / (name + "_" + v + ".png")) for v in ("wrist", "side")]

    def record(self, kind, **fields):
        if kind == "pick_still_start":
            raise NewStillsRequired
        if kind == "v10_rgb":
            previous = self.real[len(self.decisions)]
            for key in (
                "memory",
                "raw_mm",
                "recurrent_mm",
                "hidden_norm",
                "pose",
                "after_inference_pose",
            ):
                np.testing.assert_array_equal(fields[key], previous[key])
            np.testing.assert_array_equal(
                fields["pick_rim"]["rim_uv"], previous["pick_rim"]["rim_uv"]
            )
            if self.reference is not None:
                estimate = self.reference[len(self.decisions)]
                np.testing.assert_array_equal(fields["control_mm"], estimate["control_mm"])
            elif fields["k"] != 2:
                np.testing.assert_array_equal(fields["control_mm"], previous["control_mm"])
            self.decisions.append(fields)
        else:
            assert kind == "correction"
            reference = self.corrections[len(self.axes)]
            if fields["k"] == 1 and self.reference is not None:
                frame = self.reference[len(self.decisions) - 1]
                np.testing.assert_array_equal(fields["local_mm"], frame["bounded_mm"])
                np.testing.assert_array_equal(fields["target_z_m"], reference["target_z_m"])
            else:
                for key in ("target_z_m", "target_xy_m", "base_xy_mm", "local_mm"):
                    np.testing.assert_array_equal(fields[key], reference[key])
            self.axes.append(fields["target_xy_m"])

    def pick(self, state):
        self.boundary = state
        raise PickBoundary


def recorded_dispatch(module, net, folder=RUN, reference=None):
    cfg, _, profile = live.settings()
    start = read_start(folder)
    plan = module.prepare(cfg, read_survey(folder, ("AF4", "BE3"), net), start, profile)
    io = Inputs(plan, folder, reference)
    cycle = module.Cycle(cfg, plan, start, io, net)

    # The motions already happened in the source order. Never generate a new state.
    def trim(stage, action):
        assert stage == 0
        np.testing.assert_array_equal(action, io.real[0]["bounded_mm"])
        io.movements.append("micro")

    cycle.approach = lambda: io.movements.extend(["approach", "source_view"])
    cycle.trim = trim
    cycle.move = lambda name, *args: io.movements.append(name)

    def unavailable(*args):
        raise AssertionError("There is no physical grasp feedback in this order")

    # Keep each historical controller paired with its own release of the GUI workflow.
    staged_cycle = import_module(module.__package__ + ".gui.sequence").staged_cycle
    progress = []
    try:
        staged_cycle(cycle, unavailable, lambda stage, text: progress.append(text))
    except NewStillsRequired:
        result = "new_stills_required"
    except PickBoundary:
        result = "pick_entry"
    except ValueError as exc:
        if str(exc) != "close_not_confirmed":
            raise
        result = str(exc)
    else:
        raise AssertionError("Unrecorded action")
    assert io.frame_count == len(io.decisions) == 6 and io.sample_count == 12
    assert io.movements == [r["name"] for r in events(folder) if r["kind"] == "segment"]
    assert len(io.axes) == 3
    last = cycle.current.pose
    offset = np.linalg.norm(plan.reg.rack_xyz(last)[:2] - plan.reg.axis[0]) * 1000
    zerr = (last[2] - plan.reg.grip_z_m) * 1000
    checks = [
        confirm_close(r["control_mm"], r["confirmation_height_mm"])
        for r in io.decisions
        if r["k"] == 2
    ]
    report = dict(
        branch=result,
        steps=io.movements,
        progress=progress,
        next_live_only_call="Station.pick" if io.boundary is not None else None,
        images=io.frame_count,
        checks=checks,
        last_xy_to_command_mm=float(offset),
        last_z_to_grip_datum_mm=float(zerr),
        static_position_only=bool(offset <= 1 and abs(zerr) <= TOL * 1000),
        dot=float(io.decisions[-2]["bounded_mm"][:2] @ io.decisions[-1]["bounded_mm"][:2]),
        confirmations=[
            dict(
                name=r["label"],
                used_mm=r["control_mm"].tolist(),
                height_mm=r["confirmation_height_mm"],
                target_uv=np.asarray(r["pick_rim"]["axis_uv"]).tolist(),
                rim_uv=np.asarray(r["pick_rim"]["rim_uv"]).tolist(),
            )
            for r in io.decisions
            if r["k"] == 2
        ],
        live_checkpoints_available=False,
        hardware_operated=False,
        grip_result=None,
    )
    return report


@pytest.fixture(scope="module")
def net():
    return Policy()


@pytest.fixture(scope="module")
def predictions(net):
    return replay(RUN, net)["predictions"]


def test_original_p1_refuses_same_order(net):
    original = recorded_dispatch(previous, net)
    assert original["branch"] == "close_not_confirmed" and original["checks"] == [False, False]
    assert original["next_live_only_call"] is None


def test_historical_p2_reaches_grip_with_unchanged_order_and_motion(net):
    check = recorded_dispatch(current, net)
    assert check["checks"] == [False, True] and check["dot"] < 0
    assert check["branch"] == "pick_entry" and check["next_live_only_call"] == "Station.pick"
    assert check["static_position_only"]
    assert check["steps"].count("retry") == 1 and "correct_0_2" not in check["steps"]
    assert check["grip_result"] is None


def test_last_frame_refused_by_old_projection_only(predictions):
    initial, last = predictions[3], predictions[5]
    assert initial["frame_confirmation_only"] is False
    assert last["frame_confirmation_only"] is True and last["p1_extra_correction"] is False
    assert not last["network_confirmation_only"]
    assert abs(last["control_mm"][2]) == pytest.approx(0.15427946)
    assert last["confirmation_height_mm"] == pytest.approx(0.177)
    for row, expected in zip((initial, last), (0.195167288, 0.043425068)):
        assert row["pick_rim"]["reference"] == "pre_grip_uv"
        assert np.linalg.norm(row["control_mm"][:2]) == pytest.approx(expected, abs=1e-7)
        np.testing.assert_allclose(row["control_mm"][:2], row["pick_rim"]["p0_xy_mm"], atol=1e-7)
    assert not confirm_close(last["control_mm"], initial["confirmation_height_mm"])
    assert not confirm_close(initial["control_mm"], last["confirmation_height_mm"])


def test_station_journal_exposes_applied_reference(predictions):
    snap = predictions[-1]
    log = object.__new__(session.PanelIO)
    log.rig = Mock()
    ui = Mock(stopping=False)
    with (
        patch.object(session.Station, "record"),
        patch.object(session, "snapshots", return_value={}),
        patch.object(session, "emit") as send,
    ):
        log.record(
            "v10_rgb",
            pose=snap["flange_pose_m_rad"],
            after_inference_pose=snap["flange_pose_m_rad"],
            **snap,
        )
        d = send.call_args.kwargs
        json.dumps(d, allow_nan=False)
        assert d["aim"]["reference"] == "pre_grip_uv"
        Window.receive(ui, dict(kind="decision", **d))
        notes = [v.args[0] for v in ui.note.call_args_list]
        assert any("408.57" in n and "408.40" in n for n in notes)
        assert any("0.043" in n and "0.154" in n for n in notes)


def test_force_guard_has_no_new_preclose_samples():
    _, opts, profile = live.settings()
    assert (RUN / "pick_evidence/feedback.jsonl").read_bytes() == b""
    evidence = SimpleNamespace(samples=[], target_m=profile["grip_width_m"])
    with pytest.raises(ValueError, match="缺少闭爪前空爪基线"):
        ForceGrip(evidence, opts, profile, {})


def test_prior_real_force_baseline_separate_from_p2_inputs():
    # OLD is a different, already completed measurement. Never substitute it for live samples.
    _, opts, profile = live.settings()
    older = json.loads((OLD / "io.json").read_bytes())
    samples = [
        json.loads(s) for s in (OLD / "pick_evidence/feedback.jsonl").read_bytes().splitlines()
    ]
    before = [x for x in samples if x["phase"] == "after_descent"]
    target = older["jaw_requests"][0]["width_m"]
    old = SimpleNamespace(samples=before, target_m=target)
    control = ForceGrip(old, opts, profile, {})
    assert (
        older["grip_attempted"]
        and older["lift_confirmed"]
        and control.command == profile["grip_width_m"]
    )
    assert control.floor < opts["grip_force_n"]


def test_prior_rack_only_reference_still_recognizes_af4(net, predictions):
    from v5_dual.servo import clip_step
    from v10_dual_p11.pick_optics import REFERENCE, PickOptics

    survey = read_survey(RUN, ("AF4", "BE3"), net)
    held = REFERENCE["anchors"]
    sets = [
        [r for r in held if "_AF4_" not in r["order"]],
        [r for r in held if r["lift"] == "d415"],
    ]
    sets.extend([r for r in held if r != left] for left in held)
    from v10_dual_p2.replay import replay as replay_p2

    baseline = replay_p2(RUN, net)["predictions"]
    alternate_rechecks = []
    for refs in sets:
        estimator = PickOptics(survey, refs)
        checks = []
        for row in predictions[3::2]:
            pic = rgb(RUN / (row["label"] + "_wrist.png"))
            raw = row["raw_mm"].copy()
            measured = row["flange_pose_m_rad"][2] * 1000
            result = estimator.measure(pic, measured, 0.0, clip_step(2, raw)[:2])
            raw[:2] = result["xy_mm"]
            checks.append(confirm_close(raw, row["confirmation_height_mm"]))
        assert checks == [False, True]
        # The historical P2 action still requests no recheck for every subset.
        assert baseline[-2]["bounded_mm"][:2] @ clip_step(2, raw)[:2] < 0
        dot = predictions[-2]["bounded_mm"][:2] @ clip_step(2, raw)[:2]
        alternate_rechecks.append(bool(dot > 0))
    # Alternative calibrations are diagnostics, never chosen on the workcell.
    assert alternate_rechecks == [True, False, True, False, False, True]
    assert predictions[-1]["p1_extra_correction"] is False


def test_the_smaller_estimate_is_not_selected_at_runtime(net):
    from v10_dual_p1.replay import replay as replay_previous

    old_order = Path(
        "output/ppo/v10_dual_p0/20261227_165442_313481_v10_gui/20261227_165515_224735_AF4_BE4_pick"
    )
    old = replay_previous(old_order, net)["predictions"][3]
    new = replay(old_order, net)["predictions"][3]
    assert np.linalg.norm(old["control_mm"][:2]) < 0.154
    assert np.linalg.norm(new["control_mm"][:2]) > 0.154
    assert new["pick_rim"]["reference"] == "pre_grip_uv"
    assert new["frame_confirmation_only"] is False
