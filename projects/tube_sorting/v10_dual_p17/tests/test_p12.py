"""P12 regressions use the AG5 record. No device, controller or simulator is started."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ppo import live
from v5_dual.placement import prepare
from tube_sorting.common.recording.central_pick import CONTACT_MIN_N, CONTACT_SAMPLES
from tube_sorting.common.workflow import central_auto, central_insert as insert
from tube_sorting.common.workflow.central_grip import ForceGrip
from tube_sorting.common.workflow.errors import GripPause
from tube_sorting.common.workflow.types import RobotSnapshot

from v10_dual_p17 import shallow

ORDER = Path("output/ppo/v10_dual_p11/20261228_003759_855595_v10_gui/"
             "20261228_003830_363350_AG5_BF3_pick")


def read(name):
    return json.loads((ORDER / name).read_bytes())


class Recorded:
    """Append only the named archived sample, in the same form as CentralPickEvidence."""

    def __init__(self, rows, width):
        self.samples = [r for r in rows if r["phase"] == "after_descent"]
        self.target_m = width
        self.moves = iter(r for r in rows if r["phase"] == "down_01")

    def record(self, phase, *, target_z_m):
        row = next(self.moves)
        assert row["phase"] == phase and row["target_z_m"] == target_z_m
        self.samples.append(row)


@pytest.fixture
def ag5():
    cfg, opts, _ = live.settings()
    rows = [json.loads(s) for s in (ORDER / "pick_evidence/feedback.jsonl").read_bytes().splitlines()]
    profile = read("geometry.json")["profile"]
    report = read("io.json")
    profile["held_width_m"] = report["held_width_m"]
    e = Recorded(rows, profile["grip_width_m"])
    grip = ForceGrip(e, opts, profile, {})
    grip.command = report["grip_control"]["last_command_m"]
    assert grip.floor == pytest.approx(report["grip_control"]["contact_floor_n"])
    before = [r for r in rows if r["phase"] == "before_insert"]
    e.samples.extend(before)
    central_auto.check_station(e.samples, "before_insert", profile)
    start = RobotSnapshot(**read("pick_evidence/before_insert.json")["verified_feedback"])
    plan = read("placement/down_01_plan.json")
    axis = np.array(read("placement/precheck.json")["axis_m"])
    ctx, preview = prepare(cfg, profile, start, axis)
    np.testing.assert_array_equal(plan["tcp_path"][-1], preview["down"]["tcp_path"][-1])
    down = [r for r in rows if r["phase"] == "down_01"]
    assert down[-1] == read("placement/motion_failure.json")["latest_feedback"]
    return SimpleNamespace(evidence=e, profile=profile, before=before, down=down, grip=grip, rig=SimpleNamespace(config=cfg),
                           start=start, ctx=ctx, plan=plan, report={}, check=Mock())


def feed(io):
    stream = shallow.DescentFeedback(io)
    for _ in io.down:
        stream.record("down_01", target_z_m=insert.RELEASE_Z_M)


def test_ag5_first_five_are_not_smoothed_then_immediate_pause(ag5):
    assert CONTACT_MIN_N == 0.1 and CONTACT_SAMPLES == 5
    with pytest.raises(shallow.ForceDip) as fault:
        feed(ag5)
    assert isinstance(fault.value, GripPause)
    assert ag5.evidence.samples[-6:] == ag5.down
    assert ag5.down[-1]["force_n"] == -0.097
    assert np.median([-r["force_n"] for r in ag5.down[-5:]]) == 0.135
    assert all(r["width_m"] == 0.00483 for r in ag5.down)


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -float("inf"), 0., .097, .14, -3.01])
def test_invalid_signal_never_a_dip(ag5, bad):
    ag5.down[-1]["force_n"] = bad
    with pytest.raises(ValueError):
        feed(ag5)


def test_stale_never_a_dip(ag5):
    ag5.down[-1]["fresh"] = False
    with pytest.raises(ValueError):
        feed(ag5)


@pytest.mark.parametrize("effort", [CONTACT_MIN_N, .135])
def test_boundary_still_passes(ag5, effort):
    ag5.down[-1]["force_n"] = -effort
    feed(ag5)
    assert ag5.evidence.samples[-6:] == ag5.down


def test_precise_dip_is_eligible_for_still_evidence_only(ag5):
    with pytest.raises(shallow.ForceDip):
        feed(ag5)
    shallow.check_trigger(ag5, ag5.ctx, ag5.start, ag5.down)
    with pytest.raises(ValueError):
        shallow.check_window(ag5, ag5.ctx, "insert_hold", ag5.start, ag5.down[-1], .00483)


def test_positive_control_recorded_before_insert_not_a_recovery(ag5):
    row = ag5.evidence.samples[-CONTACT_SAMPLES-1]
    result = shallow.check_window(ag5, ag5.ctx, "before_insert", ag5.start, row, .00483)
    assert result["passed"] and result["median_n"] == pytest.approx(.143)
    assert "before_insert" not in ag5.grip.log
    with pytest.raises(ValueError):
        shallow.check_window(ag5, ag5.ctx, "insert_hold", ag5.start, ag5.down[-1], .00483)
    # Even renamed archived rows predate the trigger.
    for r in ag5.before:
        r["phase"] = "insert_hold"
    with pytest.raises(ValueError, match="重复或倒退"):
        shallow.check_window(ag5, ag5.ctx, "insert_hold", ag5.start, ag5.down[-1], .00483)


@pytest.mark.parametrize("bad", [
    "reversed", "stalled", "axis", "jaw", "status", "stale_status", "low_z", "empty", "inclined", "stopped", "no_motion",
])
def test_concurrent_fault_blocks_review(ag5, bad):
    row = ag5.down[-1]
    if bad == "axis":
        row["flange_pose"][0] += .003
    elif bad == "reversed":
        row["flange_pose"][2] += .003
    elif bad == "stalled":
        row["captured_at"] += insert.PROGRESS_WINDOW_S
    elif bad == "low_z":
        row["flange_pose"][2] = insert.RELEASE_Z_M - .002
    elif bad == "jaw":
        row["width_m"] += .002
    elif bad == "empty":
        row["width_m"] = .0045
    elif bad == "status":
        row["motion"]["err_code"] = 1
    elif bad == "stopped":
        row["motion"]["motion_status"] = 0
    elif bad == "no_motion":
        row["motion"]["motion_status"] = None
    elif bad == "inclined":
        row["flange_pose"][4] += .05
    else:
        row["motion"]["status_advanced"] = False
    with pytest.raises(ValueError):
        shallow.check_trigger(ag5, ag5.ctx, ag5.start, ag5.down)


@pytest.mark.parametrize("bad", [
    "fresh", "short", "command", "stamps", "width_shift", "joint", "axis", "slip", "zero",
    "low", "over", "high_floor", "missing", "disabled", "no_tcp", "invalid", "reverse",
])
def test_previous_good_window_cannot_hide_one_abnormal_read(ag5, bad):
    previous = ag5.evidence.samples[-6]
    r = ag5.before[-1]
    if bad == "fresh":
        r["fresh"] = False
    elif bad == "short":
        ag5.evidence.samples.pop()
    elif bad == "command":
        r["phase"] = "down_01"
    elif bad == "stamps":
        r["gripper_source_s"] = ag5.before[-2]["gripper_source_s"]
    elif bad == "no_tcp":
        r["tcp_source_s"] = ag5.before[-2]["tcp_source_s"]
    elif bad == "width_shift":
        r["width_m"] += .0003
    elif bad == "slip":
        r["width_m"] = .0045
    elif bad == "joint":
        r["motion"]["arm_status"] = 1
    elif bad == "axis":
        r["flange_pose"][2] -= .0003
    elif bad == "disabled":
        r["motion"]["status_fresh"] = False
    elif bad == "high_floor":
        for sample in ag5.before:
            sample["force_n"] = -.11
    else:
        r["force_n"] = dict(low=-.097, zero=0., invalid=float("nan"), reverse=.13, over=-.5,
                            missing=None)[bad]
    with pytest.raises(ValueError):
        shallow.check_window(ag5, ag5.ctx, "before_insert", ag5.start, previous, .00483)


def replay_transport(io, monkeypatch, *, fail_hold=False):
    """Run production callback and exception handling on the recorded six input packets.

    Use unbound methods with inert endpoints. Never create a Piper driver, SDK, or device.
    """
    from functools import partial
    from tube_sorting.common.hardware import piper_driver
    from tube_sorting.common.hardware.piper import PiperAdapter
    from tube_sorting.common.motion.service import Transport

    trace = io.events = []
    samples = iter(io.down)
    row = {}

    def latest():
        row.update(next(samples))
        return SimpleNamespace(msg=row["flange_pose"])

    def status():
        return SimpleNamespace(msg=SimpleNamespace(**row["motion"]))

    def hold():
        trace.append(("hold", len(io.evidence.samples)))
        if fail_hold:
            raise RuntimeError("no hold acknowledgement")

    def target(pose, *, linear, keep_vertical):
        assert linear and keep_vertical
        np.testing.assert_array_equal(pose, io.plan["tcp_path"][-1])
        trace.append(("target", float(pose[2])))

    robot = SimpleNamespace(get_tcp_pose=latest, get_arm_status=status, set_speed_percent=Mock())
    driver = SimpleNamespace(robot=robot, _check_cancelled=io.check, _hold_after_callback_failure=hold,
                             command_tcp_target_nowait=target, snapshot=Mock(return_value=io.start))
    driver.move_to_tcp_target = partial(piper_driver.PiperHardware.move_to_tcp_target, driver)
    monkeypatch.setattr(piper_driver, "time", SimpleNamespace(monotonic=lambda: row.get("captured_at",
                        io.start.captured_at), sleep=lambda *_: None))
    adapter = SimpleNamespace(config=io.rig.config, driver=driver)
    adapter.move_tcp = partial(PiperAdapter.move_tcp, adapter)
    engine = SimpleNamespace(config=io.rig.config, hardware=adapter, context=None)
    engine.execute_prepared = partial(Transport.execute_prepared, engine)
    monkeypatch.setattr(insert, "_plan", lambda *_: deepcopy(io.plan))
    io.dev = SimpleNamespace(verify_pose=Mock(side_effect=AssertionError("missing post-hold readings")))
    io.driver = driver
    return engine


def test_p11_trigger_reproduced_through_original_driver_logic(ag5, monkeypatch, tmp_path):
    engine = replay_transport(ag5, monkeypatch)
    with pytest.raises(RuntimeError, match="连续插管夹持反馈失效或夹持力不足"):
        insert._move(ag5.dev, engine, ag5.ctx, ag5.start, insert.RELEASE_Z_M,
                     ag5.ctx["held_width"], ag5.evidence, "down_01", tmp_path)
    assert [a[0] for a in ag5.events] == ["target", "hold"]
    log = json.loads((tmp_path / "motion_failure.json").read_bytes())
    assert log["latest_feedback"] == ag5.down[-1]


@pytest.mark.parametrize("fault", ["dip", "failed_hold", "stale", "lost", "positive", "cancel"])
def test_driver_holds_before_review_and_no_missing_evidence_recovery(
        ag5, monkeypatch, tmp_path, fault):
    from v10_dual_p17 import placement
    engine = replay_transport(ag5, monkeypatch, fail_hold=fault == "failed_hold")
    expected = RuntimeError
    if fault == "stale":
        ag5.down[-1]["fresh"] = False
    if fault == "lost":
        ag5.down[-1]["force_n"] = None
    if fault == "positive":
        ag5.down[-1]["force_n"] = .097
    if fault == "cancel":
        ag5.check.side_effect = KeyboardInterrupt("STOP")
        expected = KeyboardInterrupt
    if fault == "dip":
        expected = EOFError
        def end(phase, **kw):
            assert phase == "insert_brake" and kw["wait_fresh"]
            ag5.events.append(("missing", phase))
            raise EOFError("no new record")

        def notice(kind, **details):
            assert kind == "insert_hold"
            ag5.events.append(("review", details["state"]))
            ag5.evidence.record = end

        ag5.record = notice
    with pytest.raises(expected):
        placement.descend(ag5, engine, ag5.ctx, ag5.start, tmp_path)
    trace = [] if fault == "cancel" else ["target", "hold"]
    if fault == "dip":
        trace.extend(["review", "missing"])
        assert ag5.report["insert_review"]["resumed"] is False
        log = json.loads((tmp_path / "hold_trigger.json").read_bytes())
        assert log["latest_feedback"] == ag5.down[-1]
    else:
        assert "insert_review" not in ag5.report
    assert [a[0] for a in ag5.events] == trace
    assert not (tmp_path / "release_started.json").exists()


# Interface counterexamples. All rows after the real EOF are explicit fixtures,
# never field observations. No hardware, plant simulation or image synthesis.
def review_fixture(io, monkeypatch, out, fault):
    from dataclasses import replace
    from ppo.policy_io import Reading, ga

    e = io.evidence
    e.samples.extend(io.down)
    trigger = io.down[-1]
    z = trigger["flange_pose"][2]
    offset = {"already_arrived": -.012, "reversed": .0012, "no_progress": io.start.tcp_pose[2]-z}
    pose = np.array(trigger["flange_pose"])
    pose[2] += offset.get(fault, 0.)
    if fault == "needs_xy":
        pose[0] -= .001
    held = replace(io.start, tcp_pose=pose, captured_at=trigger["captured_at"]+1.)
    anchor = Reading(held.tcp_pose, held.joint_rad, held.gripper_m, 1., -.143)
    io.old_stamps = dict(tcp=trigger["tcp_source_s"], grip=trigger["gripper_source_s"])
    now = trigger["captured_at"]
    io.events = []
    io.rig.out = out
    io.rig.pair = ("AG5", "BF3")
    io.read = Mock(return_value=anchor)
    if fault == "anchor_weak":
        io.read.return_value = replace(anchor, force=-.097)
    if fault == "anchor_drift":
        io.read.return_value = replace(anchor, width=.0045)
    io.stationary = Mock(return_value=anchor)
    io.dev = SimpleNamespace(verify_pose=Mock(return_value=held))
    io.driver = SimpleNamespace(wait_for_tcp_still=Mock(return_value=pose))
    if fault == "unstable":
        io.driver.wait_for_tcp_still.side_effect = TimeoutError("not still")
    if fault == "shift":
        io.driver.wait_for_tcp_still.return_value = io.start.tcp_pose

    def notice(kind, **fields):
        ga.encode(fields)
        io.events.append(kind)

    def photo(label, state):
        assert label == "insert_hold" and state is anchor
        if fault == "camera":
            raise RuntimeError("camera unavailable")
        io.events.append("pair")

    def append(label, force, apply):
        nonlocal now
        now += .05
        dt = now - trigger["captured_at"]
        r = deepcopy(trigger)
        r.update(phase=label, force_n=force, captured_at=now,
                 tcp_source_s=trigger["tcp_source_s"]+dt,
                 gripper_source_s=trigger["gripper_source_s"]+dt,
                 flange_pose=pose.tolist())
        r["motion"]["motion_status"] = 0
        r["motion"]["status_source_s"] += dt
        if apply:
            r["force_n"] = -.097
        e.samples.append(r)

    def brake(phase, *, wait_fresh):
        assert phase == "insert_brake" and wait_fresh
        io.events.append("brake")
        append(phase, -.135, fault == "brake_weak")
        if fault == "brake_width":
            e.samples[-1]["width_m"] += .0003
        if fault == "brake_status":
            e.samples[-1]["motion"]["err_code"] = 1
        if fault == "brake_stale":
            e.samples[-1]["fresh"] = False

    def checkpoint(label, position, width):
        if fault == "timeout":
            raise TimeoutError("feedback")
        io.events.append(label+"_feedback")
        assert width == io.ctx["held_width"]
        for i, row in enumerate(io.before):
            append(label, row["force_n"], fault == label and i == 2)
        if fault == "same_can":
            e.samples[-1]["tcp_source_s"] = e.samples[-2]["tcp_source_s"]

        if fault == "cancel":
            io.check.side_effect = KeyboardInterrupt("STOP")
        if fault == "wait_weak":
            io.stationary.return_value = replace(anchor, force=-.097)
        if fault == "wait_slip":
            io.stationary.return_value = replace(anchor, width=.0045)
        if fault == "pose_disagrees":
            moved = pose.copy()
            moved[0] -= .001
            io.dev.verify_pose.return_value = replace(held, tcp_pose=moved)

    def verify_binding():
        io.events.append("binding")
        if fault == "version":
            raise ValueError("signature changed")

    def endpoint(dev, engine, ctx, current, z, width, samples, name, output):
        io.events.append(name)
        assert io.events.count("binding") == 1 and name == "down_02"
        assert z == insert.RELEASE_Z_M and current is held
        np.testing.assert_array_equal(ctx["axis"][:2], pose[:2])
        np.testing.assert_array_equal(ctx["xy"], io.ctx["xy"])
        assert ctx["automatic"] is io.profile
        if fault == "second":
            e.record = lambda phase, target_z_m: append(phase, -.097, False)
            samples.record(name, target_z_m=z)
        return "endpoint-contract-only"

    monkeypatch.setattr(shallow, "monotonic", lambda: now)
    monkeypatch.setattr(insert, "_move", endpoint)
    e.record = brake
    e.checkpoint = checkpoint
    io.record = notice
    io.photo = photo
    io.verify_binding = verify_binding
    (out / "motion_failure.json").write_bytes((ORDER/"placement/motion_failure.json").read_bytes())
    return len(e.samples) - len(io.down)


@pytest.mark.parametrize("fault", [
    "ok", "version", "camera", "unstable", "shift", "already_arrived", "reversed", "no_progress",
    "same_can", "needs_xy", "insert_hold", "wait_weak", "wait_slip", "timeout", "cancel",
    "second", "pose_disagrees", "anchor_weak", "anchor_drift", "brake_weak", "brake_width",
    "brake_status", "brake_stale",
])
def test_verified_automatic_remainder_or_hard_stop(ag5, fault, monkeypatch, tmp_path):
    from ppo.policy_io import ga
    first = review_fixture(ag5, monkeypatch, tmp_path, fault)
    axis = ag5.ctx["axis"].copy()
    args = (ag5, None, ag5.ctx, ag5.start, first, tmp_path)
    if fault == "ok":
        assert shallow.automatic_remainder(*args) == "endpoint-contract-only"
        assert ag5.events == ["insert_hold", "brake", "pair", "insert_still", "binding",
                              "insert_hold_feedback", "insert_feedback", "insert_continue", "down_02"]
        assert ag5.report["insert_review"]["resumed"] is True
    else:
        error = {"camera": RuntimeError, "unstable": TimeoutError, "timeout": TimeoutError,
                 "cancel": KeyboardInterrupt}.get(fault, ValueError)
        with pytest.raises(error) as failed:
            shallow.automatic_remainder(*args)
        if fault == "second":
            assert "再次" in str(failed.value)
        assert not ag5.report["insert_review"]["resumed"]
    assert ag5.events.count("down_02") == int(fault in ("ok", "second"))
    assert ag5.events.count("insert_hold_feedback") <= 1
    assert not (tmp_path/"release_started.json").exists()
    np.testing.assert_array_equal(axis, ag5.ctx["axis"])
    ga.encode(ag5.report)


def test_single_order_confirmed_before_leaving_loaded_observation(ag5, monkeypatch):
    from v10_dual_p17.gui import session
    io = ag5
    io.rig.out, io.rig.pair = ORDER, ("AG5", "BF3")
    io.record = Mock()
    reading = SimpleNamespace(pose=io.start.tcp_pose, force=-.143, width=.00483)
    io.stationary = Mock(return_value=reading)
    io.photo = Mock()
    arm = SimpleNamespace(io=io, current=reading)
    owner = SimpleNamespace(guard=Mock(), rig=io.rig)
    question = Mock(return_value=("place_auto", io.rig.pair))
    monkeypatch.setattr(session, "ask", question)
    pair = session.Session.authorize_place(owner, arm)
    assert pair == io.rig.pair
    io.photo.assert_called_once_with("loaded_obs3", reading)
    assert question.call_args.args[:2] == ("loaded", ("place_auto",))
    assert question.call_args.kwargs["pair"] == io.rig.pair
    owner.guard.assert_called_once()
    assert io.record.call_args.args == ("operator_continue",)
    assert io.record.call_args.kwargs["action"] == "place_auto"


def test_gui_record_is_read_only(ag5):
    from v10_dual_p17.replay import insertion_record
    entry = insertion_record(ORDER, read("io.json"))
    assert entry["index"] == 6 and entry["force_n"] == -.097 and entry["required"] == 5
    assert entry["new_samples"] == 0 and entry["outcome"] is None
    assert not entry["review_state"]


def test_unchanged_v5_preflight_release_interlocks_and_press():
    import ast
    import inspect
    from v5_dual import placement as base
    from v10_dual_p17 import placement
    assert placement.prepare is base.prepare and placement.release is base.release

    def code(fn, split):
        parts = ast.parse(inspect.getsource(fn)).body[0].body
        pos, = (i for i, line in enumerate(parts)
                if isinstance(line, ast.Assign) and ast.unparse(line.value).startswith(split+"("))
        return ([ast.dump(p) for p in parts[:pos] if not ast.unparse(p).startswith("print(")],
                [ast.dump(p) for p in parts[pos+1:] if not ast.unparse(p).startswith("print(")])
    assert code(placement.execute, "descend") == code(base.execute, "insert._move")


@pytest.mark.parametrize("stop", ["upper", "outside", "wrong_axis", "failed_station", "clear"])
def test_actual_release_gate_after_descent(ag5, stop, tmp_path, monkeypatch):
    """Contract-only sentinel at the jaw boundary, including a previously reviewed attempt."""
    from dataclasses import replace
    from v10_dual_p17 import placement
    events = []
    ag5.rig.out = tmp_path
    ag5.driver = SimpleNamespace(robot=None)
    ag5.dev = SimpleNamespace(arm=None, snapshot=lambda: ag5.start)
    ag5.reg = SimpleNamespace(pair=("AG5", "BF3"))
    ag5.report["insert_review"] = dict(resumed=True)
    monkeypatch.setattr(placement.ga, "Transport", Mock(return_value=None))
    monkeypatch.setattr(placement, "prepare", lambda *args: (ag5.ctx, ag5.plan))
    p = np.array(ag5.plan["tcp_path"][-1])
    if stop == "outside":
        p[2] -= .0011
    if stop == "upper":
        p[2] += .0016
    if stop == "wrong_axis":
        p[0] += .0011
    outcome = replace(ag5.start, tcp_pose=p)
    monkeypatch.setattr(placement, "descend", lambda *args: outcome)
    monkeypatch.setattr(insert, "_verify", lambda _, snap, *args: snap)
    monkeypatch.setattr(insert, "_press_context", lambda *args: events.append("preflight_press"))

    def checkpoint(phase, *args):
        events.append(phase)
        ag5.evidence.samples = [dict(row, phase=phase) for row in ag5.before]
        if stop == "failed_station" and phase == "before_release":
            ag5.evidence.samples[-1]["fresh"] = False

    def jaw(*args):
        events.append("jaw_boundary")
        raise InterruptedError("no hardware")

    ag5.evidence.checkpoint = checkpoint
    monkeypatch.setattr(placement, "release", jaw)
    with pytest.raises(InterruptedError if stop == "clear" else ValueError):
        placement.execute(ag5, ag5.ctx["xy"])
    prefix = ["before_insert", "preflight_press", "before_release"]
    assert events == prefix + (["jaw_boundary"] if stop == "clear" else [])
    assert (tmp_path/"placement/release_started.json").exists() == (stop=="clear")


@pytest.mark.parametrize("fault", ["ok", "brake_weak", "insert_hold", "version", "camera", "second"])
def test_from_driver_hold_to_single_remainder_boundary(ag5, monkeypatch, tmp_path, fault):
    """One call through both branches. EOF is followed by explicit interface fixtures only."""
    from io import StringIO
    from v10_dual_p17 import placement
    from v10_dual_p17.gui import session
    move = insert._move
    engine = replay_transport(ag5, monkeypatch)
    original_trace = ag5.events
    first_record = ag5.evidence.record
    first = review_fixture(ag5, monkeypatch, tmp_path, fault)
    del ag5.evidence.samples[first:]
    driver = engine.hardware.driver
    driver.wait_for_tcp_still = ag5.driver.wait_for_tcp_still
    ag5.driver = driver
    on_hold = ag5.evidence.record
    endpoint = insert._move
    emitted = []
    ag5.stream = StringIO()
    ag5.rig.out = tmp_path
    monkeypatch.setattr(session, "emit", lambda kind, **data: emitted.append(json.dumps(dict(kind=kind, **data))))
    monkeypatch.setattr(session, "ask", Mock(side_effect=AssertionError("unexpected prompt")))
    panel = object.__new__(session.PanelIO)
    panel.rig = ag5.rig
    panel.stream = ag5.stream
    journal = ag5.record

    def record(kind, **data):
        journal(kind, **data)
        panel.record(kind, **data)

    ag5.record = record

    def descent(dev, tr, ctx, current, z, width, feedback, name, output):
        if name == "down_01":
            ag5.evidence.record = first_record
            try:
                return move(dev, tr, ctx, current, z, width, feedback, name, output)
            finally:
                ag5.evidence.record = on_hold
        assert [k for k, _ in original_trace] == ["target", "hold"]
        assert name == "down_02"
        assert ag5.report["insert_review"]["state"] == "remaining_requested"
        return endpoint(dev, tr, ctx, current, z, width, feedback, name, output)

    monkeypatch.setattr(insert, "_move", descent)
    args = ag5, engine, ag5.ctx, ag5.start, tmp_path
    if fault == "ok":
        assert placement.descend(*args) == "endpoint-contract-only"
    else:
        with pytest.raises(RuntimeError if fault == "camera" else ValueError):
            placement.descend(*args)
    assert [x for x, _ in original_trace] == ["target", "hold"]
    assert ag5.evidence.samples[first:first+6] == ag5.down
    assert ag5.events.count("down_02") == int(fault in ("ok", "second"))
    assert ag5.report["insert_review"]["resumed"] == (fault == "ok")
    assert len([x for x in emitted if json.loads(x)["kind"] == "prompt"]) == 0
    assert ag5.stream.getvalue().count('"insert_continue"') == int(fault in ("ok", "second"))
    assert json.loads((tmp_path/"hold_trigger.json").read_bytes())["latest_feedback"] == ag5.down[-1]
    assert not (tmp_path/"release_started.json").exists()


@pytest.mark.parametrize("unrelated", [False, True])
def test_normal_route_and_unrelated_fault_do_not_start_recovery(ag5, monkeypatch, tmp_path, unrelated):
    from v10_dual_p17 import placement
    fallback = Mock(side_effect=AssertionError("no recovery"))
    monkeypatch.setattr(shallow, "automatic_remainder", fallback)
    ag5.down[-1]["force_n"] = -CONTACT_MIN_N

    def first(dev, tr, ctx, start, z, width, evidence, name, out):
        assert name == "down_01" and ctx is ag5.ctx and start is ag5.start
        assert z == insert.RELEASE_Z_M and width == ctx["held_width"]
        for _ in ag5.down:
            evidence.record(name, target_z_m=z)
        if unrelated:
            raise GripPause("unrelated pause")
        return "normal_endpoint"

    ag5.dev = object()
    monkeypatch.setattr(insert, "_move", first)
    args = ag5, None, ag5.ctx, ag5.start, tmp_path
    if unrelated:
        with pytest.raises(GripPause, match="unrelated"):
            placement.descend(*args)
    else:
        assert placement.descend(*args) == "normal_endpoint"
    fallback.assert_not_called()
    assert "insert_review" not in ag5.report
