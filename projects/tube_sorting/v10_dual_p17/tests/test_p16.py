"""P15 AF4/BF4 regression. File input and an explicit clock, never open a device.

Only the two endpoints came from stationary_stop. Continued packets, faults and
operator replies below exercise software contracts, not a completed real stop.
"""

from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from copy import copy
import json
from inspect import signature

import numpy as np
import pytest

from ppo import hardware, live, motion
from ppo.execute import held
from ppo.policy_io import Reading
from tube_sorting.common.hardware import piper_driver
from tube_sorting.common.recording.central_pick import CONTACT_SAMPLES
from v5_dual.servo import confirm_insert
from v10_dual_p15.gui import session as baseline
from v10_dual_p17 import controller
from v10_dual_p17.archive import events, read_start, read_survey
from v10_dual_p17.gui import protocol, session
from v10_dual_p17.policy import Policy

ORDER = Path("output/ppo/v10_dual_p15/20261229_005001_974377_v10_gui/"
             "20261229_005024_398679_AF4_BF4_pick")


class Clock:
    def __init__(self):
        self.t = 0.

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


@pytest.fixture(scope="module")
def field():
    cfg, opts, profile = live.settings()
    net = Policy()
    initial = read_start(ORDER)
    survey = read_survey(ORDER, ("AF4", "BF4"), net)
    plan = controller.prepare(cfg, survey, initial, profile)
    log = events(ORDER)
    stop = log[-1]
    assert stop["kind"] == "stationary_stop"
    last = next(r for r in reversed(log) if r["kind"] == "command")
    low = next(r for r in reversed(log) if r["kind"] == "v10_rgb")
    axis = next(r for r in reversed(log) if r["kind"] == "place_reference")
    goal = next(r for r in reversed(log) if r["kind"] == "correction")
    assert axis["segment_name"] == "correct_1_2"
    assert confirm_insert(np.array(low["control_mm"]), low["confirmation_height_mm"])

    def sample(phase):
        return Reading(np.array(stop[phase+"_pose"]), np.array(stop[phase+"_q"]),
                       last["width_m"], stop[phase+"_stamp"], last["force_n"])

    return NS(cfg=cfg, opts=opts, plan=plan, net=net, initial=initial, last=last, axis=axis,
              insert_xy=np.array(goal["insert_xy_m"]), a=sample("before"), b=sample("after"),
              fault=stop["reason"], span=stop["after_stamp"] - stop["before_stamp"])


class Files(session.PanelIO):
    def __init__(self, f, clock, mode, delay):
        self.field, self.timer, self.mode, self.delay = f, clock, mode, delay
        self.opts, self.profile = f.opts, f.plan.profile
        self.rig = NS(out=ORDER, pair=("AF4", "BF4"), config=f.cfg)
        self.events, self.images, self.monitor = [], [], []
        self.window_complete = False
        self.dev = NS(moving=False)
        self.clock, self.tracking = hardware.Clock(), hardware.Tracking()
        self.old_stamps = dict.fromkeys(("joint", "tcp", "grip", "status"), f.a.stamp)
        self.hold_forces = deque(maxlen=CONTACT_SAMPLES)
        self.driver = NS(robot=NS(get_arm_status=self.status))

    def status(self):
        active = int(self.mode == "busy")
        return NS(timestamp=self.stamp(), msg=NS(motion_status=active))

    def stamp(self):
        return self.field.a.stamp + (0. if self.mode == "stale" else self.timer.t)

    def endpoint(self):
        later = self.timer.t >= self.delay
        if self.mode == "drift":
            later = int(self.timer.t * 10) % 2 == 1
        if self.mode == "after_window" and self.window_complete:
            later = False
        if self.mode == "photo_shift" and self.images:
            later = False
        return self.field.b if later else self.field.a

    def check(self):
        if self.mode == "cancel" and self.timer.t >= .2:
            raise InterruptedError("cancelled during settle")

    def read(self):
        self.check()
        if self.mode == "end_of_record":
            if self.monitor:
                raise EOFError("no further recorded feedback")
            self.timer.t = self.field.span
        if self.mode == "pause_gap" and .30 < self.timer.t < .9:
            self.timer.t = .90
        row = self.endpoint()
        if self.mode == "late_can" and .12 <= self.timer.t < .39:
            raise ValueError("Stale/regressing CAN joint")
        if self.mode == "off_axis" and .12 <= self.timer.t < .39:
            row = replace(row, pose=row.pose + np.array([.0025, 0, 0, 0, 0, 0]))
        force = -.06 if self.mode == "slip" and .12 <= self.timer.t < .39 else row.force
        self.monitor.append((self.timer.t, force))
        self.old_stamps = dict.fromkeys(("tcp", "joint", "grip", "status"), self.stamp())
        if self.mode == "frozen_grip":
            self.old_stamps["grip"] = self.field.a.stamp
        held(dict(width_m=row.width, gripper_source_s=self.old_stamps["grip"], force_n=force),
             self.profile, self.hold_forces)
        self.previous = replace(row, stamp=self.stamp(), force=force)
        return self.previous

    def settle(self, p, q, check, *, deadline=None):
        self.window_complete = True
        return super().settle(p, q, check, deadline=deadline)

    def watch_contact(self):
        pass  # P15 has already completed lift and transfer; held() runs at every poll.

    def record(self, kind, **data):
        self.events.append((kind, data))

    def photo(self, label, ref):
        self.images.append((label, self.timer.t, ref))
        self.timer.sleep(self.field.span)
        return ("wrist", "side")  # Input markers for the test-only decision below.

    def issue(self, *args, **kw):
        raise AssertionError("no motion during operator handoff")

    jaw = place = issue


def handoff(f, mode="normal", delay=None):
    clock = Clock()
    io = Files(f, clock, mode, f.span if delay is None else delay)
    arm = controller.Cycle(f.cfg, f.plan, f.initial, io, f.net)
    arm.gate.closed = arm.gate.lifted = arm.gate.transport = arm.gate.arrived = True
    arm._orient(arm.reg, 1)
    arm.reg.axis[1] = f.axis["feedback_axis_m"]
    arm.command = np.array(f.last["pose"])
    arm.last_q = np.array(f.last["q"])
    arm.insert_xy = f.insert_xy.copy()
    arm.current = f.a
    owner = NS(rig=io.rig, guard=Mock())
    return owner, arm, clock


def run(owner, arm, clock, *, old=False, action="place_auto", loaded=False, check_fault=None, dispatch=None):
    mod = baseline if old else session
    ph, cmd = ("loaded", "place_auto") if loaded else ("aligned", "insert")
    ui = baseline.ask.__globals__ if old else protocol.__dict__
    ticket = "exact-pair-ticket"
    answer = dict(ticket=ticket, action=action, pair=owner.rig.pair)
    with ExitStack() as context:
        for obj in (hardware, controller, piper_driver):
            context.enter_context(patch.object(obj, "time", clock))
        context.enter_context(patch.object(ui["secrets"], "token_hex", return_value=ticket))
        context.enter_context(patch.object(ui["select"], "select", return_value=([1], [], [])))
        context.enter_context(patch.object(ui["sys"], "stdin",
                                          NS(readline=lambda: json.dumps(answer))))
        context.enter_context(patch.dict(ui, emit=Mock()))
        context.enter_context(patch.object(mod, "progress", Mock()))
        if old:
            mod.Session.pause(owner, ph, cmd, arm)
        elif loaded:
            assert mod.Session.authorize_place(owner, arm) == arm.reg.pair
        else:
            # Keep all original P16 feedback faults. Simulate only the new
            # decision boundary and stop before any call to the motion adapter.
            arm.io.verify_binding = owner.guard
            arm.before_k2 = copy(arm.actor)
            axis = arm.insert_xy + controller.RELEASE_OFFSET_M * arm.rotations[1][:2, 0]
            if check_fault == "target":
                axis += np.array([.00045, 0.])
            sample = np.array([.35 if check_fault=="aperture" else .1, .1,
                               .41 if check_fault=="z" else -.11])
            row = dict(xy_m=axis, in_cell=check_fault!="slot", inliers=10)
            frame = dict(place_rim=row, control_mm=sample, raw_mm=sample)
            vision = context.enter_context(patch.object(controller.Prepared, "decision", return_value=frame))
            if check_fault == "camera":
                vision.side_effect = ValueError("cannot confirm slot")
            if check_fault == "height":
                context.enter_context(patch.object(arm, "height_mm", return_value=31.26))
            context.enter_context(patch.object(controller.StationCycle, "insert_release_press",
                                               dispatch if dispatch is not None else Mock()))
            arm.insert_release_press(authorized_pair=arm.reg.pair)
        return ui["emit"].call_args_list


def test_station_wait_matches_driver_defaults():
    params = signature(piper_driver.PiperHardware.wait_for_tcp_still).parameters
    assert controller.PLACE_STILL_S == params["stable_duration_s"].default
    assert controller.PLACE_STILL_ROT_RAD == params["orientation_span_rad"].default
    assert controller.PLACE_STILL_TIMEOUT_S == params["timeout_s"].default


def test_exact_p15_failure_before_prompt(field):
    owner, arm, clock = handoff(field)
    with pytest.raises(motion.StationaryMotion) as error:
        run(owner, arm, clock, old=True)
    assert str(error.value) == field.fault
    assert [k for k, _ in arm.io.events] == ["operator_wait", "stationary_stop"]
    owner.guard.assert_not_called()


@pytest.mark.parametrize("delay", [0., .03, None, .14, .32, .55, float("inf")])
def test_stopped_before_recheck_and_automatic_insert(field, delay):
    owner, arm, clock = handoff(field, delay=delay)
    prompts = run(owner, arm, clock)
    label, at, state = arm.io.images[0]
    assert label == "aligned_view" and len(arm.io.images) == 1
    assert at >= controller.PLACE_STILL_S
    np.testing.assert_array_equal(state.q, (field.a if delay == float("inf") else field.b).q)
    kinds = [k for k, _ in arm.io.events]
    assert kinds.index("place_trim_arrival") < kinds.index("place_trim_ready") < kinds.index("place_recheck")
    assert kinds[-1] == "place_recheck"
    assert not prompts
    assert not arm.gate.dest_checked
    np.testing.assert_array_equal(arm.insert_xy, field.insert_xy)
    np.testing.assert_array_equal(arm.last_q, field.last["q"])
    np.testing.assert_array_equal(arm.command, field.last["pose"])
    owner.guard.assert_called_once()


@pytest.mark.parametrize("mode,exc,match", [
    ("end_of_record", EOFError, "no further recorded"),
    ("cancel", InterruptedError, "cancelled"),
    ("drift", TimeoutError, "未取得连续停稳反馈"),
    ("stale", TimeoutError, "未取得连续停稳反馈"),
    ("late_can", ValueError, "Stale/regressing"),
    ("slip", ValueError, "持管夹持力中位数不足"),
    ("off_axis", ValueError, "Outside destination axis"),
    ("busy", TimeoutError, "safety checkpoint"),
    ("frozen_grip", TimeoutError, "未取得连续停稳反馈"),
    ("after_window", motion.StationaryMotion, "停稳后反馈再次变化"),
])
def test_no_photo_when_hold_unverified(field, mode, exc, match):
    owner, arm, clock = handoff(field, mode=mode)
    with pytest.raises(exc, match=match):
        run(owner, arm, clock)
    assert not arm.io.images and "operator_continue" not in [k for k, _ in arm.io.events]
    if mode == "end_of_record":
        np.testing.assert_array_equal(arm.io.previous.q, field.b.q)
        assert arm.io.previous.stamp == field.b.stamp
    owner.guard.assert_not_called()


def test_same_shift_after_new_photo_still_stops(field):
    owner, arm, clock = handoff(field, mode="photo_shift")
    with pytest.raises(motion.StationaryMotion, match="0.159831/0.15 mm"):
        run(owner, arm, clock)
    assert len(arm.io.images) == 1
    assert arm.io.events[-1][0] == "stationary_stop"
    assert "operator_wait" not in [k for k, _ in arm.io.events]
    owner.guard.assert_not_called()


def test_movement_at_loaded_observation_still_stops_authorization(field):
    owner, arm, clock = handoff(field)
    with pytest.raises(motion.StationaryMotion, match="0.159831/0.15 mm"):
        run(owner, arm, clock, action="place_auto", loaded=True)
    owner.guard.assert_not_called()


def test_loaded_observation_keeps_existing_path(field):
    owner, arm, clock = handoff(field, delay=float("inf"))
    prompts = run(owner, arm, clock, action="place_auto", loaded=True)
    assert [k for k, _ in arm.io.events] == ["operator_wait", "operator_continue"]
    assert arm.io.images[0][:2] == ("loaded_obs3", 0.)
    assert prompts[0].kwargs["stage"] == "loaded"


def test_pause_gap_cannot_count_as_stationary_time(field):
    owner, arm, clock = handoff(field, mode="pause_gap")
    run(owner, arm, clock)
    assert arm.io.images[0][1] >= .90 + controller.PLACE_STILL_S


def test_cannot_rebase_on_later_movement_during_binding_check(field):
    owner, arm, clock = handoff(field)
    guard = owner.guard
    guard.side_effect = lambda: setattr(arm.io, "mode", "photo_shift")
    with pytest.raises(motion.StationaryMotion, match="0.159831/0.15 mm"):
        run(owner, arm, clock)
    assert arm.io.events[-1][0] == "stationary_stop"
    assert not any(k == "place_recheck" for k, _ in arm.io.events)
    assert not arm.gate.dest_checked


@pytest.mark.parametrize("channel", ["joint", "tcp", "grip", "status"])
def test_both_exposures_follow_the_last_sample_without_relabeling_joint_feedback(field, channel):
    _, arm, _ = handoff(field)
    io = arm.io
    io.old_stamps[channel] = field.b.stamp
    io.pair = Mock(return_value=(NS(color=None), None))
    with patch("v5_dual.station.station_rgb"):
        session.PanelIO.photo(io, "aligned_view", field.a)
    io.pair.assert_called_once_with("aligned_view", after_s=field.b.stamp, side_after_s=field.b.stamp)
    assert field.a.stamp < field.b.stamp


def test_loaded_camera_boundary_unchanged(field):
    _, arm, _ = handoff(field)
    io = arm.io
    io.old_stamps["status"] = field.b.stamp
    io.pair = Mock(return_value=(NS(color=None), None))
    with patch("v5_dual.station.station_rgb"):
        session.PanelIO.photo(io, "loaded_obs3", field.a)
    io.pair.assert_called_once_with("loaded_obs3", after_s=field.a.stamp, side_after_s=field.a.stamp)
