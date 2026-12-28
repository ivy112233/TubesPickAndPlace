"""File-only K0 regression. Archived input, FK at two endpoints, no plant or transport."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

import numpy as np
import pytest

from ppo import live, hardware
from ppo.motion import StationaryMotion
from ppo.policy_io import Reading, tool_xyz
from tube_sorting.common.hardware import piper_driver
from v10_dual_p6 import controller as p6
from v10_dual_p10 import controller
from v10_dual_p10.archive import events, read_start, read_survey, rgb
from v10_dual_p10.gui import session
from v10_dual_p10.policy import Policy
from v10_dual_p10.replay import replay

ORDER = Path(
    "output/ppo/v10_dual_p6/20261227_212840_223224_v10_gui/"
    "20261227_212911_386218_AD4_BF4_pick"
)


class CaptureBoundary(Exception):
    """Reached the request for a new K0 photo. The archive ends here."""


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, duration):
        self.t += duration


class LogInputs(session.PanelIO):
    """No constructor for the station/driver. Never call through to a device."""

    def __init__(self, cfg, opts, profile, log, clock, mode, change_s):
        self.opts, self.profile, self.timer, self.mode = opts, profile, clock, mode
        self.rig = SimpleNamespace(config=cfg)
        self.dev = SimpleNamespace(moving=False)
        self.clock = hardware.Clock()
        self.tracking = hardware.Tracking()
        self.old_stamps = {}
        self.events, self.calls, self.cameras = [], [], []
        self.arrival_at = None
        self.commands = [v for v in log if v["kind"] == "command" and v["k"] == 2]
        self.change_s = change_s
        robot = SimpleNamespace(
            get_arm_status=lambda: SimpleNamespace(
                msg=SimpleNamespace(motion_status=0), timestamp=1 + clock.t
            ),
            get_tcp_pose=self.feedback,
        )
        self.driver = SimpleNamespace(robot=robot, _check_cancelled=self.check)
        self.driver.wait_for_tcp_still = lambda **kw: piper_driver.PiperHardware.wait_for_tcp_still(
            self.driver, **kw
        )

    def record(self, kind, **row):
        self.events.append((kind, row))

    def check(self):
        if self.mode == "stop" and self.arrival_at is not None and self.timer.t > self.arrival_at:
            raise InterruptedError("stop during wait")

    def feedback(self):
        # An unknown transition time is varied in a software timing test.
        # Only the two endpoints inferred from the log are supplied.
        stamp = 1.0 if self.mode == "stale" else self.timer.t + 1
        late = self.timer.t - self.arrival_at >= self.change_s
        if self.mode == "drifting":
            late = len(self.calls) % 2 == 0
        self.calls.append((self.timer.t, late))
        return SimpleNamespace(msg=(self.late if late else self.early).pose, timestamp=stamp)

    def read(self):
        self.check()
        if len(self.calls) and self.mode == "can_fault":
            raise ValueError("Stale/regressing CAN joint")
        if not self.commands:
            sample = self.early
            if self.calls and self.mode != "after_proof_shift":
                sample = self.late if self.calls[-1][1] else self.early
            if self.mode == "old" and len(self.cameras) == 2:
                sample = self.late
        else:
            sample = self.first
        self.previous = replace(sample, stamp=1 + self.timer.t)
        self.old_stamps["tcp"] = self.previous.stamp
        return self.previous

    def issue(self, k, q, p, pct, check):
        # Match each recorded knot, including both cubic endpoints, before discarding.
        expected = self.commands.pop(0)
        assert expected["k"] == k and expected["percent"] == pct
        np.testing.assert_allclose(q, expected["q"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(p, expected["pose"], rtol=0, atol=1e-12)

    def watch_contact(self):
        pass  # Empty-jaw input, no contact task.

    def settle(self, p, q, check, **options):
        result = super().settle(p, q, check, **options)
        if self.arrival_at is None:
            self.arrival_at = self.timer.t
        return result

    def photo(self, label, current):
        self.cameras.append(label)
        if len(self.cameras) == 2 and self.mode != "old":
            self.request = (self.timer.t, current)
            raise CaptureBoundary
        return [rgb(ORDER / f"{label}_{s}.png") for s in ("wrist", "side")]

    def jaw(self, *args, **kwargs):
        raise AssertionError("No gripper command permitted")

    pick = jaw


def prepare_trace(net, mode, change_s=0.12):
    cfg, opts, profile = live.settings()
    start = read_start(ORDER)
    mod = p6 if mode == "old" else controller
    plan = mod.prepare(cfg, read_survey(ORDER, ("AD4", "BF4"), net), start, profile)
    log = events(ORDER)
    clock = Clock()
    io = LogInputs(cfg, opts, plan.profile, log, clock, mode, change_s)
    arm = mod.Cycle(cfg, plan, start, io, net)
    first, = [r for r in log if r["kind"] == "v10_rgb"]
    source = [r for r in log if r["kind"] == "command" and r["k"] == 1][-1]
    io.first = Reading(np.array(first["pose"]), np.array(first["q"]), source["width_m"], 0.0)
    arm.current = io.first
    arm.barriers = 2
    arm.last_q = np.array(source["q"])
    arm.command = np.array(source["pose"])
    held = np.array(json.loads((ORDER / "failure_hold.json").read_bytes())["joint_rad"])
    early = held.copy()
    early[0] = io.first.q[0]
    fk = arm.model.fk
    io.late = replace(io.first, q=held, pose=fk(held))
    io.early = replace(io.first, q=early, pose=fk(early))
    micro, = [r for r in log if r["kind"] == "micro_response"]
    np.testing.assert_allclose(
        1000 * (tool_xyz(io.early.pose) - tool_xyz(fk(io.first.q))),
        micro["actual_mm"], atol=1e-9, rtol=0,
    )
    return arm, io, clock

def replay_trim(net, mode="late", change_s=0.12):
    arm, io, clock = prepare_trace(net, mode, change_s)
    with (
        patch.object(piper_driver, "time", clock),
        patch.object(hardware, "time", clock),
        patch.object(controller, "time", clock),
    ):
        decision = arm.observe(0, 0)
        assert arm.counts == [1, 0]
        hidden = arm.actor.hidden.clone()
        arm.trim(0, controller.clip_step(0, decision))
        assert not io.commands
        assert arm.count == 16 and arm.barriers == 3
        np.testing.assert_array_equal(hidden, arm.actor.hidden)
        try:
            arm.observe(0, 0)
        except CaptureBoundary:
            assert io.cameras == ["pick_00_K0", "pick_01_K0"]
            assert arm.counts == [1, 0] and not arm.gate.closed
            np.testing.assert_array_equal(hidden, arm.actor.hidden)
            return arm, io
        raise AssertionError("Archive lacks a verified second exposure")


@pytest.fixture(scope="module")
def net():
    return Policy()


def test_p6_stops_on_the_delayed_feedback(net):
    with pytest.raises(StationaryMotion, match="0.488661/0.15 mm"):
        replay_trim(net, "old")


@pytest.mark.parametrize("delay", [0.0, 0.060, 0.085, 0.120, 0.307, 0.450, 0.590])
def test_p7_waits_for_late_position_before_asking_for_fresh_images(net, delay):
    arm, io = replay_trim(net, change_s=delay)
    at, requested = io.request
    np.testing.assert_array_equal(requested.q, io.late.q)
    assert at - next(t for t, late in io.calls if late) >= 0.6
    kinds = [kind for kind, _ in io.events]
    assert kinds.count("v10_rgb") == 1
    assert kinds.index("pick_trim_arrival") < kinds.index("pick_trim_ready") < kinds.index("p0_response")
    assert len([1 for _, row in io.events if row.get("segment_name") == "micro"]) == 1
    assert not io.commands and arm.count == 16


def test_unmoving_j1_is_not_forced_to_follow_the_demand(net):
    arm, io = replay_trim(net, change_s=float("inf"))
    np.testing.assert_array_equal(io.request[1].q, io.early.q)
    assert io.request[0] - io.arrival_at >= 0.6
    assert arm.count == 16


@pytest.mark.parametrize(
    "mode,exc,reason",
    [
        ("stop", InterruptedError, "stop during wait"),
        ("stale", RuntimeError, "did not remain stationary"),
        ("drifting", RuntimeError, "did not remain stationary"),
        ("after_proof_shift", StationaryMotion, "静止窗口"),
        ("can_fault", ValueError, "Stale/regressing CAN"),
    ],
)
def test_invalid_or_moving_feedback_cannot_authorize_a_new_photo(net, mode, exc, reason):
    with pytest.raises(exc, match=reason):
        replay_trim(net, mode)


def test_stationary_guard_after_exposure_still_stops_and_records_both_samples(net):
    arm, io, _ = prepare_trace(net, "late")
    io.commands.clear()
    io.calls = [(1.0, True)]
    with pytest.raises(StationaryMotion, match="0.488661/0.15 mm"):
        io.stationary(io.early)
    assert not io.cameras
    kind, data = io.events[-1]
    assert kind == "stationary_stop"
    np.testing.assert_array_equal(data["before_q"], io.early.q)
    np.testing.assert_array_equal(data["after_q"], io.late.q)


def test_partial_record_never_advances_the_gru_twice(net):
    data = replay(ORDER, net)
    assert data["counts"] == [1, 0]
    assert data["uncommitted_images"] == ["pick_01_K0"]
    assert "StationaryMotion" in data["source_error"]
    assert not data["still_frames"] and data["still_review"] is None
    assert not data["source_io"]["grip_attempted"]
    assert data["closed_loop_outcome"] is None
