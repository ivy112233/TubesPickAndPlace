"""Unit tests for Quest teleoperation command mappings."""

from pathlib import Path
import sys


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from gripper_mapping import gripper_position_from_trigger  # noqa: E402
from handle_motion_guard import (  # noqa: E402
    handle_pose_is_stale,
    handle_pose_step_exceeds_limits,
)
from button_edge import RisingEdge  # noqa: E402

import numpy as np
import pytest


def test_released_trigger_opens_gripper():
    assert gripper_position_from_trigger(0.0, 0.07) == 0.07


def test_pressed_trigger_closes_gripper():
    assert gripper_position_from_trigger(1.0, 0.07) == 0.0


def test_trigger_is_clamped_to_valid_range():
    assert gripper_position_from_trigger(-1.0, 0.07) == 0.07
    assert gripper_position_from_trigger(2.0, 0.07) == 0.0


def test_invalid_trigger_fails_open():
    assert gripper_position_from_trigger("invalid", 0.07) == 0.07
    assert gripper_position_from_trigger(float("nan"), 0.07) == 0.07


def test_reset_button_fires_once_until_released():
    edge = RisingEdge()

    assert edge.update(False) is False
    assert edge.update(True) is True
    assert edge.update(True) is False
    assert edge.update(False) is False
    assert edge.update(True) is True


def test_handle_motion_guard_accepts_small_pose_step():
    previous = np.eye(4)
    current = np.eye(4)
    current[0, 3] = 0.02

    exceeded, translation_step, rotation_step = handle_pose_step_exceeds_limits(
        previous, current, 0.05, 0.175
    )

    assert exceeded is False
    assert translation_step == 0.02
    assert rotation_step == 0.0


def test_handle_motion_guard_rejects_large_translation_step():
    previous = np.eye(4)
    current = np.eye(4)
    current[2, 3] = 0.06

    exceeded, translation_step, rotation_step = handle_pose_step_exceeds_limits(
        previous, current, 0.05, 0.175
    )

    assert exceeded is True
    assert translation_step == 0.06
    assert rotation_step == 0.0


def test_handle_motion_guard_rejects_large_rotation_step():
    previous = np.eye(4)
    current = np.eye(4)
    angle = np.pi / 2.0
    current[:3, :3] = [
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]

    exceeded, translation_step, rotation_step = handle_pose_step_exceeds_limits(
        previous,
        current,
        0.05,
        0.175,
    )

    assert exceeded is True
    assert translation_step == 0.0
    assert rotation_step == np.pi / 2.0


def test_handle_motion_guard_accepts_small_rotation_step():
    previous = np.eye(4)
    current = np.eye(4)
    angle = 0.10
    current[:3, :3] = [
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]

    exceeded, _, rotation_step = handle_pose_step_exceeds_limits(
        previous,
        current,
        0.05,
        0.175,
    )

    assert exceeded is False
    assert rotation_step == pytest.approx(angle)


def test_handle_motion_guard_rejects_nonfinite_pose():
    previous = np.eye(4)
    current = np.eye(4)
    current[0, 3] = np.nan

    exceeded, translation_step, rotation_step = handle_pose_step_exceeds_limits(
        previous, current, 0.05, 0.175
    )

    assert exceeded is True
    assert np.isinf(translation_step)
    assert np.isinf(rotation_step)


def test_handle_pose_watchdog_accepts_fresh_pose():
    assert handle_pose_is_stale(10.0, 10.24, 0.25) is False


def test_handle_pose_watchdog_rejects_missing_or_stale_pose():
    assert handle_pose_is_stale(None, 10.0, 0.25) is True
    assert handle_pose_is_stale(10.0, 10.26, 0.25) is True
    assert handle_pose_is_stale(10.0, 9.99, 0.25) is True


def test_gripper_takeover_holds_measured_width_until_trigger_matches():
    from gripper_mapping import GripperTakeover

    handover = GripperTakeover(0.054, 0.090)
    for axis in [(0.0,), (0.1,), None, [float("nan")], (0.39,)]:
        assert handover.update(axis) == 0.054
        assert not handover.tracking
    assert handover.update((0.41,)) == 0.054
    assert handover.tracking
    assert handover.update((0.0,)) == 0.09
    assert handover.update(()) == 0.09
    assert handover.update((1.0,)) == 0.0
