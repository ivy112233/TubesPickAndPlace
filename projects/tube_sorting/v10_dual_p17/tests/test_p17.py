"""P17. Execute checks and ordering on files alone. Never dispatch hardware."""
from unittest.mock import Mock, patch

import numpy as np
import pytest

from v5_dual.cycle import Cycle as Parent
from v10_dual_p17.gui import sequence
from v10_dual_p17.tests import test_p16 as t
from v10_dual_p17.tests.test_p16 import field


def test_full_cycle_requests_only_explicit_auto_place(monkeypatch):
    arm = Mock()
    calls = []

    def authorize(obj):
        assert obj is arm
        calls.append("place_auto")
        return ("AF4", "BF4")

    monkeypatch.setattr(sequence, "align", lambda a, stage: calls.append(stage))
    arm.insert_release_press.side_effect = lambda **kw: calls.append(kw["authorized_pair"])
    sequence.staged_cycle(arm, authorize, Mock())
    assert calls == [0, "place_auto", 1, ("AF4", "BF4")]
    arm.insert_release_press.assert_called_once()


@pytest.mark.parametrize("answer", ["align", "insert", "held"])
def test_earlier_approvals_do_not_extend_to_auto_place(field, answer):
    owner, arm, clock = t.handoff(field, delay=float("inf"))
    with pytest.raises(ValueError, match="操作已失效"):
        t.run(owner, arm, clock, action=answer, loaded=True)
    owner.guard.assert_not_called()


def test_different_slot_has_no_insert_authority(field):
    _, arm, _ = t.handoff(field)
    with patch.object(Parent, "insert_release_press") as dispatch:
        with pytest.raises(ValueError, match="授权"):
            arm.insert_release_press(authorized_pair=("AG5", "BF4"))
        dispatch.assert_not_called()
    assert not arm.io.images


def test_fresh_alignment_precedes_exactly_one_dispatch(field):
    owner, arm, clock = t.handoff(field)
    dispatch = Mock()
    prompts = t.run(owner, arm, clock, dispatch=dispatch)
    dispatch.assert_called_once_with()
    assert not prompts
    assert [k for k, v in arm.io.events if k != "place_trim_sample"] == [
        "place_trim_arrival", "place_trim_ready", "place_recheck"]
    assert arm.io.events[-1][1]["accepted"]
    assert len(arm.io.images) == 1
    np.testing.assert_array_equal(arm.insert_xy, field.insert_xy)


@pytest.mark.parametrize("fault, exception, reason", [
    ("aperture", ValueError, "停稳复核未通过"),
    ("target", ValueError, "停稳复核未通过"),
    ("height", ValueError, "停稳复核未通过"),
    ("z", ValueError, "停稳复核未通过"),
    ("slot", ValueError, "近景孔心超出原选孔"),
    ("camera", ValueError, "cannot confirm slot"),
    ("binding", ValueError, "binding changed"),
    ("moving", t.motion.StationaryMotion, "0.159831/0.15 mm"),
    ("stop", InterruptedError, "operator STOP"),
])
def test_reject_before_any_dispatch(field, fault, exception, reason):
    owner, arm, clock = t.handoff(field, mode="photo_shift" if fault == "moving" else "normal")
    if fault == "binding":
        owner.guard.side_effect = ValueError("binding changed")
    if fault == "stop":
        owner.guard.side_effect = InterruptedError("operator STOP")
    dispatch = Mock()
    with pytest.raises(exception, match=reason):
        t.run(owner, arm, clock, check_fault=fault, dispatch=dispatch)
    dispatch.assert_not_called()
    assert not arm.gate.dest_checked
    assert not any(k == "operator_continue" or (k == "place_recheck" and r["accepted"])
                   for k, r in arm.io.events)
    np.testing.assert_array_equal(arm.insert_xy, field.insert_xy)


def test_early_permission_only_for_matching_order(field):
    owner, arm, clock = t.handoff(field, delay=float("inf"))
    p = t.run(owner, arm, clock, loaded=True, action="place_auto")
    assert p[0].kwargs["actions"] == ("place_auto",)
    assert p[0].kwargs["pair"] == ("AF4", "BF4")
    assert len(p) == 1
    owner.guard.assert_called_once()


@pytest.mark.parametrize("action", ["align", "insert", "place_auto"])
def test_archive_distinguishes_manual_and_automatic_authority(action):
    from v10_dual_p17.replay import placement_review

    consent = dict(kind="operator_continue", action=action)
    partial = placement_review([consent])
    assert partial["authorized"] == (action == "place_auto")
    assert partial["recheck"] is None
    if action == "place_auto":
        stop = dict(kind="place_recheck", slot="BF4", accepted=False)
        assert placement_review([consent, stop])["recheck"] == stop
