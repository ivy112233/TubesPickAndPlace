"""Offline-only stage contracts. No station startup, device, synthetic images or physics."""

from __future__ import annotations

import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from ppo.grid_station import REVIEW_S
from ppo.vision import read
from v5_dual.station import inventory_result

from v10_dual_p17.archive import observation, read_start, read_survey
from v10_dual_p17.gui import protocol, sequence, session, worker
from v10_dual_p17.gui.planning import high_preview, overview, prepare_order, select_order
from v10_dual_p17.gui.protocol import DEFAULT_ARCHIVE as V
from v10_dual_p17.policy import YAW, Policy

PAIR = ("AF5", "BE4")


def reply(ticket="active", action="place_auto", pair=PAIR):
    return json.dumps({"ticket": ticket, "action": action, "pair": pair}) + "\n"


def test_once():
    assert protocol.decode(reply(), "active", ("place_auto",), PAIR) == ("place_auto", PAIR)


@pytest.mark.parametrize(
    "line",
    [
        reply(ticket="stale"),
        reply(action="insert"),
        reply(action="align"),
        reply(pair=("AF5", "BD3")),
        reply(action="pick"),
        reply(pair=()),
        reply(action="finish"),
    ],
)
def test_one_stage_one_pair(line):
    with pytest.raises(ValueError):
        protocol.decode(line, "active", ("place_auto",), PAIR)


def feed(monkeypatch, line):
    monkeypatch.setattr(protocol, "emit", Mock())
    monkeypatch.setattr(protocol.select, "select", lambda *_: ([sys.stdin], [], []))
    monkeypatch.setattr(protocol.secrets, "token_hex", lambda n: "active")
    monkeypatch.setattr(sys, "stdin", io.StringIO(line))


def test_parent_closed(monkeypatch):
    feed(monkeypatch, "")
    with pytest.raises(InterruptedError):
        protocol.ask("loaded", ("place_auto",), Mock(), pair=PAIR)


@pytest.mark.parametrize("times", [(0, REVIEW_S), (0, 1, REVIEW_S)])
def test_old_lift_deadline(monkeypatch, times):
    feed(monkeypatch, reply(action="held"))
    monkeypatch.setattr(protocol, "monotonic", iter(times).__next__)
    with pytest.raises(TimeoutError):
        protocol.ask("review", ("held",), Mock(), pair=PAIR, timeout=REVIEW_S)


def test_stop_wins_over_answer(monkeypatch):
    feed(monkeypatch, reply())
    check = Mock(side_effect=[None, None, InterruptedError()])
    with pytest.raises(InterruptedError):
        protocol.ask("loaded", ("place_auto",), check, pair=PAIR)


def test_review_original_stills(monkeypatch, tmp_path):
    stub = SimpleNamespace(rig=SimpleNamespace(out=tmp_path, pair=PAIR))
    prompt = Mock(return_value=("held", PAIR))
    monkeypatch.setattr(session, "ask", prompt)
    assert session.Session.review_lift(stub, Mock())
    assert prompt.call_args.kwargs["timeout"] == REVIEW_S
    assert prompt.call_args.kwargs["before"]["side"].endswith("/before_lift_side.png")
    assert prompt.call_args.kwargs["side"].endswith("/lift_side.png")
    (tmp_path / "lift_confirm_side.png").touch()
    session.Session.review_lift(stub, Mock())
    assert prompt.call_args.kwargs["side"].endswith("/lift_confirm_side.png")


def test_reject_direct_worker(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["worker", "--station-parent", "1"])
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    never = Mock(side_effect=AssertionError("must not enter a session"))
    monkeypatch.setattr(session, "run", never)
    with pytest.raises(SystemExit) as exc:
        worker.main()
    assert exc.value.code == 2
    never.assert_not_called()


@pytest.mark.parametrize("stop", ["loaded", "aligned", None])
def test_operator_boundaries(monkeypatch, stop):
    # Only verify dispatch order, no controller, cameras, model updates or motion.
    arm = Mock()
    monkeypatch.setattr(sequence, "align", lambda obj, part: obj.align(part))

    def authorize(obj):
        obj.wait("loaded", "place_auto")
        if stop == "loaded":
            raise InterruptedError()
        return PAIR

    if stop == "aligned":
        arm.insert_release_press.side_effect = InterruptedError()

    expected = [
        call.actor.reset(),
        call.approach(),
        call.align(0),
        call.close_and_lift(),
        call.return_loaded(),
        call.wait("loaded", "place_auto"),
        call.actor.handoff(),
        call.leave_observation(),
        call.align(1),
        call.insert_release_press(authorized_pair=PAIR),
        call.check_result(),
    ]
    if stop:
        with pytest.raises(InterruptedError):
            sequence.staged_cycle(arm, authorize, Mock())
        assert arm.mock_calls == expected[: 6 if stop == "loaded" else 10]
    else:
        sequence.staged_cycle(arm, authorize, Mock())
        assert arm.mock_calls == expected


def test_unconfirmed_lift_no_transfer(monkeypatch):
    arm = Mock()
    arm.close_and_lift.side_effect = ValueError("no proof")
    monkeypatch.setattr(sequence, "align", Mock())
    with pytest.raises(ValueError, match="no proof"):
        sequence.staged_cycle(arm, Mock(), Mock())
    arm.return_loaded.assert_not_called()
    arm.actor.handoff.assert_not_called()
    arm.insert_release_press.assert_not_called()


@pytest.fixture(scope="module")
def survey():
    policy = Policy()
    return read_survey(V, PAIR, policy)


def test_registration_is_not_an_order(survey, tmp_path):
    neutral = session.Inventory(survey, survey.policy)
    frame = read(V / "observation/frame.json")
    first = neutral.register(*observation(V), frame["T_base_flange"], tmp_path)
    assert first["selected_pair"] is None and "pair" not in first
    decision = select_order(neutral, ("AF5", "BD3"))
    decision.ordered = True
    second = decision.register(*observation(V), frame["T_base_flange"], None)
    assert second["pair"] == ("AF5", "BD3") and not neutral.ordered


def test_maps_all_candidates(survey):
    view = overview(survey, V)
    assert {s for s in YAW if s[1:] in protocol.INTERIOR} == set(YAW)
    assert len(protocol.INTERIOR) == 64
    assert len(view["inventory"]["A"]) == len(view["inventory"]["B"]) == 100
    assert len(view["uv"][0]) == len(view["uv"][1]) == 128
    for idx in (0, 1):
        xy = np.array(list(view["uv"][idx].values()))
        assert (xy >= 0).all() and (xy < [640, 480]).all()
    assert protocol.selectable(view["inventory"], "AF5")
    assert protocol.selectable(view["inventory"], "BE4")
    for bad in ("AB2", "BD5", "AA9", "BK8"):
        assert not protocol.selectable(view["inventory"], bad)


def test_exact_select_and_side_binding(survey):
    other = select_order(survey, ("AB7", "BD3"))
    assert survey.pair == PAIR
    assert other.order.pair == other.pair == other.marks.pair == ("AB7", "BD3")
    assert other.scene is survey.scene and other.inventory is survey.inventory
    v = overview(survey, V)
    np.testing.assert_allclose([v["uv"][1][s] for s in other.pair], other.marks.uv, atol=0.00051)


@pytest.mark.parametrize("pair", [("AB2", "BE4"), ("AF5", "BD5"), ("AA9", "BE4"), ("BF2", "AF5")])
def test_backend_rejects_same_wrong_orders(survey, pair):
    with pytest.raises(ValueError):
        select_order(survey, pair)


def test_empty_static_segments_only(survey):
    handoff, plan = prepare_order(survey, PAIR, read_start(V))
    centres = handoff.plan.reg.centres.copy()
    result = high_preview(handoff)
    assert result["hardware_operated"] is False
    assert len(result["segments"]) == 4
    assert [s["name"] for s in result["segments"]] == [
        "source_high",
        "back_empty",
        "target_high",
        "back_empty",
    ]
    np.testing.assert_allclose(handoff.plan.reg.centres, centres)
    assert plan["carry"] == 279 and plan["press"] == 236 and plan["grip"] == 220.32


def test_no_seating_claim_from_inventory(survey):
    stock = survey.inventory
    assert inventory_result(PAIR, stock, stock)["pair_matches"] is False
    assert not inventory_result(PAIR, stock, stock)["seating_verified"]


def test_stop_persists_before_entry():
    stub = SimpleNamespace(rig=Mock())
    with pytest.raises(KeyboardInterrupt):
        session.Session.cancel(stub)
    stub.rig.set.assert_called_once_with()


def test_signals_serializable(survey, monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(sys, "__stdout__", buf)
    protocol.emit("observation", **overview(survey, V))
    assert json.loads(buf.getvalue().removeprefix(protocol.PREFIX))["kind"] == "observation"
