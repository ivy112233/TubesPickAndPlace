"""Frozen RGB outputs, P1, retry budget, and the two independent GRUs."""
from __future__ import annotations

import json

import numpy as np
import pytest

from v5_dual import __main__ as cli
from v5_dual.offline import verify_predictions
from v5_dual.policy import Pair, YAW, station_rgb, verify_assets
from v5_dual.route import correction, turn
from v5_dual.station import inventory_result
from v5_dual.workflow import HEIGHT_MM, align, run_cycle


def test_frozen_predictions() -> None:
    verify_assets(samples=True)
    result = verify_predictions()
    assert result["decisions"] == 50
    assert [x["original_outcome"] for x in result["checks"]].count("off_lip_press") == 1


def test_rgb_transport_and_yaw() -> None:
    w = np.full((480, 640, 3), (13, 20, 30), np.uint8)
    s = np.full_like(w, (12, 34, 56))
    wrist, side = station_rgb(w, s)
    np.testing.assert_array_equal(wrist, w[..., ::-1])
    assert side.shape == (120, 160, 3)
    np.testing.assert_array_equal(side[0, 0], s[0, 0])
    assert len(YAW) == 128
    np.testing.assert_allclose(turn("AG4") @ [1, 2, 3], [2, -1, 3])
    np.testing.assert_allclose(turn("BD4") @ [1, 2, 3], [-1, -2, 3])
    for part in (0, 1):
        for k in range(3):
            xy, z = correction(part, k, np.array([.1, -.2, .11]), turn("BD4"),
                               HEIGHT_MM[part, k] + .02)
            np.testing.assert_allclose(xy, [-.1, .2])
            assert z == pytest.approx(.13)


def test_defaults_and_record(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.parse([]).mode == "check"
    args = cli.parse(["run", "ag4", "be4"])
    assert (args.source, args.destination, args.seed) == ("AG4", "BE4", 419)
    for invalid in (("BA4", "BE4"), ("AG4", "AE4"), ("AG4", "BJ1")):
        with pytest.raises(SystemExit):
            cli.main(["check", *invalid])
    cli.main([])
    result, = tmp_path.rglob("complete.json")
    assert json.loads(result.read_text())["hardware_operated"] is False
    assert not (tmp_path / "output").exists()


class Script:
    def __init__(self, xs: list[float]):
        self.values = iter(xs)
        self.events = []

    def observe(self, stage, k):
        self.events.append(k)
        return np.array([next(self.values), 0., 0.])

    def height_mm(self, stage, k):
        return HEIGHT_MM[stage, k]

    def trim(self, stage, action):
        self.events.append("trim")

    def correct(self, stage, k, action):
        self.events.append(f"c{k}")

    def retry(self, stage):
        self.events.append("retry")


def test_p1_and_recheck() -> None:
    a = Script([.2, 0, .1, .08, 0])
    align(a, 0)
    assert a.events == [0, "trim", 0, "c0", 1, "c1", 2, "c2", 2]
    a = Script([0, .1, -.1])
    align(a, 0)
    assert a.events == [0, "c0", 1, "c1", 2]
    with pytest.raises(ValueError, match="close_not_confirmed"):
        align(Script([0, .1, .08, .23]), 0)


@pytest.mark.parametrize("part,error", [(0, "close_not_confirmed"), (1, "insert_not_confirmed")])
def test_retry_and_stop(part, error) -> None:
    a = Script([0, 0, .5, 0, .5])
    with pytest.raises(ValueError, match=error):
        align(a, part)
    assert a.events == [0, "c0", 1, "c1", 2, "retry", 1, "c1", 2]
    a = Script([0, 0, .5, 0, 0])
    align(a, part)
    assert a.events.count("retry") == 1
    assert a.events.count("c2") == part


def test_no_handoff_when_lift_unconfirmed() -> None:
    a = Script([0, 0, 0])
    a.actor = Pair(419)
    a.approach = lambda: None

    def reject_lift():
        raise ValueError("D415")

    a.close_and_lift = reject_lift
    with pytest.raises(ValueError, match="D415"):
        run_cycle(a)
    assert a.actor.part == 0
    a.actor.handoff()
    with pytest.raises(RuntimeError, match="交接"):
        a.actor.handoff()


def test_inventory_never_proves_seating() -> None:
    before = {"A": {"G4": True, "G5": True}, "B": {"E4": False}}
    after = {"A": {"G4": False, "G5": False}, "B": {"E4": True}}
    result = inventory_result(("AG4", "BE4"), before, after)
    assert result["pair_matches"] and not result["seating_verified"]
    assert result["other_changes"] == ["AG5"]
    after["B"]["E4"] = None
    result = inventory_result(("AG4", "BE4"), before, after)
    assert not result["pair_matches"] and result["destination_occupied"] is None
