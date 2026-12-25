"""The loaded path ends at alignment. No hardware or camera access."""
from dataclasses import replace

import numpy as np
import pytest

from .cycle import Cycle
from .policy_io import Registration, ga
from .replay_io import Preview
from .test_live import Plant, bench
from .test_stream import scene


@pytest.mark.parametrize("fault", ["", "misaligned", "jaw_stuck"])
def test_release_at_verified_stop_and_open_withdrawal(scene, fault):
    cfg, _, profile, actor, survey, ref, start = scene
    reg = Registration(survey, ref, start.pose)
    plant = Preview(profile, start, reg, lag_ticks=8)
    normal_event = plant.event
    stops = {}

    def event(name, a, state):
        stops[name] = (a.k, len(plant.commands), state)
        result = normal_event(name, a, state)
        if name == "dest_verified" and fault == "misaligned":
            return result + [.0016, 0.]
        if name == "release" and fault == "jaw_stuck":
            return replace(result, width=state.width)
        return result

    plant.event = event
    cycle = Cycle(cfg, actor, reg, plant, start, dry=False)
    if fault:
        message = "outside verified alignment" if fault == "misaligned" else "Open jaw not confirmed"
        with pytest.raises(ValueError, match=message):
            cycle.run()
        assert ("release" in stops) == (fault == "jaw_stuck")
        assert len(plant.commands) == stops["dest_verified"][1] and "withdrawn" not in stops
        return

    result = cycle.run()
    k, count, verified = stops["dest_verified"]
    assert stops["release"][:2] == (k, count) and stops["release"][2] is verified
    assert result["steps"] == k + 1 and result["placement"] == "drop_at_alignment"
    assert result["release_z_m"] == pytest.approx(reg.align_m, abs=.0005)
    assert not result["seating_verified"] and not result["press_executed"]
    model = ga.PiperModel(cfg)
    path = np.stack([model.fk(q) for _, _, q in plant.commands[count:]])
    assert np.all(np.diff(np.r_[verified.pose[2], path[:, 2]]) >= -1.e-9)
    assert path[-1, 2] == pytest.approx(verified.pose[2] + .017)
    assert np.max(np.linalg.norm(path[:, :2] - verified.pose[:2], axis=1)) < .001
    assert plant.width == .012 and plant.events[-3:] == ["dest_verified", "release", "withdrawn"]


def test_contact_after_open_withdrawal_prevents_press(bench, tmp_path, monkeypatch):
    from . import deploy
    from .sensing import clearance

    setup, survey, start, photos = bench
    reg = Registration(survey, setup.ref, start.pose)
    plant = Plant(tmp_path, setup, start, survey, photos)
    get_feedback = plant.pick_feedback

    def obstructed():
        reading = get_feedback()
        if plant.released:
            reading["force_n"] = -.3
        return reading

    monkeypatch.setattr(plant, "pick_feedback", obstructed)
    with pytest.raises(ValueError, match="retreat 抬升后接触力异常"):
        deploy.stream_cycle(setup, plant, plant, tmp_path, False, reg,
                            clearance(setup.profile, reg, survey), setup.single_path,
                            (start.pose, start.q, start.width), press=True)
    assert plant.released and plant.jaws == [.010, .0051, .012]
    assert not plant.vertical_moves and plant.hold_requests == 1
