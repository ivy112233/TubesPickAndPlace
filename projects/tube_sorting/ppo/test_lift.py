"""D415 regressions using archived RGB and a simulated V4 station only."""
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import deploy, hardware
from .policy_io import ga
from .sensing import lift_evidence, lift_sample
from .test_live import Plant, bench, run

RUNS = [deploy.RUNS / name for name in (
    "20261219T092139213993Z_pick", "20261219T093642718742Z_pick", "20261219T094522891076Z_single")]


def marks(path):
    side = ga.read(path / "survey.json")["side"]
    return SimpleNamespace(pair=ga.PAIR, shift=np.array(side["rim_correction_px"]))


def sample(path, name):
    image = cv2.imread(str(path / (name + "_side.png")))
    return lift_sample(marks(path), cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


@pytest.mark.parametrize("path", RUNS, ids=lambda p: p.name)
def test_shaded_cap_requires_confirmation(path):
    before = sample(path, "before_lift")
    proof = lift_evidence(before, sample(path, "lift"))
    original = ga.read(path / "shaft.json")
    assert proof["after"]["seam"] == pytest.approx(original["after"]["seam"])
    assert proof["red_pass"] and not proof["cap_pass"] and not proof["raw_detected"]
    assert proof["shadow_candidate"] and not proof["detected"]
    for negative in (before, sample(path, "source_verified_0")):
        rejected = lift_evidence(before, negative)
        assert not rejected["detected"] and not rejected["shadow_candidate"]


def test_shadow_without_distinct_red_cap_fails():
    before = sample(RUNS[-1], "before_lift")
    profile, light = sample(RUNS[-1], "lift")
    body_red, body_light = profile[-7:, 1, :2].mean(0)
    for cap_red in (0., body_red * light / body_light):
        profile[:, 1, 5] = cap_red
        proof = lift_evidence(before, (profile, light))
        assert proof["red_pass"] and not proof["shadow_candidate"] and not proof["detected"]


@pytest.mark.parametrize("fault", ["", "disagree", "lost_grip"])
def test_shadow_at_lift_checkpoint(bench, tmp_path, monkeypatch, fault):
    # Only one post-lift frame exists per attempt. Simulate the next exposure
    # with an independent image from another attempt, never duplicate pixels.
    path = RUNS[-1]
    survey = bench[1]
    monkeypatch.setattr(survey, "marks", replace(survey.marks, shift=marks(path).shift))
    before = cv2.imread(str(path / "before_lift_side.png"))
    first = cv2.imread(str(path / "lift_side.png"))
    other = cv2.imread(str(RUNS[0] / "lift_side.png"))
    frames = [before, first, before if fault == "disagree" else other]
    next_pair = Plant.next_pair

    def camera(plant):
        w, s = next_pair(plant)
        if plant.loaded and frames:
            s.color = frames.pop(0)
            if not frames and fault == "lost_grip":
                plant.fault = "weak"
        return w, s

    monkeypatch.setattr(Plant, "next_pair", camera)
    if fault:
        message = "gripping force" if fault == "lost_grip" else "D415 未确认"
        with pytest.raises(ValueError, match=message):
            run(bench, tmp_path, False)
        report = ga.read(tmp_path / "io.json")
        assert not report.get("lift_confirmed") and not report["release_attempted"]
        assert ga.read(tmp_path / "failure_hold.json")["requested"]
        if fault == "disagree":
            assert not ga.read(tmp_path / "shaft.json")["detected"]
    else:
        result, plant = run(bench, tmp_path, False)
        assert result["steps"] == 389 and plant.released
        proof = ga.read(tmp_path / "shaft.json")
        assert proof["detected"] and proof["confirmation"]["shadow_candidate"]
    assert not frames and (tmp_path / "lift_confirm_side.png").is_file()
    assert not ga.read(tmp_path / "shaft_candidate.json")["detected"]


def test_stale_side_exposure_never_confirms(monkeypatch):
    # The wrist advances, but the D415 still reports a pre-checkpoint exposure.
    clock = iter([1., 1.1, 1.3])
    monkeypatch.setattr(hardware, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    frames = iter((SimpleNamespace(source_frame_number=i, source_timestamp_ms=2000.+i),
                   SimpleNamespace(source_timestamp_ms=1999.)) for i in (1, 2))
    rig = SimpleNamespace(next_pair=lambda: next(frames))
    adapter = SimpleNamespace(check=lambda: None, rig=rig, last_wrist=(-1, -np.inf))
    with pytest.raises(ValueError, match="Missing post-settle"):
        hardware.Live.pair(adapter, "lift_confirm", side_after_s=2.)
