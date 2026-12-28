"""Grid02 feedback tests with no cameras, motors or run directories."""
from collections import deque
from types import SimpleNamespace

import pytest

from tube_sorting.common.recording.central_pick import BASELINE_SAMPLES, CONTACT_SAMPLES
from tube_sorting.common.workflow import central_auto
from tube_sorting.common.workflow.central_grip import ForceGrip, WeakContactError
from .execute import held
from .live import settings


def sample(phase, effort, stamp=1.):
    return dict(phase=phase, force_n=-effort, width_m=.0049, captured_at=stamp,
                gripper_source_s=stamp, fresh=True, flange_pose=[0., 0., .220 + stamp * .001])


@pytest.fixture
def grip():
    _, opts, profile = settings()
    profile.update(held_width_m=.0049, entry_z_m=.251, entry_limit_m=.255)
    baseline = [sample("after_descent", -.071) for _ in range(BASELINE_SAMPLES)]
    evidence = SimpleNamespace(samples=baseline, target_m=profile["grip_width_m"])
    control = ForceGrip(evidence, opts, profile, {})
    control.command = control.minimum
    return control


def test_af4_dip_passes_lift_and_transfer_review(grip):
    assert grip.floor == pytest.approx(.121)
    rows = grip.evidence.samples
    rows.extend(sample("after_close", .2) for _ in range(CONTACT_SAMPLES))
    for i, force in enumerate((.179, .176, .170, .180, .120)):
        rows.append(sample("lift", force, i))
        grip.observe(rows[-1])
    assert grip.log["median_n"] == .176
    assert not grip.log["commands"]
    for phase in ("after_lift", "before_transfer"):
        rows.extend(sample(phase, f) for f in (.18, .08, .18, .08, .18))
        grip.record_hold(phase)
    result = central_auto.confirm_pick(grip.evidence, grip.profile)
    assert result["outcome"] == "likely_held"
    assert result["windows"]["after_lift"]["passing_samples"] == 3
    # A third weak value in the rolling lift window must still veto transfer.
    for r in rows[BASELINE_SAMPLES + CONTACT_SAMPLES:][:2]:
        r["force_n"] = -.120
    with pytest.raises(ValueError, match="interrupted_contact_signal"):
        central_auto.confirm_pick(grip.evidence, grip.profile)


def test_rolling_contact_stops_on_third_low_reading(grip):
    for i, force in enumerate((.18, .18, .12, .18, .12)):
        grip.observe(sample("lift", force, i))
    with pytest.raises(WeakContactError, match="中位数"):
        grip.observe(sample("lift", .121, 5))
    assert not grip.log["commands"]


@pytest.mark.parametrize("phase", ["after_close", "after_lift", "before_transfer"])
def test_checkpoint_uses_median(grip, phase):
    grip.evidence.samples.extend(sample(phase, f) for f in (.18, .12, .18, .12, .18))
    grip.verify(phase)
    grip.evidence.samples[-1]["force_n"] = -.12
    with pytest.raises(WeakContactError, match="中位数"):
        grip.verify(phase)


def test_hold_uses_distinct_can_samples_and_station_median(grip):
    window = deque(maxlen=CONTACT_SAMPLES)
    rows = [sample("at_hover", f, i) for i, f in enumerate((.18, .09, .18, .09, .18))]
    for row in rows:
        for _ in range(CONTACT_SAMPLES):
            held(row, grip.profile, window)
    central_auto.check_station(rows, "at_hover", grip.profile)
    rows.append(sample("at_hover", .09, 5))
    with pytest.raises(ValueError, match="中位数"):
        held(rows[-1], grip.profile, window)
    with pytest.raises(ValueError, match="中位数"):
        central_auto.check_station(rows, "at_hover", grip.profile)


@pytest.mark.parametrize("bad", [0., -.1, 3.01, float("nan")])
def test_invalid_or_lost_contact_stops_immediately(grip, bad):
    row = sample("lift", bad)
    with pytest.raises(ValueError):
        grip.observe(row)
    with pytest.raises(ValueError):
        held(row, grip.profile, deque(maxlen=CONTACT_SAMPLES))
    assert not grip.log["commands"]
