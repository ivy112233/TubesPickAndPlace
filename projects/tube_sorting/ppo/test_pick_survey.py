"""OBS3 recordings and synthetic faults only. No SDK instances."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from .policy_io import ga
from .pick_survey import PickSurvey, confirm_rim
from .vision import CALIBRATION, SERIAL, side_marks

CASES = ("20261219T092522736399Z_pick", "20261219T092852494700Z_pick")


def frames(name):
    root = Path(__file__).parent / "runs" / name
    # Prior runs lack a synchronized D415 capture. These previews are for
    # offline regression only. The live survey always takes the matched frame.
    def load(path):
        return cv2.cvtColor(cv2.imread(str(root / path)), cv2.COLOR_BGR2RGB)

    return (load("observation/wrist_original.png"), load("before_motion.png"),
            ga.read(root / "observation/frame.json")["T_base_flange"])


def side_calibration():
    # Archived image tests only. The live adapter still verifies both physical cameras.
    side = CALIBRATION["side"]
    width, height = side["size"]
    return dict(matrix=side["K"], distortion=side["distortion"], width=width, height=height,
                serial=SERIAL[1])


def camera_pair(name=CASES[-1]):
    wrist = ga.read(ga.ROOT / "runs" / name / "observation/camera_intrinsics.json")
    return PickSurvey(ga.PAIR, wrist, side_calibration())


@pytest.mark.parametrize("name, inventory_only", [
    ("20261224T143835057138Z_single", True),
    ("20261224T143914258594Z_single", False),
])
def test_marker_conflict_refit_publishes_both_racks(name, inventory_only, tmp_path):
    from .gui import read_inventory

    run = Path(__file__).parent / "runs" / name
    if not run.is_dir():
        pytest.skip("December 24 OBS3 recording unavailable")
    pair = tuple(ga.read(run / "operator.json")["pair"])
    survey = PickSurvey(pair, ga.read(run / "observation/camera_intrinsics.json"),
                        side_calibration())
    survey.inventory_only = inventory_only
    survey.allow_center_refit = True
    wrist, side = (cv2.cvtColor(cv2.imread(str(run / path)), cv2.COLOR_BGR2RGB)
                   for path in ("observation/wrist_original.png", "survey_side_original.png"))
    result = survey.register(wrist, side, ga.read(run / "observation/frame.json")["T_base_flange"], tmp_path)
    decision = ga.read(tmp_path / "ippe_resolution.json")
    assert decision["fixed_marker_center"]
    assert all(c["reason"] == "marker_inconsistent" for c in decision["initial_candidates"])
    assert result["refinement"]["marker_rms_px"] <= 1.
    racks = read_inventory(tmp_path)
    assert racks["A"][pair[0][1:]] is True and racks["B"]["E4"] is False


@pytest.mark.parametrize("name", CASES)
def test_adjacent_sample_recovers_ag4(name, tmp_path):
    wrist, side, flange = frames(name)
    assert not side_marks(side, ga.PAIR).direct_rim
    survey = camera_pair(name)
    result = survey.register(wrist, side, flange, tmp_path)
    assert result["wrist"]["AG4"]["occupied"] and not result["wrist"]["BE4"]["occupied"]
    assert result["side"]["rim_refined"] and result["side"]["source_rim_direct"]
    proof = ga.read(tmp_path / "source_rim.json")
    assert proof["peak"]["local_error_mm"] > proof["limit_mm"] > proof["selected"]["local_error_mm"]
    assert proof["selected"]["contrast"] > 14
    assert np.linalg.norm(np.subtract(proof["peak"]["offset_px"], survey.marks.shift)) == .5
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "survey_side_original.png")), side[:, :, ::-1])


@pytest.mark.parametrize("slot", ["AC7", "AH5", "AH8", "AJ8"])
def test_empty_wrist_slots_cannot_supply_rim(slot, tmp_path):
    _, side, _ = frames(CASES[-1])
    marks = side_marks(side, (slot, "BE4"))
    assert not marks.direct_rim
    with pytest.raises(ValueError, match="未确认"):
        confirm_rim(side, marks, tmp_path)


def test_occluded_rim_is_not_interpolated(tmp_path):
    wrist, side, flange = frames(CASES[-1])
    side[228:243, 148:168] = 0
    with pytest.raises(ValueError, match="未确认"):
        camera_pair().register(wrist, side, flange, tmp_path)
    assert ga.read(tmp_path / "source_rim.json")["selected"] is None


@pytest.mark.parametrize("source", [True, False])
def test_requires_independent_wrist_occupancy(tmp_path, source):
    wrist, side, flange = frames(CASES[-1])
    if source:
        wrist[359:374, 169:184] = 200
    else:
        wrist[314:327, 444:457] = [184, 12, 25]
    with pytest.raises(ValueError, match="AG4" if source else "BE4"):
        camera_pair().register(wrist, side, flange, tmp_path)


def test_direct_path_preserves_measurement(tmp_path):
    _, side, _ = frames(CASES[-1])
    marks = side_marks(side, ("AG3", "BE4"))
    assert marks.direct_rim
    assert confirm_rim(side, marks, tmp_path) is marks
    assert not (tmp_path / "source_rim.json").exists()


def test_full_inventory_without_selected_pair_validation(tmp_path, monkeypatch):
    from . import vision
    from .gui import read_inventory

    wrist, side, flange = frames(CASES[-1])
    survey = camera_pair()
    survey.inventory_only = True
    original = vision.estimate_occupancy

    def with_uncertain_slot(*args):
        mask, records = original(*args)
        records[0].update(occupied=True, review_reasons=["near_threshold"])
        return mask, records

    monkeypatch.setattr(vision, "estimate_occupancy", with_uncertain_slot)
    monkeypatch.setattr(vision, "side_marks", lambda *args: pytest.fail("pair validation"))
    survey.register(wrist, side, flange, tmp_path)
    racks = read_inventory(tmp_path)
    assert all(len(slots) == 100 and slots["A1"] is None for slots in racks.values())
    assert racks["A"]["G4"] is True and racks["B"]["E4"] is False
