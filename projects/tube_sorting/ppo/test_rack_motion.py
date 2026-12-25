"""Grid02 paired observations. No live devices or motor commands."""
from copy import copy
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import deploy, rack_motion
from .policy_io import PAIR, Registration, ga
from tube_sorting.common.calibration.camera.transforms import inverse
from tube_sorting.common.vision.observation.rack_refinement import _project


@pytest.fixture(scope="module")
def setup(tmp_path_factory, recording):
    return deploy.offline(tmp_path_factory.mktemp("grid02_motion"), include_high=False)


def test_obs3_pick_image_supports_full_placement_preview(setup, tmp_path, monkeypatch):
    src = deploy.RUNS / "20261224T144701286755Z_pick"
    if not src.is_dir():
        pytest.skip("December 24 Grid02 recording unavailable")
    obs = copytree(src / "observation", tmp_path / "observation")
    survey = deploy.PickSurvey(PAIR, ga.read(obs / "camera_intrinsics.json"),
                               ga.read(ga.A / "side_d415.intrinsics.json"))
    survey.allow_center_refit = True
    rig = SimpleNamespace(survey=survey, check=lambda: None)
    state = ga.read(src / "start.json")
    start = np.array(state["tcp"]), np.array(state["q"]), state["width_m"]

    def image(path):
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    def register(rig, device, out):
        rig.survey.register(image(obs / "wrist_original.png"), image(src / "survey_side_original.png"),
                            ga.read(obs / "frame.json")["T_base_flange"], out)
        with pytest.raises(ga.RackDriftError):
            Registration(rig.survey, setup.ref, start[0])

    monkeypatch.setattr(deploy.legacy, "register", register)
    monkeypatch.setattr(deploy.legacy, "start_sample", lambda *args: start)
    reg, profile, _ = deploy.preflight(setup, rig, None, start, tmp_path, False, None, press=True)
    assert reg.raised.rack_drift["absolute_ok"] and reg.raised.rack_drift["relative_ok"]
    assert profile["rack_batch"]["live_checked"]
    assert ga.read(tmp_path / "contact/result.json")["press_path_checked"]
    assert ga.read(tmp_path / "common_rims.json")["transferred_marker_rms_px"] <= 1.

    survey.present["B"][:] = False
    with pytest.raises(ValueError, match="B 架共同管口"):
        rack_motion.measure_motion(setup.reference_survey, survey, tmp_path, 1.)


@pytest.mark.parametrize("height_m, tilt_rad", [(.004, 0.), (0., .013)])
def test_real_height_and_relative_drift_still_stop_registration(setup, tmp_path, monkeypatch,
                                                                 height_m, tilt_rad):
    ref = setup.reference_survey
    live = copy(ref)
    frame = ga.read(ga.A / "hover/destination/observation/frame.json")
    base_camera = np.array(frame["T_base_flange"]) @ ref.hand
    tag = np.array(ref.geometry["racks"]["1"]["tags"]["4"]["corners_m"])
    origin = ga.centers(ref).mean(axis=0)
    motion = np.eye(4)
    motion[:3, :3] = cv2.Rodrigues(np.array([tilt_rad, 0., 0.]))[0]
    motion[:3, 3] = origin - motion[:3, :3] @ origin + [0., 0., height_m]
    live.poses = {r: motion @ ref.poses[r] for r in "AB"}

    def view(folder: Path, survey, mouths):
        pose = inverse(base_camera) @ survey.poses["A"]
        return rack_motion._View(base_camera, pose, _project(tag, pose, ref.camera),
                                 _project(mouths, pose, ref.camera), np.ones(200, bool), np.full(200, 18.))

    monkeypatch.setattr(rack_motion, "_view", view)
    rack_motion.measure_motion(ref, live, tmp_path, 1.)
    np.testing.assert_allclose(live.poses["A"], motion @ ref.poses["A"], atol=1e-9)
    with pytest.raises(ga.RackDriftError) as error:
        Registration(live, setup.ref, np.array(setup.ref["observation"]["flange_pose_m_rad"]))
    assert not error.value.report["absolute_ok" if height_m else "relative_ok"]


def test_station_reuses_december_pick_observation_without_second_fit(setup, tmp_path, monkeypatch):
    from dataclasses import replace
    from . import grid_station
    from . import vision

    src = deploy.RUNS / "20261224T144701286755Z_pick"
    if not src.is_dir():
        pytest.skip("December 24 Grid02 recording unavailable")
    inventory = tmp_path / "inventory"
    obs = copytree(src / "observation", inventory / "observation")
    survey = deploy.PickSurvey(PAIR, ga.read(obs / "camera_intrinsics.json"),
                               ga.read(ga.A / "side_d415.intrinsics.json"))
    survey.allow_center_refit = survey.inventory_only = survey.station = True
    wrist, side = (cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                   for path in (obs / "wrist_original.png", src / "survey_side_original.png"))
    survey.register(wrist, side, ga.read(obs / "frame.json")["T_base_flange"], inventory)
    grid_station._prepare_racks(survey, setup.reference_survey, inventory)
    raw = ga.read(inventory / "rack_drift.json")
    assert raw["report_only"] and not raw["absolute_ok"] and not raw["relative_ok"]
    assert (inventory / "common_rims.json").is_file()

    monkeypatch.setattr(deploy.legacy, "register", lambda *a: pytest.fail("second registration"))
    monkeypatch.setattr(rack_motion, "measure_motion", lambda *a, **kw: pytest.fail("second drift fit"))
    state = ga.read(src / "start.json")
    start = np.array(state["tcp"]), np.array(state["q"]), .010
    survey.marks = vision.select_side(survey.side_fields, PAIR)
    rig = SimpleNamespace(survey=survey, check=lambda: None)
    cached = replace(setup, dry_path=None, single_path=None)
    reg, profile, path = deploy.prepare_path(cached, rig, start, tmp_path, False, None, press=True)
    assert reg.raised.rack_drift["report_only"] and profile["rack_batch"]["live_checked"]
    assert len(path) and ga.read(tmp_path / "contact/result.json")["press_path_checked"]
