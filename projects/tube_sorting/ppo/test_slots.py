"""Selectable A-to-B slots. Recorded OBS3 frames and simulated devices only."""
from dataclasses import replace
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import deploy, sensing, slots
from .policy_io import PAIR, ROOT, Registration, ga, tool_xyz
from .sensing import clearance, loaded_reference
from .test_live import bench
from .test_pick_survey import side_calibration
from .test_startup import virtual_station
from .vision import wrist

RUN = ROOT / "runs/20261219T095326240713Z_single"


def observation(pair, out):
    s = deploy.PickSurvey(pair, ga.read(RUN / "observation/camera_intrinsics.json"),
                          side_calibration())

    def image(name):
        return cv2.cvtColor(cv2.imread(str(RUN / name)), cv2.COLOR_BGR2RGB)

    frame = ga.read(RUN / "observation/frame.json")
    record = s.register(image("observation/wrist_original.png"), image("survey_side_original.png"),
                        frame["T_base_flange"], out)
    ga.save(out / "survey.json", record)
    return s


@pytest.mark.parametrize("flags", [
    ["single", "--source", "A10"], ["single", "--source", "AG1"],
    ["single", "--source", "BF3"], ["single", "--dest", "AF5"],
    ["pick", "--source", "AA4"], ["single", "--dest", "BK5"],
    ["single", "--source", "BF3", "--dest", "AG4"],
    ["dry", "--source", "AF5"], ["observe", "--dest", "BF3"],
    ["single", "--dest", "BF3", "--prior", "other"]])
def test_refuse_before_run_folder(monkeypatch, tmp_path, flags):
    monkeypatch.setattr(deploy, "RUNS", tmp_path)
    with pytest.raises(SystemExit) as exc:
        deploy.main(flags)
    assert exc.value.code == 2 and not list(tmp_path.iterdir())


def test_slot_prompts(monkeypatch):
    calls = []
    monkeypatch.setattr(deploy.legacy, "prompt", calls.append)
    for mode in ("pick", "single"):
        deploy.approve(mode, dict(channel="virtual", serial="test"), press=False,
                       with_prior=False, pair=("AF5", "BF3"))
    assert calls == ["RUN STREAM PICK AF5 BF3", "RUN STREAM SINGLE AF5 BF3"]


def test_reject_occupied_destination(tmp_path):
    with pytest.raises(ValueError, match="destination"):
        observation(("AG5", "BE5"), tmp_path)


def test_selected_geometry_and_plan(bench, tmp_path):
    setup, reference, state, _ = bench
    pair = ("AF5", "BF3")
    virtual, ref = slots.nominal(reference, setup.ref, pair)
    profile = slots.slot_profile(setup.cfg, setup.profile, reference, pair)
    live = observation(pair, tmp_path)
    loaded_reference(live, "F3", live=True)
    reg = Registration(live, ref, state.pose)
    assert reg.pair == pair and reference.pair == PAIR and setup.profile["slot"] == "E4"
    np.testing.assert_allclose(reg.view[4:8], live.marks.uv.ravel())
    np.testing.assert_allclose(reg.centres - reg.taught, reg.delta[:, :2], atol=1e-12)
    np.testing.assert_allclose(ref["sim_xy"] - ga.SIM, [[12.545, 12.545], [-12.545, -12.545]])
    assert profile["slot"] == "F3" and profile["rack_batch"]["source"] == "F5"
    with pytest.raises(ValueError, match="Wrong clearance"):
        clearance(setup.profile, reg, live)
    with pytest.raises(ValueError, match="does not match"):
        Registration(live, setup.ref, state.pose)
    p = clearance(profile, Registration(virtual, ref, state.pose), virtual)
    _, preview = deploy.plan(setup.cfg, p, setup.actor, virtual, ref, state, tmp_path/"nominal", False)
    report, path = deploy.plan(setup.cfg, clearance(profile, reg, live), setup.actor, live, ref,
                               state, tmp_path/"live", False, approved=preview)
    assert report["pair"] == pair and report["steps"] == 389
    for j, event in enumerate(("close", "release")):
        tip = tool_xyz(path[report["events"][event]])
        assert np.linalg.norm(tip[:2] - reg.centres[j]) <= .001
    bad = live.marks
    live.marks = replace(bad, pair=PAIR)
    with pytest.raises(ValueError, match="does not match"):
        Registration(live, ref, state.pose)


def projected_rims(image, camera, grid, occupied, index, seed):
    """Simulate detected rim pixels at the new camera pose. No recorded BF3 descent exists."""
    assert not occupied[index]
    if index == wrist.NAMES.index("D5"):
        uv = wrist._project(grid[index:index+1], seed, camera)[0]
        assert 0 < uv[0] < 640 and 0 < uv[1] < 480
        return dict(status="refined", slot_index=index, pixel_uv=uv.tolist(),
                    T_camera_rack=seed, validation={"matches": 4}, rim_matches=8)
    assert index == wrist.NAMES.index("F3")
    ref = ga.read(ga.A / "upright/upright_view/refined/refinement.json")
    transform = np.array(ref["T_camera_rack"])
    rays = np.linalg.solve(camera["matrix"], np.c_[list(ref["rim_pixels"].values()),
                           np.ones(len(ref["rim_pixels"]))].T).T @ transform[:3, :3]
    origin = -transform[:3, :3].T @ transform[:3, 3]
    xyz = origin - rays * (origin[2] / rays[:, 2:])
    points = wrist._project(xyz, seed, camera)
    rims = {wrist.NAMES.index(name): uv.tolist() for name, uv in zip(ref["rim_pixels"], points)
            if 0 <= uv[0] < 640 and 0 <= uv[1] < 480 and occupied[wrist.NAMES.index(name)]}
    return dict(status="refined", slot_index=index, rim_pixels=rims,
                pixel_uv=wrist._project(grid[index:index+1], seed, camera)[0].tolist())


@pytest.mark.parametrize("gui_press, dest", [(False, "BF3"), (True, "BF3"), (True, "BD5")])
def test_custom_single(bench, tmp_path, monkeypatch, gui_press, dest):
    # Retain the real AG4 lift images. The destination detector is simulated.
    src = tmp_path / "obs"
    src.mkdir()
    survey = observation(("AG4", dest), src)
    sides = [cv2.imread(str(RUN / (name+"_side.png"))) for name in ("before_lift", "lift")]
    fake = (*bench[:1], survey, bench[2], (bench[3][0], sides))
    plant, calls = virtual_station(fake, tmp_path / "virtual", monkeypatch, fault="already")
    plant.enable_at_rest = lambda *args: calls.append("enable")

    def rig(cfg, out):
        plant.out = out
        return plant

    monkeypatch.setattr(deploy, "Rig", rig)
    monkeypatch.setattr(wrist, "refine_close_rack", projected_rims)
    args = ["single", "--source", "ag4", "--dest", dest.lower()]
    if gui_press:
        monkeypatch.setenv("PPO_GUI_SINGLE", f"AG4 {dest} PRESS")
        monkeypatch.setattr(deploy, "gui_confirm", lambda *_: pytest.fail("unexpected popup"))
        args.extend(["--gui-parent", str(os.getppid()), "--press"])
    deploy.main(args)
    out, = tmp_path.glob("*_single")
    assert calls == ([] if gui_press else ["RUN STREAM SINGLE AG4 BF3"]) + ["read", "register", "enable"]
    assert plant.released and plant.jaws == [.010, .0051, .012] + ([0., .010] if gui_press else [])
    assert ga.read(out/"complete.json")["press_executed"] is gui_press
    if dest == "BD5":
        assert abs(abs(plant.p[5]) - np.pi) < .02
    if gui_press:
        assert ga.read(out/"post_press/preflight.json")["pair"] == ["AG4", dest]
        assert ga.read(out/"offline/single/result.json")["press_path_checked"]
        assert ga.read(out/"contact/result.json")["press_path_checked"]
        assert len(plant.vertical_moves) == 2 and plant.vertical_moves[0] == .236
    for name in ("operator.json", "complete.json", "offline/result.json", "contact/result.json"):
        assert ga.read(out/name)["pair"] == ["AG4", dest]
    assert ga.read(out/"complete.json")["status"] == "single_completed"
    assert not ga.read(out/"offline/result.json")["replayed_history"]
    assert not (out/"offline/recording").exists()
    assert not (out/"high").exists() and not (out/"offline/dry").exists()


def test_pick_does_not_need_placement_or_replay_evidence(recording, tmp_path, monkeypatch):
    # Simulate absent archived evidence without changing the calibration directory.
    def unexpected(*args, **kwargs):
        pytest.fail("Pick-only attempted to verify a past outcome or loaded destination")

    monkeypatch.setattr(deploy, "check_recording", unexpected)
    monkeypatch.setattr(deploy, "loaded_reference", unexpected)
    monkeypatch.setattr(sensing, "PLACEMENT_REFERENCES", {"missing/destination": ""})
    monkeypatch.setattr(sensing, "REPLAY_EVIDENCE", {"missing/recording": ""})
    setup = deploy.offline(tmp_path, pair=("AG4", "BF3"), pick_only=True,
                           include_high=False, check_press=False)
    assert set(ga.read(tmp_path / "offline/wrist_references.json")) == {"AG4"}
    assert len(setup.single_path) == 157

    live = tmp_path / "live"
    live.mkdir()
    survey = observation(setup.pair, live)
    obs = setup.ref["observation"]
    initial = np.array(obs["flange_pose_m_rad"]), np.array(obs["joint_rad"]), setup.ref["width"]
    monkeypatch.setattr(deploy.legacy, "register", lambda *args: None)
    monkeypatch.setattr(deploy.legacy, "start_sample", lambda *args: initial)
    rig = SimpleNamespace(survey=survey, check=lambda: None)
    deploy.preflight(setup, rig, None, initial, live, False, None, pick_only=True)
    assert ga.read(live / "contact/result.json")["pick_only"]


def test_history_check_still_checks_archived_evidence(recording, tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "RUNS", tmp_path)
    monkeypatch.setattr(sensing, "REPLAY_EVIDENCE", {"hover/pick/aligned_grasp_pose.json": "invalid"})
    with pytest.raises(ValueError, match="V4 reference has changed"):
        deploy.main(["check", "--source", "AF5", "--dest", "BF3"])


@pytest.mark.parametrize("pair, yaw_deg", [
    (("AG7", "BE7"), 0), (("AF6", "BE7"), 0), (("AB2", "BJ9"), -90), (("AJ9", "BB2"), -90),
])
def test_inner_workspace_and_press(recording, tmp_path, pair, yaw_deg):
    setup = deploy.offline(tmp_path, pair=pair, include_high=False, check_press=True)
    root = tmp_path / "offline"
    selected = ga.read(root / "selected.json")
    result = ga.read(root / "single/result.json")
    assert result["press_path_checked"] and result["steps"] == 389
    assert not result["hardware_opened"] and selected["yaw_deg"] == yaw_deg
    path = setup.single_path
    events = result["events"]
    # A turn must finish before grasping and remain through withdrawal.
    delta = ga.wrap(path[events["source_view"]:, 5] - ga.DOWN[2] - np.deg2rad(yaw_deg))
    assert np.max(abs(delta)) < .02
    assert abs(path[events["clearance"], 2] - selected["carry_m"]) < .0005
    assert abs(path[events["dest_view"], 2] - selected["align_m"]) < .0005
    assert abs(path[events["release"], 2] - selected["align_m"]) < .0005
    if pair == ("AF6", "BE7"):
        assert path[events["release"], 1] < -.094
    if pair == ("AB2", "BJ9"):
        assert selected["carry_m"] > .279 and selected["align_m"] > .257


def test_wrist_pixels_follow_yaw(bench, monkeypatch):
    setup, _, _, _ = bench
    aim = np.array(setup.opts["grasp"]["setpoint_px"])
    detection = SimpleNamespace(center_px=aim + [3., -1.], source="rim", confidence=1.)
    monkeypatch.setattr(sensing.InnerRimCenter, "estimate", lambda *args: detection)

    def estimate(angle):
        pose = np.r_[0., 0., .24, -np.pi, 0., angle]
        return sensing.detect_mouth(np.zeros((480, 640, 3), np.uint8), pose, setup.opts,
                                    setup.pitch, "test", 1, 1., verify=True)["xy_m"]

    dx, dy = estimate(-np.pi/2)
    np.testing.assert_allclose(estimate(-np.pi), [dy, -dx], atol=1e-12)
    np.testing.assert_allclose(estimate(np.pi), [dy, -dx], atol=1e-12)


def test_turned_destination_correction_in_base_axes(bench, monkeypatch):
    setup, survey, state, _ = bench
    virtual, ref = slots.nominal(survey, setup.ref, ("AG4", "BD5"))
    reg = Registration(virtual, ref, state.pose)
    pose = np.r_[reg.centres[1], reg.align_m, reg.down]
    camera = sensing.from_pose(pose) @ virtual.hand
    shift = np.array([.0003, -.0004, 0.])

    def fitted(image, camera_model, grid, occupied, index, seed):
        measured = seed.copy()
        measured[:3, 3] += camera[:3, :3].T @ shift
        return dict(status="refined", slot_index=index, T_camera_rack=measured,
                    pixel_uv=[342., 264.], validation={"matches": 4}, rim_matches=8)

    monkeypatch.setattr(wrist, "refine_close_rack", fitted)
    result = sensing.aperture(None, pose, virtual, reg, verify=True)
    np.testing.assert_allclose(result["xy_m"], reg.centres[1] + shift[:2], atol=1e-12)
    shift[0] = .0015
    with pytest.raises(ValueError, match="Unverified V5"):
        sensing.aperture(None, pose, virtual, reg, verify=True)
