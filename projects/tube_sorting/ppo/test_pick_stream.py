"""Read the recorded AG4 attempt, then exercise only fake cameras and motors."""
import json
import numpy as np
import pytest

from . import deploy, hardware, review, startup
from .policy_io import ga, Reading, Registration
from .replay_io import plan
from .sensing import clearance
from .test_live import load_images
from .test_startup import captured, virtual_station


AG4_STOP = "20261219T073243Z_hold.json"
FAILED = ga.ROOT / "runs/20261219T072240270260Z_dry"


@pytest.fixture(scope="module")
def pick_bench(tmp_path_factory, recording):
    out = tmp_path_factory.mktemp("pick_only")
    setup = deploy.offline(out, check_press=False, pick_only=True)
    survey, ref = ga.recorded(out)
    obs = ref["observation"]
    assert setup.dry_path is None and len(setup.single_path) == 157
    start = Reading(np.array(obs["flange_pose_m_rad"]), np.array(obs["joint_rad"]), ref["width"], 0.)
    return setup, survey, start, load_images()


def test_tracking_uses_issued_points_only():
    t = hardware.Tracking()
    goal = np.array([.008, 0., 0.])
    t.issued(1., goal)
    t.observe(.999, np.zeros(3), 0.)
    assert t.reference is None and t.anchor is None
    t.observe(1.01, np.zeros(3), .01)
    t.issued(1.02, goal*2)
    t.observe(1.01, np.zeros(3), .33)
    np.testing.assert_array_equal(t.reference, goal)
    # Modest motion toward a previously sent point keeps the stream alive.
    t.observe(1.4, np.array([.003, 0., 0.]), .4)
    t.observe(1.7, np.array([.003, 0., 0.]), .7)
    # Orthogonal movement is not convergence on that point.
    with pytest.raises(ValueError, match="跟踪停滞"):
        t.observe(2.02, np.array([.003, .006, 0.]), 1.02)
    t.reset()
    t.issued(3., goal)
    for s in (3.001, 3.4, 3.9, 4.4):
        t.observe(s, goal + [.0009, 0., 0.], s)
    assert t.anchor is None


def test_tracking_on_failed_trace_and_frozen_feedback():
    rows = [json.loads(line) for line in (FAILED / "live.jsonl").read_text().splitlines()]
    commands = [r for r in rows if r["kind"] == "command"]
    assert len(commands) == 1204 and commands[-1]["k"] == 173
    tracker = hardware.Tracking()
    for r in rows:
        if r["kind"] == "event" and r["name"] == "clearance":
            tracker.reset()
        if r["kind"] != "command":
            continue
        # Legacy logs lack wall time at send. Replay in issuance order. The
        # current unissued waypoint must never enter this feedback comparison.
        tracker.observe(r["issued_s"], np.array(r["measured_pose"]), r["issued_s"])
        tracker.issued(r["completed_s"], np.array(r["pose"]))
    last = commands[-1]
    tracker.observe(last["completed_s"]+.008, np.array(last["measured_pose"]), last["issued_s"]+.008)
    assert tracker.error_m < .001 and tracker.count >= 1200
    tracker.reset()
    stuck = np.array(commands[200]["measured_pose"])
    with pytest.raises(ValueError, match="跟踪停滞"):
        for r in commands[200:300]:
            tracker.observe(r["issued_s"], stuck, r["issued_s"])
            tracker.issued(r["completed_s"], np.array(r["pose"]))


def test_high_ag4_return_uses_current_empty_pose(pick_bench):
    setup = pick_bench[0]
    p, q, w = captured(AG4_STOP)
    assert startup.plan(setup.cfg, (p, q, w), setup.profile)["kind"] == "direct_obs3"
    with pytest.raises(ValueError, match="持管"):
        startup.plan(setup.cfg, (p, q, .0058), setup.profile)
    moved = q.copy()
    moved[0] += .04
    state = ga.PiperModel(setup.cfg).fk(moved), moved, w
    assert startup.plan(setup.cfg, state, setup.profile)["kind"] == "direct_obs3"


def test_last_station_registration_and_pick(pick_bench, tmp_path):
    import cv2
    from types import SimpleNamespace
    from .vision import detect_marker_corners, rack_marker, solve_placement_poses, wrist
    setup = pick_bench[0]
    survey = ga.Survey(ga.PAIR, ga.read(ga.A / "wrist_d435.intrinsics.json"),
                      ga.read(ga.A / "side_d415.intrinsics.json"))
    # The raw side frame from OBS3 wasn't saved by this version. Use its
    # recorded measurements, not before_motion.png from the parked arm.
    marks = ga.read(FAILED / "survey.json")
    side = marks["side"]
    assert side["source_rim_direct"] and not side["destination_rim_direct"]
    assert (side["source"], side["destination"]) == ga.PAIR
    assert marks["wrist"]["AG4"]["occupied"] and not marks["wrist"]["BE4"]["occupied"]
    survey.marks = SimpleNamespace(uv=np.array([side["pick_uv"], side["place_uv"]]))
    image = cv2.imread(str(FAILED / "observation/wrist_original.png"))
    target, _ = rack_marker(survey.geometry["racks"]["1"])
    corners = detect_marker_corners(image, target, roi=(280, 180, 120, 120))
    _, fit = solve_placement_poses(image, survey.camera, survey.geometry, {"4": corners}, 4,
                                   max_reprojection_px=1., target_slot="E4", source_slot="G4")
    assert fit["refinement"]["status"] == "refined"
    flange = np.array(ga.read(FAILED / "observation/frame.json")["T_base_flange"])
    for rack, box in zip("AB", ("1", "2")):
        survey.poses[rack] = flange @ survey.hand @ fit["T_camera_rack"]
        slots = survey.geometry["racks"][box]["slots_m"]
        survey.slots[rack] = np.array([slots[name] for name in wrist.NAMES])
    obs = ga.read(FAILED / "start.json")
    state = Reading(np.array(obs["tcp"]), np.array(obs["q"]), obs["width_m"], 0.)
    reg = Registration(survey, setup.ref, state.pose)
    np.testing.assert_allclose(reg.delta, ga.read(FAILED / "clearance.json")["delta_m"], atol=1.e-9)
    profile = clearance(setup.profile, reg, survey)
    result, path = plan(setup.cfg, profile, setup.actor, survey, setup.ref, state, tmp_path / "pick",
                        False, approved=setup.single_path, pick_only=True)
    assert result["simulated"] and not result["hardware_opened"] and not result["simulated_release"]
    assert len(path) == 157 and abs(path[-1, 2] - .279) < .001
    assert not result["transfer_started"] and not result["press_executed"]


def test_pick_cli_from_actual_ag4_stop(pick_bench, tmp_path, monkeypatch):
    plant, calls = virtual_station(pick_bench, tmp_path / "virtual", monkeypatch, source=AG4_STOP)
    def rig(cfg, out):
        plant.out = out
        return plant
    monkeypatch.setattr(deploy, "Rig", rig)
    deploy.main(["pick"])
    out, = list(tmp_path.glob("*_pick"))
    assert calls == ["RUN STREAM PICK AG4", "read", "enable", "move", "register"]
    assert not (out / "high").exists() and not (out / "offline/dry").exists()
    assert (out / "entry/approach.jsonl").is_file() and not (out / "return.jsonl").exists()
    assert ga.read(out / "entry.json")["kind"] == "direct_obs3"
    assert ga.read(out / "operator.json")["prior"] is None
    assert not plant.released and plant.loaded and plant.hold_requests == 1
    assert plant.jaws == [.010, .0051] and set(plant.speeds) == {10}
    assert not plant.vertical_moves and abs(plant.p[2]-.279) < .001
    result, io = ga.read(out / "complete.json"), ga.read(out / "io.json")
    assert result["steps"] == 157 and result["status"] == "pick_completed"
    assert result["pick_only"] and not result["dry"] and not result["transfer_started"]
    assert result["held_width_m"] == plant.w and result["held_force_n"] == -.3
    assert io["contact"]["outcome"] == "likely_held" and ga.read(out / "shaft.json")["detected"]
    audit = review.read(out)
    assert audit["tracking"]["samples"] > 1500 and not audit["release_verified"]
    assert audit["lift_confirmed"] and audit["pick_only"] and not audit["transfer_started"]
    assert not result["press_executed"] and not result["release_command_sent"]


@pytest.mark.parametrize("flags", [["--press"], ["--prior", "untrusted"]])
def test_pick_cannot_take_press_or_prior(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(deploy, "RUNS", tmp_path)
    with pytest.raises(SystemExit):
        deploy.main(["pick", *flags])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", ["no_ag4", "no_lift"])
def test_pick_fault_never_releases_or_transfers(pick_bench, tmp_path, monkeypatch, fault):
    plant, calls = virtual_station(pick_bench, tmp_path, monkeypatch, source=AG4_STOP)
    plant.fault = fault
    with pytest.raises((ValueError, RuntimeError)):
        deploy.manual("pick", None, tmp_path, pick_bench[0])
    assert calls.count("move") == 1 and plant.hold_requests == 1
    assert not plant.released and not plant.vertical_moves and set(plant.speeds) == {10}
    assert plant.jaws == ([.010] if fault == "no_ag4" else [.010, .0051])
    assert not (tmp_path / "complete.json").exists()
