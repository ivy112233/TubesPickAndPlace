"""Offline OBS3 entry tests with real recorded feedback, no SDK connection."""
from contextlib import nullcontext
import json
from types import SimpleNamespace
import struct
import time

import numpy as np
import pytest

from . import deploy, startup
from .policy_io import Reading, ga, tool_xyz
from .test_live import Plant, bench


ORIGINAL = "20261219T064007Z_passive.json"
AFTER_HOLD = "20261219T071456Z_hold.json"


def captured(name=ORIGINAL):
    record = ga.read(deploy.ROOT / "validation" / name)
    packets = record["feedback"]
    assert record["can"]["serial"] == deploy.TUBE_CAN and record["frames"] == 224
    assert all(sum(v.values()) == 28 for v in packets.values())
    words = []
    for key in ("2A2", "2A3", "2A4", "2A5", "2A6", "2A7"):
        assert len(packets[key]) == 1
        words.extend(struct.unpack(">ii", bytes.fromhex(next(iter(packets[key])))))
    raw = np.array(words)
    pose = np.r_[raw[:3]*1.e-6, np.deg2rad(raw[3:6]*.001)]
    angles = np.deg2rad(raw[6:]*.001)
    widths = {int(buf[:8], 16) for buf in packets["2A8"]}
    assert widths == {140}
    return pose, angles, widths.pop()*1.e-6


def ag7_stop():
    # 20261220T150305904094Z_single/initial.json, stopped at the inspection plane.
    pose = np.r_[.281666, .081424, .240275, np.deg2rad([-179.930, .019, -89.983])]
    joints = np.deg2rad([16.123, 87.324, -65.755, 73.348, 0., 16.107])
    return pose, joints, .01001


@pytest.mark.parametrize("mode", ["zero", "old_fold", "near", "obs3", "old_be4", "off_axis",
                                  "outside_park", "ag7", "ag7_rotated"])
def test_direct_departures(bench, mode, monkeypatch):
    setup = bench[0]
    cfg = setup.cfg
    model = ga.PiperModel(cfg)
    q = np.array(cfg["survey_seed"]["joint_rad"])
    w = .00014
    if mode == "old_be4":
        old = ga.read(ga.ROOT / "runs/20261219T030806697758Z_dry/complete.json")
        state = np.array(old["final_pose"]), np.array(old["final_joint_rad"]), w
    elif mode == "outside_park":
        # Outside the base-side box in the old startup routine.
        p = np.r_[.095363, -.000749, .181510, np.deg2rad([-100.839, .631, -92.543])]
        q = np.deg2rad([.673, -.536, 1.049, 15.330, 3.040, 1.226])
        state = p, q, .00007
    elif mode == "ag7":
        state = ag7_stop()
    else:
        if mode == "zero":
            q[:] = 0.
        elif mode == "old_fold":
            q = startup.obs.parked_reference()[0]
        elif mode == "near":
            q[2] += .021
        elif mode == "off_axis":
            _, q, w = captured()
            q[0] += .12
        elif mode == "ag7_rotated":
            _, q, w = ag7_stop()
            q[0] -= .65
            q[5] -= .65
        state = model.fk(q), q, w
    monkeypatch.setattr(startup.obs, "check_space", lambda *a, **kw: pytest.fail("legacy park box"))
    answer = startup.plan(cfg, state, setup.profile)
    if mode == "obs3":
        assert answer["kind"] == "at_obs3" and answer["targets"] == []
        return
    assert answer["kind"] == "direct_obs3" and answer["speed_percent"] == 10
    goal, = answer["targets"]
    np.testing.assert_array_equal(goal, cfg["survey_seed"]["joint_rad"])


@pytest.mark.parametrize("case", ["wide", "bad_fk", "bad_joint", "joint_limit", "low_over_tubes"])
def test_departure_guards(bench, case):
    setup = bench[0]
    cfg = setup.cfg
    model = ga.PiperModel(cfg)
    p, q, w = ag7_stop()
    if case == "wide":
        w = .021
    elif case == "bad_fk":
        p[2] += .04
    elif case == "bad_joint":
        q[2] = np.nan
    elif case == "joint_limit":
        q[0] = cfg["arm"]["joint_limits_rad"][0][1] + .01
        p = model.fk(q)
    elif case == "low_over_tubes":
        q[2] += .08
        q[3] -= .08
        p = model.fk(q)
        assert tool_xyz(p)[2] < .12
    with pytest.raises(ValueError):
        startup.plan(cfg, (p, q, w), setup.profile)


def virtual_station(bench, tmp_path, monkeypatch, fault="", *, source=ORIGINAL, initial=None):
    setup, survey, _, photos = bench
    p, q, w = captured(source) if initial is None else initial
    if fault == "already":
        q = np.array(setup.cfg["survey_seed"]["joint_rad"])
        p = ga.PiperModel(setup.cfg).fk(q)
    if fault == "joint_limit":
        q[0] = setup.cfg["arm"]["joint_limits_rad"][0][1] + .01
        p = ga.PiperModel(setup.cfg).fk(q)
    plant = Plant(tmp_path, setup, Reading(p, q, w, 0.), survey, photos)
    link = dict(channel="virtual", serial=deploy.TUBE_CAN)
    calls = []
    plant.settings = setup.opts
    plant.preview = dict(destination_rim_direct=False)
    plant.is_set = lambda: False
    plant.monitor = plant.session = nullcontext
    plant.close = lambda: []
    def connect(rig, can, *, parked):
        assert parked and rig is plant and link == can
        calls.append("read")
        return p.copy(), q.copy(), w
    plant.connect_at_rest = connect
    def enable(*, speed_percent, payload_level, reset_controller):
        assert speed_percent == 10 and not reset_controller
        calls.append("enable")
    plant.prepare_gripper = enable
    def joint(goal, pct, *, progress_callback):
        assert pct == 10 and not plant.jaws
        calls.append("move")
        before = plant.q.copy()
        diff = goal-before
        # Match the driver callback spacing on the measured ~0.20 rad/s plateau.
        count = int(np.ceil(max(abs(diff)) / (.20 * .03)))
        for step in np.linspace(0., np.max(abs(diff)), count+1):
            plant.q = before + np.sign(diff)*np.minimum(step, abs(diff))
            if fault == "stall_j3":
                plant.q[2] = before[2]
            if fault == "feedback" and step > .01:
                plant.fault = "stale"
            plant.p = plant.fk(plant.q)
            progress_callback()
            time.sleep(.03)
    plant.move_joint = joint
    def register(rig, device, out):
        assert not plant.poses and not plant.jaws
        ga.verify_start(setup.cfg, plant.p, plant.q, plant.w)
        calls.append("register")
        if fault == "camera":
            raise RuntimeError("No new image")
        ga.save(out / "survey.json", dict(test_only=True))
    monkeypatch.setattr(deploy, "RUNS", tmp_path.parent)
    monkeypatch.setattr(deploy, "Rig", lambda cfg, out: plant)
    monkeypatch.setattr(deploy, "PickDevices", lambda *args, cancel_event: plant)
    monkeypatch.setattr(deploy, "binding", lambda: link)
    monkeypatch.setattr(startup, "binding", lambda: link)
    monkeypatch.setattr(deploy.legacy, "register", register)
    monkeypatch.setattr(deploy.legacy, "prompt", lambda phrase: calls.append(phrase))
    monkeypatch.setattr(deploy, "signal", SimpleNamespace(SIGINT=2, SIGTERM=15, SIGHUP=1,
                                                         signal=lambda *args: None))
    tty = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(deploy, "sys", SimpleNamespace(stdin=tty, stdout=tty))
    return plant, calls


@pytest.mark.parametrize("source", [ORIGINAL, AFTER_HOLD], ids=["parked", "held"])
def test_dry_reaches_obs3_before_ppo_and_returns(bench, tmp_path, monkeypatch, source):
    out = tmp_path / "sim_dry"
    out.mkdir()
    plant, calls = virtual_station(bench, out, monkeypatch, source=source)
    deploy.manual("dry", None, out, bench[0])
    assert calls == ["RUN STREAM DRY AG4 BE4 RETURN OBS3", "read", "enable", "move",
                     "register", "move"]
    assert ga.read(out / "entry.json")["kind"] == "direct_obs3"
    np.testing.assert_array_equal(ga.read(out / "initial.json")["joint_rad"], captured(source)[1])
    assert not (out / "entry/lifted.json").exists()
    assert ga.read(out / "initial.json")["obs3_distance_m"] > .38
    assert ga.read(out / "start.json")["tcp"][2] > .51
    assert len(plant.poses) > 1988 and plant.hold_requests == 1 and not plant.jaws
    assert deploy.prior_dry(out.name, bench[0].code)[1].shape == (497, 6)


@pytest.mark.parametrize("fault", ["", "already", "feedback", "stall_j3", "joint_limit", "camera"])
def test_observe_or_abort_without_ppo(bench, tmp_path, monkeypatch, fault):
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, fault)
    if fault in ("", "already"):
        deploy.manual("observe", None, tmp_path, bench[0])
        result = ga.read(tmp_path / "complete.json")
        assert result["status"] == "observation_completed"
        assert calls[0] == "RUN OBS3"
        assert calls.count("move") == (0 if fault else 1)
        assert calls.count("enable") == (0 if fault else 1)
        assert "register" not in calls
    else:
        with pytest.raises((ValueError, RuntimeError)):
            deploy.manual("dry", None, tmp_path, bench[0])
        assert (tmp_path / "initial.json").is_file()
        assert not (tmp_path / "complete.json").exists()
        if fault == "joint_limit":
            assert "enable" not in calls and "move" not in calls
            assert not getattr(plant, "hold_requests", 0)
        else:
            assert plant.hold_requests == 1
            assert calls.count("move") == 1
            if fault == "stall_j3":
                rows = (tmp_path / "entry/approach.jsonl").read_text().splitlines()
                np.testing.assert_array_equal(json.loads(rows[-1])["q"], plant.q)
    assert not plant.poses and not plant.jaws


@pytest.mark.parametrize("xyz, rpy_deg, joints_deg, width", [
    # 20261220T132007142365Z_single, passive J2/J3 offsets.
    ([.081867, .000162, .141116], [-119.255, -1.462, -91.207],
     [1.401, -2.474, 2.510, 34.241, 2.990, 0.], .00007),
    # 20261220T142133070539Z_single, J1 starts beyond the OBS3 angle.
    ([.088661, .006982, .161825], [-112.305, -4.559, -84.067],
     [4.757, -.575, .790, 27.007, .640, -4.664], .01001),
])
def test_park_to_obs3_is_one_movej_without_motor_state_query(
        bench, tmp_path, monkeypatch, xyz, rpy_deg, joints_deg, width):
    p = np.r_[xyz, np.deg2rad(rpy_deg)]
    q = np.deg2rad(joints_deg)
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, initial=(p, q, width))
    monkeypatch.setattr(startup.obs, "parked_reference", lambda: pytest.fail("historical pose lookup"))
    plant.get_driver_states = lambda *_: pytest.fail("unexpected rest status query")
    deploy.manual("observe", None, tmp_path, bench[0])
    assert calls == ["RUN OBS3", "read", "enable", "move"]
    assert not plant.jaws and not plant.poses
    entry = ga.read(tmp_path / "entry.json")
    assert entry["kind"] == "direct_obs3"
    goal, = entry["targets"]
    np.testing.assert_array_equal(goal, bench[0].cfg["survey_seed"]["joint_rad"])
    ga.verify_start(bench[0].cfg, plant.p, plant.q, plant.w)


@pytest.mark.parametrize("j2, j3", [(-1.5, 1.5), (-2.4, .8)])
def test_park_does_not_require_a_recorded_joint_pair(bench, j2, j3):
    cfg = bench[0].cfg
    model = ga.PiperModel(cfg)
    q = np.deg2rad([1.401, j2, j3, 34.241, 2.990, 0.])
    pose = model.fk(q)
    plan = startup.plan(cfg, (pose, q, .00007), bench[0].profile)
    goal, = plan["targets"]
    np.testing.assert_array_equal(goal, cfg["survey_seed"]["joint_rad"])
    startup.obs.check_feedback(cfg, pose, q, q, goal, True)
    with pytest.raises(ValueError, match="outside range"):
        startup.obs.check_feedback(cfg, pose, q, q, goal, False)
    with pytest.raises(ValueError, match="at limit"):
        startup.obs.check_leg(cfg, model, q, q, first=True)


def test_ag7_restart_one_movej_through_live_callbacks(bench, tmp_path, monkeypatch):
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, initial=ag7_stop())
    monkeypatch.setattr(startup.obs, "check_space", lambda *a, **kw: pytest.fail("legacy park box"))
    deploy.manual("observe", None, tmp_path, bench[0])
    assert calls == ["RUN OBS3", "read", "enable", "move"]
    assert not plant.jaws and not plant.poses
    ga.verify_start(bench[0].cfg, plant.p, plant.q, plant.w)
    log = (tmp_path / "entry/approach.jsonl").read_text().splitlines()
    goals = [row["goal"] for row in map(json.loads, log) if "goal" in row]
    np.testing.assert_array_equal(goals, [bench[0].cfg["survey_seed"]["joint_rad"]])


def test_partial_unfold_checks_tag_after_arrival(bench, tmp_path, monkeypatch):
    # 090857 was rejected at J1 even though both OBS3 paths fit.
    pose = np.r_[.085073, .002697, .145703, np.deg2rad([-122.399, -5.551, -85.151])]
    q = np.deg2rad([2.075, 2.953, .732, 33.535, .627, -6.171])
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, initial=(pose, q, .00511))
    del plant.preview

    def missing_tag(rig, device, out):
        ga.verify_start(bench[0].cfg, plant.p, plant.q, plant.w)
        calls.append("survey")
        raise ValueError("D415 central tag missing")

    monkeypatch.setattr(deploy.legacy, "register", missing_tag)
    with pytest.raises(ValueError, match="观察位 3 的 D415"):
        deploy.manual("pick", None, tmp_path, bench[0])
    assert calls == ["RUN STREAM PICK AG4", "read", "enable", "move", "survey"]
    assert ga.read(tmp_path / "entry.json")["kind"] == "direct_obs3"
    assert plant.hold_requests == 1 and not plant.poses and not plant.jaws
    assert not (tmp_path / "complete.json").exists()


def test_obscured_parked_tag_does_not_prevent_camera_session(tmp_path, monkeypatch):
    station = deploy.station
    closed = []
    rig = deploy.Rig({}, tmp_path)
    rig.obs3_first = True
    frame = SimpleNamespace(color=np.zeros((480, 640, 3), dtype=np.uint8))
    monkeypatch.setattr(station, "DeviceLease", lambda cfg: SimpleNamespace(close=lambda: closed.append("lease")))
    monkeypatch.setattr(station, "camera", lambda cfg, side: SimpleNamespace(
        start=lambda: None, capture=lambda: frame, stop=lambda: closed.append(side)))
    monkeypatch.setattr(station, "LiveCamera", lambda raw, callback: raw)
    monkeypatch.setattr(station, "intrinsics", lambda *args: {})
    monkeypatch.setattr(deploy, "PickSurvey", lambda *args: object())
    monkeypatch.setattr(station, "shared_wrist", lambda *args: nullcontext())
    monkeypatch.setattr(rig, "next_pair", lambda: (frame, frame))
    with rig.session():
        assert (tmp_path / "before_motion.png").is_file()
        assert ga.read(tmp_path / "preview.json") == {"registration": "deferred_to_obs3"}
    assert closed == [True, False, "lease"]


def simulate_startup_jaw(plant, calls, *, stuck=False):
    move = plant.move_gripper

    def adjust(target, force, *, tolerance_m, grasp=False):
        if "register" in calls:
            return move(target, force, tolerance_m=tolerance_m, grasp=grasp)
        assert not grasp and (target, force, tolerance_m) == (.010, 1., .001)
        calls.append("jaw")
        plant.w = .019 if stuck else target

    plant.move_gripper = adjust
    plant.wait_for_gripper_still = lambda *a, **kw: calls.append("settle")


def prepare_grid(bench, out, plant):
    setup = bench[0]
    grid = deploy.GridStartup(setup.cfg, setup.opts, setup.profile, setup.code)
    return deploy.on_device("inventory", out, grid, plant, plant, deploy.binding(), None, None, False)


@pytest.mark.parametrize("case,width", [
    ("already", 0.), ("already", .010), ("near", .00581), ("near", .012),
    ("near", .040), ("near", -.025), ("near", .100), ("stuck", .040),
])
def test_gui_sets_one_jaw_target_before_any_move(bench, tmp_path, monkeypatch, case, width):
    cfg = bench[0].cfg
    q = np.array(cfg["survey_seed"]["joint_rad"])
    if case != "already":
        q[2] += .021
    initial = ga.PiperModel(cfg).fk(q), q, width
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, initial=initial)
    simulate_startup_jaw(plant, calls, stuck=case == "stuck")
    if case == "stuck":
        with pytest.raises(ValueError, match="未到达"):
            prepare_grid(bench, tmp_path, plant)
        assert calls == ["read", "enable", "jaw", "settle"] and plant.hold_requests == 1
        return
    prepare_grid(bench, tmp_path, plant)
    moves = [] if case == "already" else ["move"]
    assert calls == ["read", "enable", "jaw", "settle", *moves, "register"]
    assert ga.read(tmp_path / "start.json")["width_m"] == .010
    assert ga.read(tmp_path / "initial.json")["width_m"] == width


@pytest.mark.parametrize("width", [.040, .00581, -.025, .100])
def test_no_auto_jaw_in_low_rack(bench, tmp_path, monkeypatch, width):
    _, q, _ = ag7_stop()
    q[2] += .08
    q[3] -= .08
    p = ga.PiperModel(bench[0].cfg).fk(q)
    assert tool_xyz(p)[2] < .12
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, initial=(p, q, width))
    with pytest.raises(ValueError, match="扫过试管"):
        prepare_grid(bench, tmp_path, plant)
    assert calls == ["read"] and not plant.jaws


def test_gui_can_leave_inspection_plane_with_any_initial_width(bench):
    setup = bench[0]
    p, q, _ = ag7_stop()
    profile = dict(setup.profile, grid_startup=True)
    for width in (0., .00581, .010, .040):
        route = startup.plan(setup.cfg, (p, q, width), profile)
        assert route["kind"] == "direct_obs3" and route["jaw_target_m"] == .010


def test_startup_contact_stops_before_opening(bench, tmp_path, monkeypatch):
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, fault="already")
    msg = plant.get_gripper_status()
    msg.msg.force = -.3
    plant.get_gripper_status = lambda: msg
    with pytest.raises(ValueError, match="接触力"):
        prepare_grid(bench, tmp_path, plant)
    assert calls == ["read", "enable"] and not plant.jaws


@pytest.mark.parametrize("stop_short", [False, True])
def test_gui_plans_both_legs_before_entry(bench, tmp_path, monkeypatch, stop_short):
    # Simulated posture. The direct independent-axis profile dips below 168 mm.
    setup = bench[0]
    q = np.array([.292, .622, -.274, .203, -.333, .297])
    initial = ga.PiperModel(setup.cfg).fk(q), q, .010
    with pytest.raises(startup.obs.OutsideStartupSpace, match="扫过试管"):
        startup.plan(setup.cfg, initial, setup.profile)
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, initial=initial)
    simulate_startup_jaw(plant, calls)
    if stop_short:
        def settle_short():
            plant.q[0] += .01
            plant.p = plant.fk(plant.q)
        plant.wait_for_joints_still = settle_short
        with pytest.raises(ValueError, match="中间点未到位"):
            prepare_grid(bench, tmp_path, plant)
        assert calls == ["read", "enable", "jaw", "settle", "move"] and plant.hold_requests == 1
        return
    result = prepare_grid(bench, tmp_path, plant)
    assert result["entry"] == "split_obs3"
    assert calls == ["read", "enable", "jaw", "settle", "move", "move", "register"]
    halfway, goal = ga.read(tmp_path / "entry.json")["targets"]
    np.testing.assert_allclose(halfway, (q + goal)/2)
    np.testing.assert_array_equal(goal, setup.cfg["survey_seed"]["joint_rad"])
    ga.verify_start(setup.cfg, plant.p, plant.q, plant.w)


def test_joint_seed_with_inconsistent_tcp_reports_arrival_errors(bench):
    setup = bench[0]
    q = np.array(setup.cfg["survey_seed"]["joint_rad"])
    p = np.array(setup.cfg["survey_seed"]["tcp_pose"])
    p[0] += .003
    with pytest.raises(ValueError, match="位置差 3.000/2 mm.*姿态差.*最大关节差"):
        startup.plan(setup.cfg, (p, q, .010), setup.profile)


def test_unsafe_split_rejected_before_enable_or_narrowing(bench, tmp_path, monkeypatch):
    cfg = bench[0].cfg
    q = np.array([.292, .632, -.274, .203, -.333, .297])
    p = ga.PiperModel(cfg).fk(q)
    assert tool_xyz(p)[2] > startup.obs.TIP_CLEARANCE_M
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, initial=(p, q, .040))
    with pytest.raises(startup.obs.OutsideStartupSpace, match="扫过试管.*还差"):
        prepare_grid(bench, tmp_path, plant)
    assert calls == ["read"] and not plant.jaws
