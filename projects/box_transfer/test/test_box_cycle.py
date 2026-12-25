from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/"scripts"))
import box_cycle as cycle


@pytest.fixture
def box_station(monkeypatch):
    import record_real as station

    links = [
        dict(channel="can0", serial="002100445547570420303135"),
        dict(channel="can1", serial="002B002F4648571020303731"),
    ]
    for link in links:
        link.update(operstate="UP", state="ERROR-ACTIVE", bitrate=1_000_000)
    monkeypatch.setattr(station.can_binding, "inventory", lambda: links)
    monkeypatch.setattr(station, "verify_cameras", lambda selected: None)
    return links


def test_station_rejects_inactive_or_reassigned_box_adapter(box_station):
    task = cycle.load_task("place_on_table")
    verify = cycle.bind_box_station(task)
    assert task["can_port"] == "can1" and task["arm"] == "B"
    assert task["selected_cameras"]["wrist_d435_1"]["serial"] == "140122074456"
    verify(task)
    box_station[1] = dict(box_station[1], channel="can2")
    with pytest.raises(RuntimeError, match="绑定发生变化"):
        verify(task)
    box_station[1]["operstate"] = "DOWN"
    with pytest.raises(RuntimeError, match="激活 B"):
        cycle.bind_box_station(task)


def test_trial_drives_both_directions_and_fixed_grasp():
    p = cycle.Point("reference", (.24,.28,.115), (0.,0.,0.,1.))
    pts = {n:p for n in range(1,8)}
    pts.update({2:replace(p,xyz_m=(.22,0,0)), 3:replace(p,xyz_m=(.26,0,0)),
                4:replace(p,xyz_m=(0,.355,0)), 5:replace(p,xyz_m=(.242,.38,.14)),
                6:replace(p,xyz_m=(0,.29,0)), 7:replace(p,xyz_m=(.239,.272,.11))})
    trial = cycle.sample_trial(pts,70,.235,random.Random(45))
    far = cycle.sample_trial(pts,70,.235,random.Random(45), max_push=True)
    assert far["x_m"] == trial["x_m"]
    assert far["push_mm"] == pytest.approx(120.)
    fixed = cycle.sample_trial(pts,70,.235,random.Random(45), x_mm=230., push_mm=100.)
    assert fixed["x_m"] == .23 and fixed["push_mm"] == 100.
    for values in (dict(x_mm=270.), dict(push_mm=125.), dict(push_mm=float("nan"))):
        with pytest.raises(ValueError, match="超出示教范围"):
            cycle.sample_trial(pts,70,.235,random.Random(45), **values)
    assert trial == cycle.sample_trial(pts,70,.235,random.Random(45))
    source = dict(parameters=dict(x_offset_mm=trial["x_offset_mm"]), push_mm=trial["push_mm"])
    assert cycle.placed_trial(pts,70,.235,source) == trial
    with pytest.raises(ValueError, match="超出七点示教范围"):
        cycle.placed_trial(pts,70,.235,dict(source, push_mm=121.))
    trial["pickup_start_xy_mm"] = [240., 215.]
    assert .22 < trial["x_m"] < .26 and 70 < trial["push_mm"] < 120
    handover = replace(p,xyz_m=(.5,-.02,.22))
    poses = cycle.retrieval_points(pts,trial,p,SimpleNamespace(handover=handover))
    different = cycle.retrieval_points(pts, dict(far, pickup_start_xy_mm=trial["pickup_start_xy_mm"]),
                                       replace(p, xyz_m=(.26,.30,.12)), SimpleNamespace(handover=handover))
    assert poses["pickup_start"].xyz_m == (.24,.215,.22)
    assert poses["pickup_start"] == different["pickup_start"]
    assert poses["back_above"] != different["back_above"]
    for name in ("back_above", "back_contact", "push_out", "push_clear"):
        assert poses[name].xyz_m[0] == poses["grasp"].xyz_m[0] == trial["x_m"]
    np.testing.assert_allclose(poses["back_contact"].xyz_m,
        [trial["x_m"],.38+(trial["push_mm"]-70)/1000,.14])
    np.testing.assert_allclose(poses["push_out"].xyz_m,[trial["x_m"],.29,.14])
    assert poses["grasp"].xyz_m == (trial["x_m"],.272,.11)
    assert poses["grasp"].quat_xyzw == pts[7].quat_xyzw
    assert poses["handover"].xyz_m == handover.xyz_m
    raised = cycle.retrieval_points(pts, dict(trial, grasp_z_offset_mm=2.), p,
                                    SimpleNamespace(handover=handover))
    for name, pose in poses.items():
        if name in ("grasp_pre", "grasp"):
            np.testing.assert_allclose(np.subtract(raised[name].xyz_m, pose.xyz_m), [0, 0, .002])
            assert raised[name].quat_xyzw == pose.quat_xyzw
        else:
            assert raised[name] == pose
    for dz in (-1., float("nan")):
        with pytest.raises(ValueError, match="抓取高度"):
            cycle.retrieval_points(pts, dict(trial, grasp_z_offset_mm=dz), p, SimpleNamespace(handover=handover))
    corrected = cycle.retrieval_points(pts, dict(trial, push_out_y_offset_mm=10.), p,
                                       SimpleNamespace(handover=handover))
    for name in cycle.MOVES:
        if name in ("push_out", "push_clear"):
            np.testing.assert_allclose(np.subtract(corrected[name].xyz_m, poses[name].xyz_m), [0,.010,0])
        else:
            assert corrected[name] == poses[name]
    with pytest.raises(ValueError, match="偏移"):
        cycle.retrieval_points(pts, dict(trial, push_out_y_offset_mm=100.), p, SimpleNamespace(handover=handover))
    with pytest.raises(ValueError, match="X 顺序"):
        cycle.sample_trial(pts | {3:pts[2]},70,.235,random.Random(0))


@pytest.mark.parametrize("failed", [True, False])
def test_single_session_only_starts_pick_after_success(tmp_path, monkeypatch, failed):
    place_dir, pick_dir = tmp_path/"place", tmp_path/"pick"
    place_dir.mkdir()
    arm = SimpleNamespace(check_cancelled=lambda:None)
    events = []
    def place(a, *args):
        assert a is arm
        events.append("place")
        if failed:
            raise RuntimeError("camera")
        return ()
    monkeypatch.setattr(cycle.place,"execute",place)
    monkeypatch.setattr(cycle.place,"finish_placement",lambda d,t,r: r.update(outcome="success"))
    monkeypatch.setattr(cycle.pick,"placement_context",lambda d:(None,dict(placement=str(d)),None,None))
    def retrieve(a, directory, task, *args, setup_moves, notify=None):
        assert a is arm and task["source"]["placement"] == str(place_dir)
        assert task["cycle_id"] == "pair"
        assert task["source_box_recheck"] is False and "source_jitter_px" not in task
        assert setup_moves == ("front_above", "pickup_start")
        assert task["recording_start"] == "pickup_start_settled"
        events.append("pick")
    monkeypatch.setattr(cycle.pick,"capture_to_p5",retrieve)
    args = (arm,place_dir,pick_dir,dict(cycle_id="pair"),None,[],{"settle_jitter_px":2},{},{},{})
    if failed:
        with pytest.raises(RuntimeError):
            cycle.run_pair(*args)
        assert not pick_dir.exists() and events == ["place"]
    else:
        cycle.run_pair(*args)
        assert events == ["place","pick"]
        assert cycle.pick.read_json(pick_dir/"result.json")["fixture_return"] == "skipped"


def test_pick_only_skips_placement_and_ends_at_fixed_p5(tmp_path, monkeypatch, box_station):
    source, fixture, rows, vision, clearance = cycle.place.prepare_placement("right", 0., 80., False)
    source["output_dir"] = str(tmp_path/"place")
    start = cycle.Point("start", tuple(rows[-1][2:5]), tuple(rows[-1][5:9]))
    target = dict(placement=str(tmp_path/"source"))
    monkeypatch.setattr(cycle.pick, "placement_context", lambda directory: (source, target, start, rows[-1][9:15]))
    monkeypatch.setattr(cycle.place, "prepare_placement", lambda *args: (dict(source), fixture, rows, vision, clearance))
    monkeypatch.setattr(cycle.place, "execute", lambda *args: pytest.fail("unexpected placement"))
    monkeypatch.setattr(cycle, "piper_session", lambda _: nullcontext(SimpleNamespace()))
    monkeypatch.setattr(cycle.pick, "run_with_stop_button", lambda control, work: work())
    monkeypatch.setattr(cycle, "PROJECT", tmp_path)
    for name in ("config", "data"):
        (tmp_path/name).symlink_to(PROJECT/name, target_is_directory=True)
    monkeypatch.setattr(sys, "argv", ["cycle", "--pick-only", "source", "--execute"])

    def capture(arm, directory, task, jaw, fixture, paths, result, moves, *, setup_moves, notify=None):
        assert task["can_port"] == "can1"
        assert task["source"] == target and task["cycle_trial"]["push_mm"] == 80.
        assert task["source_box_recheck"] is True and task["source_jitter_px"] == vision["settle_jitter_px"]
        offset = task["cycle_teaching"]["points"]["6"]["y_offset_mm"]
        assert task["cycle_trial"]["push_out_y_offset_mm"] == offset
        taught, _ = cycle.point_record(task["cycle_teaching"], 6)
        assert paths["push_out"][-1][3] == pytest.approx(taught.xyz_m[1] + offset/1000)
        grasp, _ = cycle.point_record(task["cycle_teaching"], 7)
        assert task["cycle_trial"]["grasp_z_offset_mm"] == 2.
        for name in ("grasp_pre", "grasp"):
            assert paths[name][-1][4] == pytest.approx(grasp.xyz_m[2] + .002)
        assert 0 < sum(task["cycle_trial"]["reverse_approach_s"].values()) < 25
        assert tuple(paths) == setup_moves + moves == cycle.MOVES
        assert moves[0] == "back_above"
        assert set(task["cycle_trial"]["pickup_stage_s"]) == set(moves)
        assert set(task["cycle_trial"]["pickup_setup_s"]) == set(setup_moves)
        np.testing.assert_allclose(paths["pickup_start"][-1][2:15], paths["back_above"][0][2:15], atol=1e-8)
        np.testing.assert_allclose(paths["back_above"][0][2:5], [.275,.25,fixture.handover.xyz_m[2]])
        assert moves[-1] == "handover"
        np.testing.assert_allclose(paths["handover"][-1][2:5], fixture.handover.xyz_m)
        result["recording"] = "complete"
    monkeypatch.setattr(cycle.pick, "capture_to_p5", capture)
    cycle.main()
    assert not (tmp_path/"place").exists()
    result, = (tmp_path/"datasets/pick_from_table").glob("*/result.json")
    assert cycle.pick.read_json(result) == dict(outcome="success", recording="complete", fixture_return="skipped")


def test_joint_margin_uses_closest_bound_across_stages():
    limits = {"joint1": (-1., 1.), "joint2": (-2., 0.)}
    rows = [[name, *([0.] * 8), a, b] for name, a, b in (("lift", .9, -.5), ("handover", 0., -1.99))]
    result = cycle.joint_margin(iter(rows), limits)
    assert result["stage"] == "handover" and result["joint"] == "joint2"
    assert result["margin_deg"] == pytest.approx(np.degrees(.01))


def test_reverse_timing_matches_placement_and_slows_at_contact():
    from tube_box_transfer.motion import table_timing as timing
    from scipy.spatial.transform import Rotation

    phase = np.linspace(0., 1., 101)
    travel = phase**3 * (10 - 15*phase + 6*phase**2)
    rot = Rotation.identity(len(phase))
    xyz = travel[:, None] * np.array([0., 0., .070])
    distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    for name in ("front_above", "pickup_start", "grasp_above", "lift"):
        clock, ramp = timing.waypoint_clock(name, phase, xyz, rot)
        assert ramp == timing.CARRY_RAMP_S
        np.testing.assert_allclose(distance / np.diff(clock), timing.CARRY_CRUISE_M_S)

    clock, ramp = timing.waypoint_clock("back_contact", phase, xyz, rot)
    speeds = distance / np.diff(clock)
    assert ramp > 0 and speeds.max() == pytest.approx(timing.STAGE_SPEED_M_S["approach_face"])
    final = xyz[-1, 2] - xyz[1:, 2] <= .016
    np.testing.assert_allclose(speeds[final], .0075)
    for name, reference in (("push_out", "push"), ("push_clear", "clear"), ("grasp_pre", "carry"),
                            ("grasp", "back_contact"), ("handover_approach", "carry"), ("handover", "carry")):
        clock, ramp = timing.waypoint_clock(name, phase, xyz, rot)
        expected, expected_ramp = timing.waypoint_clock(reference, phase, xyz, rot)
        np.testing.assert_allclose(clock, expected)
        assert ramp == expected_ramp and ramp > 0


def test_crossing_brakes_before_high_point_and_budgets_wrist_motion():
    from tube_box_transfer.motion import table_timing as timing
    from scipy.spatial.transform import Rotation

    phase = np.linspace(0., 1., 201)
    xyz = phase[:, None] * np.array([0., .2, 0.])
    rot = Rotation.identity(len(phase))
    joints = np.zeros((len(phase), 6))
    clock, ramp = timing.waypoint_clock("back_above", phase, xyz, rot, joints=joints)
    speeds = np.diff(xyz[:, 1]) / np.diff(clock)
    assert ramp == 2.
    np.testing.assert_allclose(speeds[:109], .024)
    assert np.all(np.diff(speeds) <= 1e-10)
    np.testing.assert_allclose(speeds[-30:], .012)
    turning = Rotation.from_euler("x", phase * 90, degrees=True)
    clock, _ = timing.waypoint_clock("back_above", phase, xyz * .1, turning, joints=joints)
    assert clock[-1] == pytest.approx(9.)
    joints[:, 3] = np.deg2rad(phase * 140)
    clock, _ = timing.waypoint_clock("back_above", phase, xyz * .1, turning, joints=joints)
    assert clock[-1] == pytest.approx(10.)
    with pytest.raises(ValueError, match="六轴"):
        timing.waypoint_clock("back_above", phase, xyz, rot)


def test_taught_pose_persists_once_without_motion(tmp_path, monkeypatch, box_station):
    config = cycle.pick.read_json(cycle.CONFIG)
    config["points"]["2"]["record"] = None
    path = tmp_path/"box_cycle.json"
    cycle.place.save(path, config)
    pose = cycle.Point("measured",(.24,.28,.115),(0.,0.,0.,1.))
    stamp = SimpleNamespace(timestamp=1.,msg=[0.]*6)
    arm = SimpleNamespace(wait_for_feedback=lambda _:None, observed=lambda:pose, gripper_width_mm=lambda:52.,
                          joints=stamp, pose=stamp, grip=stamp)
    monkeypatch.setattr(cycle,"CONFIG",path)
    monkeypatch.setattr(cycle,"PROJECT",tmp_path)
    monkeypatch.setattr(cycle,"piper_session",lambda _:nullcontext(arm))
    cycle.teach(2)
    cfg = cycle.pick.read_json(path)
    saved,record = cycle.point_record(cfg,2)
    assert tuple(saved.xyz_m) == pose.xyz_m and record["feedback"][0]["gripper_width_mm"] == 52
    with pytest.raises(ValueError,match="已有示教"):
        cycle.teach(2)
    cycle.teach(6, reteach=True)
    assert cycle.pick.read_json(path)["points"]["6"]["y_offset_mm"] == 0.
    cycle.teach(7, reteach=True)
    assert cycle.pick.read_json(path)["points"]["7"]["z_offset_mm"] == 0.


@pytest.fixture
def p5_station(monkeypatch, box_station):
    from unittest.mock import Mock
    from tube_box_transfer.hardware.piper_can import PiperCanArm

    task = cycle.load_task("place_on_table")
    point = cycle.pick.plan_pick(PROJECT/task["trajectory"]).handover
    target = ("handover", 1., *point.xyz_m, *point.quat_xyzw, *([0.] * 6), None)
    config = cycle.pick.read_json(cycle.CONFIG)
    jaw = dict(open_width_mm=config["open_width_mm"], holding_check="operator")
    handover = cycle.P5Handover(target, jaw, box_station[1].copy())
    robot, gripper = Mock(), Mock()
    arm = PiperCanArm(robot, gripper)
    robot.get_joints_enable_status_list.return_value = [True]*6
    flags = SimpleNamespace(driver_error_status=False, driver_overcurrent=False, voltage_too_low=False,
                            driver_overheating=False, motor_overheating=False, driver_enable_status=True)
    status = SimpleNamespace(ctrl_mode=1, teach_status=0, motion_status=0, arm_status=0, err_code=0)
    arm.status = SimpleNamespace(msg=status, timestamp=cycle.time.time())
    arm.grip = SimpleNamespace(msg=SimpleNamespace(value=.0525, foc_status=flags), timestamp=cycle.time.time()-.3)
    arm.joints = SimpleNamespace(msg=[0.]*6)
    arm.observed = Mock(return_value=point)
    arm.wait_for_feedback = Mock()
    arm.joints_still = Mock(return_value=True)
    def poll():
        arm.grip.timestamp += .09
        if gripper.move_gripper_m.called:
            arm.grip.msg.value = .09
    arm.poll = poll
    def session(channel):
        assert channel == "can1"
        return nullcontext(arm)
    monkeypatch.setattr(cycle, "piper_session", session)
    monkeypatch.setattr("record_real.verify_cameras", lambda *a: pytest.fail("release accessed cameras"))
    return handover, arm


@pytest.mark.parametrize("width_mm", [50., 51.4, 52.4, 52.5, 60.])
def test_release_p5_only_opens_once_no_arm_motion(p5_station, width_mm):
    handover, arm = p5_station
    arm.grip.msg.value = width_mm / 1000
    cycle.release_at_p5(handover, cycle.pick.ExpertStop())
    assert arm.gripper_width_mm() == pytest.approx(90.)
    arm.grip.timestamp = cycle.time.time()-.3
    cycle.release_at_p5(handover, cycle.pick.ExpertStop())
    arm.gripper.move_gripper_m.assert_called_once_with(value=.09, force=1.)
    arm.gripper.reset_gripper.assert_not_called()
    assert all(call[0] == 'get_joints_enable_status_list' for call in arm.robot.method_calls)


@pytest.mark.parametrize("problem", ["can", "teach", "motion", "pose", "joint", "disabled", "fault", "stop"])
def test_no_release_without_verified_p5(p5_station, problem):
    handover, arm = p5_station
    control = cycle.pick.ExpertStop()
    if problem == "can":
        handover.transport["serial"] = "A"
    elif problem == "teach":
        arm.arm_status.teach_status = 1
    elif problem == "motion":
        arm.joints_still.return_value = False
    elif problem == "pose":
        arm.observed.return_value = replace(arm.observed(), xyz_m=(0., 0., 0.))
    elif problem == "joint":
        arm.joints.msg[0] += .03
    elif problem == "disabled":
        arm.gripper_status.driver_enable_status = False
    elif problem == "fault":
        arm.arm_status.err_code = 1
    else:
        control.request()
    with pytest.raises((ValueError, RuntimeError)):
        cycle.release_at_p5(handover, control)
    assert not arm.gripper.method_calls
    arm.robot.move_j.assert_not_called()


@pytest.mark.parametrize("startup", [False, True])
def test_can_takeover_then_direct_p0_after_manual_retry(p5_station, monkeypatch, startup):
    handover, arm = p5_station
    arm.arm_status.ctrl_mode = arm.arm_status.teach_status = 2
    q = [cycle.math.radians(deg) for deg in (2.856, -.481, 1.322, 34.772, .748, -16.690)]
    arm.joints.msg = q
    arm.observed.return_value = replace(arm.observed(), xyz_m=(.196, .008, .077))
    with pytest.raises(ValueError, match="CAN 控制未就绪"):
        handover.check_pose(arm)
    def switch():
        arm.arm_status.ctrl_mode = 1
    arm.poll = switch
    monkeypatch.setattr(cycle.place, "home_parked_arm", lambda *_:pytest.fail("unwanted home"))
    if startup:
        assert "CAN 已就绪" in cycle.prepare_panel_can(cycle.pick.ExpertStop())
        arm.robot.move_j.assert_called_once_with(q)
        assert not arm.gripper.method_calls
    fixture = cycle.pick.plan_pick(PROJECT/cycle.load_task("place_on_table")["trajectory"], side="left")
    result = cycle.prepare_cycle_start(arm, "can1", fixture, .205, .078, print)
    assert result == dict(via_zero=False, p0_start_rad=q)
    arm.robot.move_j.assert_called_once_with(q)
    arm.gripper.move_gripper_m.assert_not_called()


def test_panel_does_not_enable_disabled_motors(p5_station):
    _, arm = p5_station
    arm.robot.get_joints_enable_status_list.return_value = [False]*6
    assert "未全部使能" in cycle.prepare_panel_can(cycle.pick.ExpertStop())
    arm.robot.enable.assert_not_called()
    arm.robot.move_j.assert_not_called()


@pytest.mark.parametrize("case", ["teaching", "fault", "moving", "stale"])
def test_no_can_takeover_on_invalid_feedback(p5_station, case):
    _, arm = p5_station
    arm.arm_status.ctrl_mode = arm.arm_status.teach_status = 2
    arm.joints.msg = [.2] * 6
    if case == "teaching":
        arm.arm_status.teach_status = 1
    elif case == "fault":
        arm.arm_status.err_code = 1
    elif case == "moving":
        arm.joints_still.return_value = False
    elif case == "stale":
        arm.status.timestamp -= 1.
    with pytest.raises(ValueError):
        cycle.prepare_panel_can(cycle.pick.ExpertStop())
    arm.robot.enable.assert_not_called()
    arm.robot.move_j.assert_not_called()
