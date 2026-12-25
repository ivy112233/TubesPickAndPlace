import csv
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import expert_table as expert
from tube_box_transfer.hardware.expert_recording import ExpertRecording
from tube_box_transfer.placement_vision import SettledBox, TransferredBox

VISION = json.loads((PROJECT / "config/expert_table.json").read_text())


def scene(*, source=True, target=None, extra=False):
    f = np.full((240, 320, 3), 110, np.uint8)
    def red(x, y):
        f[y:y+38, x:x+42] = (10, 12, 190)
    red(32, 12)  # A second red box already on the table.
    if source:
        red(210, 3)
    if target:
        red(*target)
    if extra:
        red(55, 170)
    return f


def test_moved_box_identity_and_ambiguous_scene():
    initial = scene()
    detector = TransferredBox(initial, VISION)
    detector.observe_handover(scene(source=False))
    assert detector.locate(initial) is None
    assert detector.locate(scene(source=True, target=(68, 96))) is None
    assert detector.locate(scene(source=False, target=(68, 96), extra=True)) is None
    assert detector.locate(scene(source=False, target=(68, 96))) == ("red", (68, 96, 110, 134))


@pytest.mark.parametrize("visible", [True, False])
def test_cycle_marks_first_new_frame_without_settle_window(monkeypatch, visible):
    detector = TransferredBox(scene(), VISION, "red")
    stages = []
    rec = SimpleNamespace(stage=stages.append, latest={"global_d455": (9, 100, scene())})
    frames = iter([(10, 200, scene(source=False, target=(68, 96) if visible else None))])
    rec.check = lambda: rec.latest.update(global_d455=next(frames))
    monkeypatch.setattr(expert, "settle", lambda *_: pytest.fail("paired run waited for settling"))
    args = (SimpleNamespace(arm=None), rec, [], detector, VISION)
    if visible:
        assert expert.record_placement(*args, paired=True) == (10, "red", (68, 96, 110, 134))
    else:
        with pytest.raises(ValueError, match="未能唯一定位"):
            expert.record_placement(*args, paired=True)
    assert stages == ["mark_after_clear"]


def test_settle_requires_continuous_unique_stationary_box():
    window = SettledBox(1., 2)
    for i in range(30):
        assert not window.update(i/30, ("red", (i, 10, i+40, 50)))
    item = ("red", (50, 10, 90, 50))
    for i in range(20):
        assert not window.update(1+i/30, item)
    assert not window.update(2, None)
    for i in range(30):
        assert not window.update(3+i/30, item)
    assert window.update(4, item)
    assert not window.update(5, item)


@pytest.mark.parametrize("fail", [False, True])
def test_recording_lifecycle_starts_before_command_and_marks_exact_real_frame(tmp_path, monkeypatch, fail):
    import time
    from tube_box_transfer.hardware import expert_recording as rec
    stamp = lambda: SimpleNamespace(timestamp=time.time(), msg=[0.]*6)
    grip = SimpleNamespace(value=.05, force=1., foc_status=SimpleNamespace(**dict.fromkeys(rec.FLAGS, False)))
    class SDK:
        def get_flange_pose(self): return stamp()
        def get_joint_angles(self): return stamp()
        def get_arm_status(self): return stamp()
        def get_gripper_status(self): return SimpleNamespace(timestamp=time.time(), msg=grip)
    sdk = SDK()
    arm = SimpleNamespace(check_cancelled=lambda: None, robot=sdk, gripper=sdk, joints=stamp(), gripper_width_mm=lambda: 50.)
    task = dict(task="place_on_table", collection_trial={"supplement": 1}, selected_cameras={c: {"serial": c} for c in
                ("global_d455", "wrist_d435_1")}, rgb_profile="320x240x30")
    (tmp_path/"episode.json").write_text(json.dumps(task))
    state = dict(clear=False)
    class Frame:
        def get_color_frame(self): return self
        def get_frame_timestamp_domain(self): return "system"
        def get_timestamp(self): return time.time()*1000
        def get_frame_number(self): return 1
        def get_data(self):
            return scene(source=False, target=(68, 96)) if state["clear"] else scene()
    class Pipeline:
        def start(self, cfg): pass
        def stop(self): pass
        def wait_for_frames(self, timeout):
            time.sleep(1/30)
            return Frame()
    rs = SimpleNamespace(config=lambda: SimpleNamespace(enable_device=lambda *_: None,
                         enable_stream=lambda *_: None), pipeline=Pipeline, stream=SimpleNamespace(color=1),
                         format=SimpleNamespace(bgr8=1), timestamp_domain=SimpleNamespace(
                         system_time="system", global_time="global"))
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    def run():
        with ExpertRecording(tmp_path, task, arm) as r:
            first, _, f = r.latest["global_d455"]
            det = TransferredBox(f, VISION)
            arm.before_command()
            t = time.time_ns()
            arm.on_action(t, [0.]*6, None)
            arm.on_action(t+1, None, .09)
            r.stage("clear")
            if fail:
                raise RuntimeError("motion failure")
            state["clear"] = True
            final, (_, bbox) = expert.settle(r, det, VISION)
            r.completed = True
        return expert.mark(tmp_path, final, bbox, method="fixture_to_table_color_change", initial_index=first)
    if fail:
        with pytest.raises(RuntimeError, match="motion failure"):
            run()
        assert not (tmp_path/"placement_mark").exists()
    else:
        result = json.loads((run()/"bbox.json").read_text())
        with (tmp_path/"global_d455.frames.csv").open() as f:
            indices = list(csv.DictReader(f))
        marked = cv2.VideoCapture(str(tmp_path / "placement_mark" / result["marked_video"]))
        checked = 0
        while True:
            ok, frame = marked.read()
            if not ok:
                break
            b, g, r = map(int, frame[96, 80])
            assert g > max(b, r) + 90
            checked += 1
        marked.release()
        assert checked == len(indices)
        row = indices[result["frame_index"]]
        assert row["is_fill"] == "0" and int(row["source_stamp_ns"]) == result["source_stamp_ns"]
        assert result["bbox_xyxy_px"] == [68, 96, 110, 134]
        assert result["initial_frame_index"] < result["frame_index"]
        with (tmp_path/"action.csv").open() as f:
            actions = list(csv.DictReader(f))
        assert int(indices[result["initial_frame_index"]]["source_stamp_ns"]) < int(actions[0]["source_stamp_ns"])
        assert [(a["sent_joints"], a["sent_gripper"]) for a in actions] == [("1","0"), ("0","1")]
    capture = json.loads((tmp_path/"capture.json").read_text())
    assert capture["complete"] == (not fail)
    assert capture["samples"]["action"] == 2
    assert arm.on_action is None and arm.before_command is None


@pytest.mark.parametrize("case", ["still", "rebound", "timeout", "fault", "cancel"])
def test_release_settle_wait(monkeypatch, case):
    from unittest.mock import Mock
    from tube_box_transfer.skills import fixture_pick

    now = [0.]
    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda dt: now.__setitem__(0, now[0]+dt))
    monkeypatch.setattr(fixture_pick, "time", clock)
    arm, record = Mock(), Mock()
    arm.motion_block.return_value = "CAN 控制未就绪" if case == "fault" else ""
    arm.observed.return_value.xyz_m = (.314, .291, .113)
    arm.gripper_width_mm.return_value = 90.
    arm.joints_still.side_effect = lambda: case == "still" or (case == "rebound" and now[0] >= .15)
    arm.ready_for_next.return_value = True
    pick = fixture_pick.FixturePickup(arm, None)
    monkeypatch.setattr(pick, "check_gripper", Mock())
    if case == "cancel":
        record.check.side_effect = RuntimeError("停止")
    if case in ("fault", "cancel"):
        with pytest.raises(ValueError if case == "fault" else RuntimeError, match="CAN|停止"):
            expert.wait_for_release_settle(pick, record)
        assert now[0] == 0
    elif case == "timeout":
        with pytest.raises(TimeoutError, match="松爪后等待六轴停稳"):
            expert.wait_for_release_settle(pick, record)
        assert now[0] == pytest.approx(3., abs=.011)
    else:
        expert.wait_for_release_settle(pick, record)
        assert now[0] == pytest.approx(.15 if case == "rebound" else 0.)
    arm.send_joints.assert_not_called()


def test_expert_runs_pick_through_measured_push_and_retreat(monkeypatch, capsys, tmp_path):
    from scipy.spatial.transform import Rotation
    from tube_box_transfer.motion.fixture_kinematics import TCP_OFFSET, fixture_ik, offset_pose
    from tube_box_transfer.motion.teaching import Point, load_points
    from tube_box_transfer.skills import fixture_pick
    from pick_from_fixture import DEFAULT_RECORD
    pickup = expert.plan_pick(DEFAULT_RECORD)
    geometry = expert.measured_geometry(VISION)
    rows = expert.plan(0, 70, geometry["contact_dy_mm"], geometry["contact_dz_mm"],
                       release_y_offset_mm=geometry["release_y_offset_mm"],
                       release_z_offset_mm=geometry["release_z_offset_mm"], pickup=pickup)
    solver = fixture_ik(fixture_pick.offline_joint_limits())
    now = [0.]
    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0]+seconds))
    monkeypatch.setattr(expert, "time", clock)
    monkeypatch.setattr(fixture_pick, "time", clock)
    stages, reached, stage_widths = [], {}, {}
    carry_samples = []
    post_release_samples = {"retreat_open": [], "square": [], "push": [], "clear": []}
    class IdealArm:
        before_command = None
        target = None
        def __init__(self):
            self.joints = SimpleNamespace(msg=pickup.overhead_joints_rad)
            self.width = 90
            self.arm_status = SimpleNamespace(motion_status=0)
            self.gripper_status = SimpleNamespace(driver_enable_status=True, driver_error_status=False,
                    driver_overcurrent=False, voltage_too_low=False, driver_overheating=False, motor_overheating=False)
            self.robot = SimpleNamespace(set_speed_percent=lambda _: None)
        def poll(self): pass
        def motion_block(self): return ""
        def wait_for_feedback(self, channel): assert channel == "can0"
        def ensure_can_control(self): pass
        def ready_for_next(self): return True
        def joints_still(self):
            if stages and stages[-1] == "retreat_open":
                return now[0] >= self.release_time + .15
            return True
        def check_cancelled(self): pass
        def write_command(self, method, *args): return method(*args)
        def check_motion(self): pass
        def gripper_width_mm(self): return self.width
        def set_gripper_width(self, value):
            self.width = value
            if stages and stages[-1] == "open":
                self.release_time = now[0]
        def feedback(self): return dict(joint_names=solver.config["arm"].get("names",
                [f"joint{i}" for i in range(1,7)]), positions=self.joints.msg, pose_stamp_s=now[0])
        def command_joints(self, pt, q): self.send_joints(q)
        def send_joints(self, q):
            self.joints.msg = q
            if stages and stages[-1] == "carry":
                carry_samples.append((now[0], self.observed().xyz_m))
            elif stages and stages[-1] in post_release_samples:
                post_release_samples[stages[-1]].append((now[0], self.observed()))
        def observed(self):
            p = offset_pose(solver.fk(self.joints.msg), TCP_OFFSET[2])
            return Point("measured", tuple(p[:3]), tuple(Rotation.from_euler("xyz", p[3:]).as_quat()))
        def follow_linear(self, pt, check):
            check()
            self.send_joints(fixture_pick.solve_waypoint(solver, pt, self.joints.msg))
    arm = IdealArm()
    def stage(name):
        if stages:
            reached[stages[-1]] = np.asarray(arm.observed().xyz_m)
            stage_widths[stages[-1]] = arm.width
        stages.append(name)
    rec = SimpleNamespace(latest={"global_d455": (42, 100, scene(source=False))}, stage=stage,
                          frames={"global_d455": {"new": 43}, "wrist_d435_1": {"new": 41}}, check=lambda: None)
    @contextmanager
    def recording(directory, task, arm, *, gripper_target_mm):
        np.testing.assert_allclose(arm.observed().xyz_m, pickup.handover.xyz_m, atol=.0005)
        assert arm.joints_still() and arm.width == gripper_target_mm == 50
        yield rec
    monkeypatch.setattr(expert, "ExpertRecording", recording)
    monkeypatch.setattr(expert, "fixture_reference", lambda task, check: scene())
    monkeypatch.setattr(expert, "settle", lambda *_: (580, ("red", (80,90,122,128))))
    assert expert.execute(arm, tmp_path, {"can_port": "can0"}, pickup, rows, VISION)[:3] == (42, 580, "red")
    assert post_release_samples["retreat_open"][0][0] >= arm.release_time + .15
    assert stages == ["P5_settled", "carry",
                      "open", "retreat_open", "close", "square", "open_for_push", "approach_face", "touch",
                      "push", "clear", "wait_for_box_to_settle"]
    release, = load_points(expert.RELEASE_RECORD)
    np.testing.assert_allclose(reached["open"], np.array(release.xyz_m) + [0, .010, -.004], atol=.0005)
    assert reached["square"][2] == pytest.approx(release.xyz_m[2], abs=.0005)
    contact, = load_points(PROJECT / geometry["contact_record"])
    for name in ("approach_face", "touch", "push", "clear"):
        assert reached[name][2] == pytest.approx(contact.xyz_m[2] + .005, abs=.0005)
    assert reached["touch"][1] == pytest.approx(contact.xyz_m[1], abs=.0005)
    np.testing.assert_allclose(reached["push"]-reached["touch"], [0,.070,0], atol=.0005)
    np.testing.assert_allclose(reached["clear"]-reached["push"], [0,-.045,0], atol=.0005)
    assert stage_widths["square"] == 0
    assert all(stage_widths[s] == 40 for s in ("open_for_push", "approach_face", "touch", "push", "clear"))
    times, positions = zip(*carry_samples)
    np.testing.assert_allclose(np.diff(times), 1 / expert.PLACEMENT_RATE_HZ, atol=1e-8)
    ds = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    remaining = np.cumsum(ds[::-1])[::-1]
    speed = ds / np.diff(times)
    timing = expert.carry_summary(rows)
    assert times[-1] - times[0] == pytest.approx(timing["nominal_s"], abs=.05)
    # One timing step and local joint interpolation introduce small sampling error.
    assert np.max(speed) == pytest.approx(timing["cruise_mm_s"] / 1000, rel=.01)
    assert np.max(speed[remaining <= .020]) == pytest.approx(timing["final_mm_s"] / 1000, rel=.01)
    assert speed[0] < speed[10] and speed[-1] < speed[-10]
    post_release = expert.post_release_summary(rows)
    for name, samples in post_release_samples.items():
        times, poses = zip(*samples)
        xyz = np.array([pose.xyz_m for pose in poses])
        assert times[-1] - times[0] == pytest.approx(post_release[name]["nominal_s"], abs=.03)
        if name != "square":
            np.testing.assert_allclose(xyz[:, 0], release.xyz_m[0], atol=.0005)
            step = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * 1000
            peak = {"retreat_open": 22., "push": 30., "clear": 28.}[name]
        else:
            np.testing.assert_array_less(np.linalg.norm(xyz - reached["close"], axis=1), .0005)
            rotation = Rotation.from_quat([pose.quat_xyzw for pose in poses])
            step = np.degrees((rotation[:-1].inv() * rotation[1:]).magnitude())
            peak = 32.
        rate = step / np.diff(times)
        assert max(rate) == pytest.approx(peak, rel=.01)
        assert rate[0] < rate[len(rate)//2] and rate[-1] < rate[len(rate)//2]
    assert rec.completed
    output = capsys.readouterr().out
    assert output.count("录制中 · carry") > 1
    assert "global_d455=43, wrist_d435_1=41" in output


@pytest.mark.parametrize("fail_at", [None, "execute", "home"])
def test_only_home_after_complete_placement(tmp_path, monkeypatch, fail_at):
    from tube_box_transfer.hardware.expert_stop import ExpertStopped
    calls = []
    result = {"outcome": "interrupted"}
    task = {"parameters": {"table_z_mm": 78}, "collection_trial": {"color": "red"}}

    def execute(*args):
        calls.append("execute")
        if fail_at == "execute":
            raise ExpertStopped()
        return 0, 30, "red", (1, 2, 3, 4), {}

    def finish(*args):
        calls.append("mark")
        result.update(outcome="success", box_color="red")

    def home(*args):
        calls.append("home")
        assert json.loads((tmp_path/"result.json").read_text())["outcome"] == "success"
        if fail_at == "home":
            raise ExpertStopped()
        return [0.] * 6

    monkeypatch.setattr(expert, "execute", execute)
    monkeypatch.setattr(expert, "finish_placement", finish)
    monkeypatch.setattr(expert, "return_home", home)
    args = (None, tmp_path, task, result, None, [], {}, [])
    if fail_at:
        with pytest.raises(ExpertStopped):
            expert.run_placement_only(*args)
    else:
        expert.run_placement_only(*args)
    if fail_at == "execute":
        assert calls == ["execute"] and "home" not in result
    else:
        assert calls == ["execute", "mark", "home"]
        assert result["home"]["status"] == ("stopped" if fail_at else "complete")


def test_collection_plan_balances_colors_weights_and_table_positions():
    from collections import Counter
    trials = json.loads((PROJECT / "config/placement_50.json").read_text())
    assert [t["trial"] for t in trials] == list(range(1, 51))
    combos = Counter((t["color"], t["weight_tier"]) for t in trials)
    assert len(combos) == 9 and set(combos.values()) == {5, 6}
    cells = Counter()
    for trial in trials:
        x = int(5*(trial["x_mm"]-200)/(411.2482556-200))
        depth = int(5*(trial["push_mm"]-70)/(222.9574111-70))
        assert 0 <= x < 5 and 0 <= depth < 5
        cells[x, depth] += 1
    assert len(cells) == 25 and set(cells.values()) == {2}


def test_return_home_drives_six_axes_and_waits_for_measured_zero(monkeypatch):
    from unittest.mock import Mock
    arm = Mock()
    arm.joints.msg = [.2, -.1, .15, 0., .1, -.05]
    arm.motion_block.return_value = ""
    arm.gripper_width_mm.return_value = 40.
    arm.joints_still.return_value = True
    targets = []

    def follow_joint_target(target):
        targets.append(list(target))
        arm.joints.msg = list(target)

    arm.send_joints.side_effect = follow_joint_target
    monkeypatch.setattr(expert, "follow", lambda *args: None)
    monkeypatch.setattr(expert, "check_home_sweep", lambda *args, **kwargs: None)
    monkeypatch.setattr(expert.time, "sleep", lambda _: None)
    retreat = [["home_retreat", 1, .3, .205, .119]]
    measured = expert.return_home(arm, None, retreat, .078)
    arm.write_command.assert_called_once_with(arm.robot.set_speed_percent, 10)
    assert len(targets) > 1 and max(map(abs, measured)) == 0
    assert all(b[0] <= a[0] for a, b in zip(targets, targets[1:]))
    arm.joints_still.assert_called()
    arm.set_gripper_width.assert_not_called()


def test_numbered_trial_uses_table_reference_for_partly_hidden_source():
    # The lid in the fixture is occluded to 26 px, while it spans 42 px on the table.
    initial = scene()
    initial[:42, 236:260] = 110
    detector = TransferredBox(initial, VISION, expected_color="red")
    assert len(detector.fixture_boxes) == 1
    detector.observe_handover(scene(source=False))
    before = scene(source=False, target=(70, 90))
    final = scene(source=False, target=(60, 98))
    assert detector.locate(final) is None
    assert detector.observe_before_push(scene(source=True, target=(70,90))) is None
    assert detector.observe_before_push(before) == ("red", (70, 90, 112, 128))
    assert detector.locate(final) == ("red", (60, 98, 102, 136))
    assert detector.locate(scene(source=False, target=(60,98), extra=True)) is None
    assert detector.locate(scene(source=False)) is None


@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("offset_mm,expect_motion", [(0., True), (15., False)])
def test_recovery_confirms_before_motion_and_requires_recorded_pose(tmp_path, monkeypatch, offset_mm, expect_motion, parked):
    from unittest.mock import Mock
    from tube_box_transfer import expert_stop_window
    q = [.3]*6
    task = {"can_port": "can0", "task": "place_on_table", "push_mm": 75,
            "parameters": {"side": "right", "x_offset_mm": 0, "table_z_mm": 78}}
    expert.save(tmp_path/"episode.json", task)
    expert.save(tmp_path/"result.json", {"hold": {"confirmed": True, "feedback_rad": q}})
    (tmp_path/"stages.csv").write_text("stage\nclear\nwait_for_box_to_settle\n")
    retreat = [["home_retreat", 0, .2, .263, .123, 0., 0., 0., 1., *q, 40.]]
    monkeypatch.setattr(expert, "prepare_run", lambda *args: (task, None, None, None, retreat))
    arm = Mock()
    arm.joints.msg = q
    arm.controller_fault.return_value = ""
    def require_can():
        arm.ensure_can_control.assert_called_once()
    arm.check_motion.side_effect = require_can
    arm.joints_still.return_value = True
    arm.gripper_width_mm.return_value = 40.
    arm.observed.return_value = SimpleNamespace(xyz_m=(.2+offset_mm/1000,.263,.123),
                                                quat_xyzw=(0.,0.,0.,1.))
    @contextmanager
    def session(_):
        yield arm
    parked_deg = np.degrees(np.array(q) + offset_mm / 100) if parked else None
    home = Mock()
    direct_home = Mock()
    sweep = Mock()
    monkeypatch.setattr(expert, "home_joints", direct_home)
    monkeypatch.setattr(expert, "check_home_sweep", sweep)
    monkeypatch.setattr(expert, "return_home", home)
    monkeypatch.setattr(expert, "piper_session", session)
    def confirm(control, run, *, confirm_label):
        home.assert_not_called()
        direct_home.assert_not_called()
        arm.ensure_can_control.assert_not_called()
        assert "仅恢复回零" in confirm_label
        run()
    monkeypatch.setattr(expert_stop_window, "run_with_stop_button", confirm)
    if expect_motion:
        expert.recover_after_clear(tmp_path, parked_deg)
        if parked:
            home.assert_not_called()
            direct_home.assert_called_once()
            assert direct_home.call_args.kwargs == {"stay_outside": True}
            assert all(c.kwargs == {"stay_outside": True} for c in sweep.call_args_list)
        else:
            home.assert_called_once()
            direct_home.assert_not_called()
    else:
        with pytest.raises(ValueError, match="停放位" if parked else "撤手位不符"):
            expert.recover_after_clear(tmp_path, parked_deg)
        home.assert_not_called()
        direct_home.assert_not_called()
        arm.ensure_can_control.assert_not_called()


@pytest.mark.parametrize("blocked", [True, False])
def test_manual_home_checks_measured_sweep_before_handoff(monkeypatch, blocked):
    from unittest.mock import Mock
    from tube_box_transfer.hardware.expert_stop import ExpertStop

    arm = Mock()
    arm.joints.msg = [-.07, -.04, .04, .51, -1.15, -1.65]
    arm.arm_status.teach_status = 2
    arm.joints_still.return_value = True
    arm.controller_fault.return_value = ""
    arm.gripper_width_mm.return_value = 66.6

    @contextmanager
    def session(_):
        yield arm

    sweep = Mock(side_effect=ValueError("桌面净空") if blocked else None)
    home = Mock()
    monkeypatch.setattr(expert, "piper_session", session)
    monkeypatch.setattr(expert, "check_home_sweep", sweep)
    monkeypatch.setattr(expert, "home_joints", home)
    args = (ExpertStop(), "can0", .205, .078)
    if blocked:
        with pytest.raises(ValueError, match="净空"):
            expert.home_from_parked(*args)
        arm.ensure_can_control.assert_not_called()
        home.assert_not_called()
    else:
        expert.home_from_parked(*args)
        arm.ensure_can_control.assert_called_once()
        home.assert_called_once()
    assert sweep.call_args.args[1] == pytest.approx(.0666)
    assert sweep.call_args.kwargs == {"stay_outside": True}
    arm.set_gripper_width.assert_not_called()


@pytest.mark.parametrize("number, expected_push_width", [(1, 34.5), (2, 40.)])
def test_supplement_starts_biased_and_records_real_recovery(tmp_path, monkeypatch, number, expected_push_width):
    from unittest.mock import Mock
    trials = json.loads((PROJECT / "config/placement_supplement_12.json").read_text())
    trial = trials[number - 1]
    taught, = expert.load_points(expert.RELEASE_RECORD)
    task, _, rows, _, _ = expert.prepare_run("right", trial, trial["x_mm"] - 1000 * taught.xyz_m[0],
                                             trial["push_mm"], None, False)
    assert Path(task["output_dir"]) == PROJECT / "datasets/place_on_table_supplement"
    assert trial["trial"] == 50 + number
    arm = Mock()
    arm.gripper_width_mm.return_value = trial["start_width_mm"]
    arm.observed.return_value.xyz_m = (.261, .228, .122)
    reached = {}
    def follow(pick, group, record):
        arm.joints.msg = group[-1][9:15]
        reached[group[-1][0]] = group[-1]
    monkeypatch.setattr(expert, "follow", follow)
    det = Mock()
    frame = scene(source=False, target=(70, 90))
    before = ("red", (70, 90, 112, 128))
    monkeypatch.setattr(expert, "settled_frame", lambda *args, **kw: (42, before, frame))
    goal = ("red", (46, 90, 88, 128))
    monkeypatch.setattr(expert, "settle", lambda *args: (99, goal))
    task["reference_goal_xyxy_px"] = goal[1]
    rec = Mock(task=task, directory=tmp_path)
    pick = Mock(arm=arm)
    expert.record_placement(pick, rec, rows, det, VISION, trial=trial)
    assert np.degrees(reached["approach_face"][14]) == pytest.approx(6.8)
    assert reached["approach_face"][3:5] == pytest.approx((.2276, .1217), abs=.00001)
    assert reached["push"][-1] == expected_push_width
    assert reached["push"][3] - reached["touch"][3] == pytest.approx(.14189)
    assert arm.set_gripper_width.call_args.args == (expected_push_width,)
    assert ("realign_before_push" in reached) is trial["correct_before_push"]
    evidence = json.loads((tmp_path / "push_evidence.json").read_text())
    assert evidence["biased_width_mm"] == trial["start_width_mm"]
    assert evidence["before_push_frame"] == 42 and evidence["after_push_frame"] == 99
    monkeypatch.setattr(expert, "settle", lambda *args: (99, before))
    with pytest.raises(RuntimeError, match="位移"):
        expert.record_placement(pick, rec, rows, det, VISION, trial=trial)
