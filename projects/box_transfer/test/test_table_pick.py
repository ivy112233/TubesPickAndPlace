import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import expert_table_pick as pick
from pick_from_fixture import DEFAULT_RECORD
from tube_box_transfer.motion.fixture_kinematics import fixture_ik, offset_pose, TCP_OFFSET
from tube_box_transfer.skills import ArmState
from tube_box_transfer.skills.fixture_pick import solve_waypoint


def test_missing_teaching_blocks_before_device_access(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["table-pick", "--execute"])
    monkeypatch.setattr(pick, "piper_session", lambda _: pytest.fail("connected"))
    with pytest.raises(SystemExit) as err:
        pick.main()
    assert err.value.code == 2


def test_taught_reference_fixed_y_and_independent_grasp(tmp_path):
    fixture = pick.plan_pick(DEFAULT_RECORD)
    pose = fixture.handover
    points = [replace(pose, name=name) for name in pick.TABLE_POINTS]
    points[-1] = replace(points[-1], xyz_m=(pose.xyz_m[0]-.01, *pose.xyz_m[1:]))
    record = tmp_path/"table.json"
    record.write_text(json.dumps(dict(schema_version=1, backend="piper_x", frame="base_link",
        tool="piper_x", namespace="/box_arm", points=[asdict(p) for p in points])))
    profile = dict(reference_placement=str(tmp_path), table_teaching_record=str(record),
                   push_end_y_mm=pose.xyz_m[1]*1000-20)
    resolved = pick.resolve_table_points(profile, tmp_path, fixture)
    np.testing.assert_allclose(np.subtract(resolved["push_out"].xyz_m, pose.xyz_m), [0,-.020,0])
    assert resolved["push_out"].quat_xyzw == list(pose.quat_xyzw)
    with pytest.raises(ValueError, match="变化规则"):
        pick.resolve_table_points(profile, tmp_path/"different", fixture)
    with pytest.raises(ValueError, match="终点"):
        pick.resolve_table_points(dict(profile, push_end_y_mm=pose.xyz_m[1]*1000+10), tmp_path, fixture)
    solver = fixture_ik(pick.offline_joint_limits())
    seed = solve_waypoint(solver, pose, fixture.overhead_joints_rad)
    paths = pick.plan_moves(pose, seed, resolved)
    assert list(paths) == list(pick.TABLE_MOVES)
    for name, target in (("grasp", pose), ("push_out", resolved["push_out"]),
                         ("handover_approach", points[-1]), ("handover", fixture.handover)):
        actual = offset_pose(solver.fk(paths[name][-1][9:15]), TCP_OFFSET[2])
        np.testing.assert_allclose(actual[:3], target.xyz_m, atol=.0005)


@pytest.mark.parametrize("fixed_start,failure", [
    (False, None), (False, "grasp"), (False, "handover_approach"), (False, "handover"),
    (True, None), (True, "no_box"), (True, "moved_box"), (True, "wrong_start"),
    (True, "operator"),
])
def test_record_ends_holding_at_p5(tmp_path, monkeypatch, fixed_start, failure):
    operator = failure == "operator"
    if operator:
        failure = None
    events = []
    pose = pick.Point("start", (.1,.2,.3), (0.,0.,0.,1.))
    row = ["start", 0., *pose.xyz_m, *pose.quat_xyzw, *([0.]*6), None]
    paths = {k: [row] for k in pick.TABLE_MOVES}
    setup = ("front_above", "pickup_start") if fixed_start else ()
    paths.update({name: [row] for name in setup})
    arm = SimpleNamespace(joints=SimpleNamespace(msg=[0.]*6), grip=SimpleNamespace(timestamp=0.),
        wait_for_feedback=lambda _: None, observed=lambda: pose, poll=lambda: None,
        ensure_can_control=lambda: None, check_motion=lambda:None, check_cancelled=lambda:None)
    width = [40.]
    def set_width(target):
        events.append(target)
        width[0] = 52. if target == 48. and failure != "grasp" and not operator else target
    arm.set_gripper_width = set_width
    arm.gripper_width_mm = lambda: width[0]
    def wait(label, pred):
        for _ in range(40):
            arm.grip.timestamp += .02
            if pred():
                return
        raise ValueError(label)
    monkeypatch.setattr(pick, "FixturePickup", lambda *_: SimpleNamespace(check_gripper=lambda:None, wait=wait))
    monkeypatch.setattr(pick, "measured_state", lambda a,h: ArmState((0.,)*6,(0.,)*6,width[0]/1000,h,0.))
    image = np.zeros((120,160,3), np.uint8)
    image[30:60,60:90,2] = 255
    monkeypatch.setattr(pick, "fixture_reference", lambda task, check: np.zeros_like(image) if failure == "no_box" else image)
    @contextmanager
    def recorder(*args, **kwargs):
        events.append("record:start")
        try:
            yield SimpleNamespace(stage=events.append, completed=False, check=lambda:None,
                                  latest={"global_d455":(4,2**63,image),"wrist_d435_1":(5,2**63,image)})
        finally:
            events.append("record:end")
    monkeypatch.setattr(pick, "ExpertRecording", recorder)
    def move(_, rows, rec, *, check_payload):
        name = next(k for k,v in paths.items() if v is rows)
        assert (rec is None) == (name in setup)
        if name == "pickup_start":
            if failure == "wrong_start":
                arm.joints.msg[0] = .03
            if failure == "moved_box":
                image.fill(0)
        events.append("move:" + name)
        if operator and name in ("back_contact", "push_out"):
            assert check_payload is None
        if operator and name in ("lift", "handover_approach", "handover"):
            assert check_payload is None
            assert arm.grip.timestamp >= .5
            width[0] = 60. if name == "lift" else 50.
        if name == failure:
            width[0] = 48.
        if check_payload:
            check_payload()
    monkeypatch.setattr(pick, "follow", move)
    task = dict(can_port="can0", push_width_mm=40., selected_cameras={"global_d455":{}, "wrist_d435_1":{}},
                source_jitter_px=2, source=dict(color="red", gripper_target_mm=40,
                    mark=dict(image_size_px=[160,120],bbox_xyxy_px=[60,30,90,60])))
    profile = dict(held_width_range_mm=[51.,54.],push_width_mm=40.,open_width_mm=90.,grasp_command_mm=48.)
    result = dict(recording="incomplete", fixture_return="skipped")
    if operator:
        task["cycle_trial"] = {"reverse_attitude": {"alignment": "base_x"}}
        task["source_box_recheck"] = False
        task.pop("source_jitter_px")
        monkeypatch.setattr(pick, "fixture_reference", lambda *a, **kw: pytest.fail("extra D455 capture"))
        monkeypatch.setattr(pick, "source_box", lambda *a: pytest.fail("unexpected box recheck"))
        profile.pop("held_width_range_mm")
        profile.update(holding_check="operator")
        arm.ready_for_next = lambda: True
        monkeypatch.setattr(pick, "time", SimpleNamespace(monotonic=lambda: arm.grip.timestamp,
                                                          time_ns=pick.time.time_ns))
        pick.validate_jaw(profile, 90)
    if failure in ("no_box", "moved_box", "wrong_start"):
        with pytest.raises(ValueError, match="统一取盒" if failure == "wrong_start" else "D455"):
            pick.capture_to_p5(arm, tmp_path, task, profile, None, paths, result, setup_moves=setup)
        assert "prepare_push" not in events and result["recording"] == "incomplete"
        if failure == "no_box":
            assert not events
        if failure == "wrong_start":
            assert "record:start" not in events
        return
    if failure:
        with pytest.raises(ValueError, match="close_on_box" if failure == "grasp" else "48.000 mm 超出持盒区间 51–54 mm"):
            pick.capture_to_p5(arm, tmp_path, task, profile, None, paths, result)
        assert result["recording"] == "incomplete"
        assert "handover_settled" not in events and "handover" not in task
    else:
        pick.capture_to_p5(arm, tmp_path, task, profile, None, paths, result, setup_moves=setup)
        if setup:
            assert events[:5] == ["move:front_above", "move:pickup_start", "record:start",
                                  "pickup_start_settled", "prepare_push"]
            assert events.index("record:start") < events.index("move:back_above")
            assert task["pickup_start"]["holding"] == "empty"
        assert events[-3:] == ["move:handover", "handover_settled", "record:end"]
        assert result == dict(recording="complete", fixture_return="skipped")
        if not operator:
            assert task["initial_box"]["frame_index"] == 4
        saved = json.loads((tmp_path/"episode.json").read_text())["handover"]
        assert saved["holding"] == ("unknown" if operator else "held")
        if operator:
            assert saved["gripper_width_m"] == .05
            assert "max_reverse_axis_error_deg" not in task
            assert "initial_box" not in task
    assert [e for e in events if isinstance(e, float)] == [40., 90., 48.]
