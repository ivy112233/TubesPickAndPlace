from collections import deque
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import validate_pick as vp
from tube_box_transfer.policy import live
from tube_box_transfer.policy.pick import PickGuard, PickTarget


def make_target():
    rows = [dict(goal_xyxy=[x,y,x+96,y+92], split="train")
            for x in (85, 160) for y in (135, 214)]
    return PickTarget(dict(table_roi_normalized=[.12,.04,.42,.95],
                           settle_seconds=1.,settle_jitter_px=2), rows)


def frame(x=120, y=170):
    image = np.zeros(live.FRAME_SHAPE,np.uint8)
    image[y:y+92,x:x+96] = (0,0,255)
    image[0:90,480:580] = (0,0,255)
    return image


def test_only_new_stable_frames_qualify_and_locked_prompt_does_not_follow():
    t = make_target()
    for k in range(30):
        image = frame(120+k%2)
        assert t.update(k/30,image) is None
        assert t.update(k/30,image) is None
    locked = t.update(1.,frame())
    assert locked and locked[0] == "red"
    assert t.update(1.04,frame(122)) is locked
    assert t.update(1.08,frame(133)) is None
    assert t.update(1.12,frame(120)) is None


def test_multiple_absent_out_of_region_and_interrupted_streams_cannot_lock():
    for image in (frame(y=50), frame(y=10)+frame(y=210), frame()*0, frame(x=50)):
        t = make_target()
        for i in range(15):
            assert t.update(i/10,image) is None
    t = make_target()
    for i in range(11):
        t.update(i/10,frame())
    assert t.locked is not None
    assert t.update(1.3,frame()) is None


def test_authorization_is_bound_to_one_displayed_preview(monkeypatch):
    monkeypatch.setattr(cv2, "imshow", Mock())
    p = vp.Panel("act")
    p.authorize()
    assert p.confirmed is None
    p.preview = ("yellow",(100,194,199,286))
    p.authorize()
    assert p.confirmed is None
    p.show(SimpleNamespace(pair=lambda: (frame(),frame())), None)
    p.authorize()
    assert p.confirmed is p.preview
    p.preview = ("red",(120,155,216,247))
    p.authorize()
    assert p.confirmed is not p.preview


def test_wait_previews_automatically_and_revokes_enter_when_box_disappears(monkeypatch):
    monkeypatch.setattr(cv2, "imshow", Mock())
    infer = Mock(return_value={"latency_ms": 8.})
    monkeypatch.setattr(vp, "infer_once", infer)
    setup = SimpleNamespace(target=make_target(), check_ready=Mock())
    panel = vp.Panel("v8c")
    arm, cams = Mock(), Mock()
    cams.latest = {}
    arm.joints.msg = np.zeros(6)
    arm.gripper_width_mm.return_value = 40.
    images = [frame()]*11 + [frame()*0] + [frame(135)]*14
    ticks = iter(enumerate(images))

    def poll():
        tick, image = next(ticks)
        if tick in (1, 11, 25):
            panel.show(cams, setup)
            panel.authorize()
        if tick == 12:
            assert panel.confirmed is None and panel.preview is None
            assert infer.call_count == 1
        cams.latest = {live.CAMERAS[0]: (tick/10, image)}
        cams.pair.return_value = (image, image)

    arm.poll.side_effect = poll
    color, box, _ = vp.wait_for_box(arm, setup, cams, None, panel, Mock())
    assert color == "red" and box[0] == 135
    assert infer.call_count >= 3 and arm.poll.call_count == 26
    arm.send_joints.assert_not_called()
    arm.set_gripper_width.assert_not_called()


def test_wait_recovers_from_stalled_wrist_without_reusing_enter(monkeypatch):
    import validate_placement
    clock = SimpleNamespace(now=0., sleep=lambda _:None)
    clock.monotonic = lambda:clock.now
    monkeypatch.setattr(vp, "time", clock)
    monkeypatch.setattr(validate_placement, "time", clock)
    monkeypatch.setattr(cv2, "imshow", Mock())
    infer = Mock(return_value={"latency_ms": 8.})
    monkeypatch.setattr(vp, "infer_once", infer)
    setup = SimpleNamespace(target=make_target(), check_ready=Mock())
    panel, cams, arm = vp.Panel("v8c"), vp.Cameras({}), Mock()
    arm.joints.msg = np.zeros(6)
    arm.gripper_width_mm.return_value = 40.
    image = frame()
    ticks = iter([i/10 for i in range(11)] + [1.1, 3., 9.] + [10+i/10 for i in range(13)])

    def poll():
        t = clock.now = next(ticks)
        if t == 1.1:
            assert panel.preview and infer.call_count == 1
            panel.show(cams,setup)
            panel.authorize()
            assert panel.confirmed
        cams.latest[live.CAMERAS[0]] = t, image
        if t <= 1 or t >= 10:
            cams.latest[live.CAMERAS[1]] = t, image
        if t in (3., 9.):
            assert panel.preview is panel.confirmed is None
            assert infer.call_count == 1
            cams.refresh(stream_timeout_s=vp.CAMERA_RECOVERY_S)
            panel.show(cams,setup)
            panel.authorize()
            assert panel.confirmed is None
            with pytest.raises(TimeoutError, match="断流"):
                cams.refresh()
        if t == 11.2:
            assert panel.preview and panel.confirmed is None
            panel.show(cams,setup)
            panel.authorize()

    arm.poll.side_effect = poll
    color, _, _ = vp.wait_for_box(arm, setup, cams, None, panel, Mock())
    assert color == "red" and clock.now == 11.2
    assert panel.missing_since is None
    arm.send_joints.assert_not_called()
    arm.set_gripper_width.assert_not_called()


def test_wait_retries_only_camera_age_until_timeout(monkeypatch):
    panel, cams = vp.Panel("v8c"), Mock()
    cams.pair.side_effect = TimeoutError("双相机观测过期")
    clock = iter([5., 14.99, 15.])
    monkeypatch.setattr(vp,"time", SimpleNamespace(monotonic=lambda:next(clock)))
    assert panel.fresh_pair(cams) is None
    assert panel.fresh_pair(cams) is None
    with pytest.raises(TimeoutError, match="10 秒"):
        panel.fresh_pair(cams)
    cams.pair.side_effect = RuntimeError("硬件异常")
    with pytest.raises(RuntimeError, match="硬件异常"):
        panel.fresh_pair(cams)


def test_pick_resize_matches_export_and_does_not_mark_wrist():
    rng = np.random.default_rng(3)
    pair = [rng.integers(0,256,live.FRAME_SHAPE,dtype=np.uint8) for _ in range(2)]
    original = pair[0].copy()
    marked = (live.draw_goal(pair[0],(100,160,196,252)), pair[1])
    rgb = live._rgb_inputs(marked,direct=True)
    for image,actual in zip(marked,rgb):
        np.testing.assert_array_equal(cv2.resize(image,(160,120),interpolation=cv2.INTER_AREA)[:,:,::-1],actual)
    np.testing.assert_array_equal(original,pair[0])


def test_preflight_and_cameras_never_call_execute_or_can(monkeypatch):
    from contextlib import nullcontext
    for attr in ("piper_session","execute"):
        monkeypatch.setattr(vp,attr,Mock(side_effect=AssertionError("motion in preflight")))
    monkeypatch.setattr(vp,"Setup",lambda *_:SimpleNamespace(target=make_target()))
    monkeypatch.setattr(vp,"verify_files",lambda p:[])
    monkeypatch.setattr(vp,"policy_process",lambda _,kind,path:nullcontext((SimpleNamespace(
        requires_goal_uv=True,goal_site=None,pick_ensemble_steps=live.PICK_ENSEMBLE_STEPS[kind],
        pick_phase_filter=kind=="pick-v8c-xyz"),50)))
    monkeypatch.setattr(vp,"camera_session",lambda *_:nullcontext(SimpleNamespace(pair=lambda:[frame()])))
    monkeypatch.setattr(vp,"preflight",Mock())
    vp.main([])
    vp.main(["--policy", "v8c-xyz"])
    vp.main(["--check-cameras"])
    with pytest.raises(SystemExit):
        vp.main(["--execute","--check-cameras"])
    with pytest.raises(SystemExit):
        vp.main(["--exec"])


def test_no_rollout_without_guard():
    with pytest.raises(ValueError,match="取盒"):
        live.rollout(None,None,(),SimpleNamespace(pick_inputs=True),"act-relative",50,90,10,None)


@pytest.mark.parametrize("kind", ["pick-act", "pick-v8c", "pick-v8c-xyz"])
def test_pick_ensemble_keeps_full_forecasts_and_replans_every_tick(monkeypatch, kind):
    records = []
    # Advance the simulated clock one control period per saved tick.
    clock = SimpleNamespace(time=lambda: 0., monotonic=lambda: (len(records)+.01)/live.FPS if records else 0.)
    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(live.FixturePickup, "check_gripper", lambda self: None)
    arm = Mock(joint_limits=vp.offline_joint_limits())
    arm.joints.msg = np.zeros(6)
    arm.joints.timestamp = arm.grip.timestamp = 0.
    arm.grip.msg.force = 0.
    arm.gripper_width_mm.return_value = 40.
    arm.motion_block.return_value = ""
    monkeypatch.setattr(live, "fixture_ik", lambda _: Mock(solve=Mock(return_value=arm.joints.msg)))
    link = Mock(pick_inputs=True, pick_ensemble_steps=live.PICK_ENSEMBLE_STEPS[kind],
                pick_phase_filter=kind=="pick-v8c-xyz")
    chunk = np.zeros((50, 7))
    chunk[:, 6] = .04 + .0001*np.arange(50)
    routes = np.zeros((50, 8), dtype=np.uint8)
    link.recv.side_effect = lambda: (len(records), (chunk, routes) if link.pick_phase_filter else chunk)
    trace = Mock(timings=[], submit=records.append)
    pair = (frame(), frame())
    capture = Mock(return_value=([0.], [pair], [(0., 0.)]))
    live.rollout(arm, capture, (120,170,216,262), link, "act-relative", 50, 90, 52/live.FPS,
                 Mock(), trace, pick_guard=PickGuard(None, arm.joint_limits))
    assert len(records) == link.send.call_count == arm.send_joints.call_count == 52
    for tick, record in enumerate(records):
        assert record.tick == tick and record.chunk.shape == (50, 7)
        n = min(tick+1, 50)
        assert record.ensemble_count == (n if link.pick_phase_filter else None)
        expected = np.average(chunk[:n, 6][::-1], weights=np.exp(-.01*np.arange(n)))
        assert record.ensemble_tcp[7] == pytest.approx(expected)


def test_xyz_filters_aligned_phase_and_actual_correction_axes_without_reset(tmp_path):
    link = Mock(pick_inputs=True, pick_phase_filter=True, requires_goal_uv=True)
    pair = (frame(), frame())
    plans = deque()
    # At tick 4: query 0 predicts push_clear with Y correction, 1 is still
    # push_out with Y correction, 2 predicts push_clear without correction.
    # The first and last match even though the first query started in push_out.
    phases = np.array([[2,2,2,2,3], [2,2,2,2,2], [1,1,3,3,3], [3,3,3,3,3]])
    result = []
    for i, tick in enumerate((0, 1, 2, 4)):
        routes = np.zeros((50, 8), dtype=np.uint8)
        routes[:5, 0] = phases[i]
        if i == 2:
            routes[:2, 1:4] = 1
        else:
            routes[:5, 2] = 1
        chunk = np.zeros((50, 7), dtype=np.float32)
        chunk[:, 6] = .04 + tick*.001 + np.arange(50)*.0001
        link.recv.return_value = tick, (chunk, routes)
        record = live.ActTick(tick, 0., (0.,0.), 0., 0., pair, np.zeros(7))
        live._act_step(link, tick, float("inf"), pair, record.state, (120,170,216,262),
                       plans, 50, record, solver=Mock(solve=Mock(return_value=np.zeros(6))),
                       representation="relative_tcp", ensemble_steps=50)
        result.append(record)
    assert [row.ensemble_count for row in result] == [1, 2, 1, 2]
    assert result[2].ensemble_tcp[7] == pytest.approx(.042)
    assert record.ensemble_tcp[7] == pytest.approx(np.average([.0404, .044], weights=[1., np.exp(-.03)]))
    assert [entry[0] for entry in plans] == [0, 1, 2, 4]
    path = tmp_path / "act_trace.sqlite3"
    with live.ActTrace(path, 50, relative_tcp=True, pick_routes=True) as trace:
        trace.submit(record)
    with sqlite3.connect(path) as db:
        raw, n = db.execute("SELECT phase_mask_u8, ensemble_count FROM pick_routes WHERE tick=4").fetchone()
    assert n == 2
    np.testing.assert_array_equal(np.frombuffer(raw, np.uint8).reshape(50, 8), routes)


def test_xyz_rejects_missing_or_invalid_routes():
    link = Mock(pick_phase_filter=True)
    chunk = np.zeros((50, 7))
    routes = np.zeros((50, 8), np.uint8)
    for payload in (chunk, (chunk, None), (chunk, routes[:-1]), (chunk, routes.astype(float)),
                    (chunk, routes+2), (chunk, routes+[11,0,0,0,0,0,0,0])):
        link.recv.return_value = 0, payload
        with pytest.raises(ValueError, match="纠偏标记"):
            live._receive_chunk(link, 0, 50)


def test_680_and_following_in_range_descent_do_not_require_demo_pose():
    # V8-C 20261224_150929. The old nearest-demo check rejected this prediction.
    measured = np.deg2rad([60.316,115.373,-92.505,28.31,-21.875,-18.9])
    q = np.deg2rad([60.41235,115.47677,-92.45413,28.26903,-21.81030,-18.81247])
    arm = SimpleNamespace(joints=SimpleNamespace(msg=measured),
                          grip=SimpleNamespace(msg=SimpleNamespace(force=0.)),
                          gripper_width_mm=lambda:39.9)
    guard = PickGuard(None,vp.offline_joint_limits())
    assert guard.check(arm,680,q,39.13) == 39.3
    # The next measured Z (131.3 mm) used to trip the stage height check.
    arm.joints.msg = q
    assert guard.check(arm,681,q,40.) == 40.
    assert not guard.events and not guard.done


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("side", (0,1))
def test_joint_boundaries_apply_to_both_feedback_and_target(axis,side):
    guard = PickGuard(None, vp.offline_joint_limits())
    q = guard.bounds.mean(axis=1)
    q[axis] = guard.bounds[axis,side]
    arm = SimpleNamespace(joints=SimpleNamespace(msg=q),
                          grip=SimpleNamespace(msg=SimpleNamespace(force=0.)),
                          gripper_width_mm=lambda:40.)
    assert guard.check(arm,0,q,40.) == 40.
    beyond = q.copy()
    beyond[axis] += .0001 if side else -.0001
    with pytest.raises(ValueError,match=f"下发目标 J{axis+1}"):
        guard.check(arm,1,beyond,40.)
    arm.joints.msg = beyond
    with pytest.raises(ValueError,match=f"实测 J{axis+1}"):
        guard.check(arm,2,q,40.)


def test_payload_hold_and_p5_are_independent_of_demo_positions(monkeypatch):
    import tube_box_transfer.policy.pick as pick
    arm = SimpleNamespace(joints=SimpleNamespace(msg=np.zeros(6)),
                          grip=SimpleNamespace(msg=SimpleNamespace(force=-.6)),
                          gripper_width_mm=lambda:85.)
    guard = PickGuard(SimpleNamespace(xyz_m=(.51,-.02,.217),quat_xyzw=(0,0,0,1)),
                      vp.offline_joint_limits())
    def step(i,position,width):
        pos = np.asarray(position)
        monkeypatch.setattr(pick,"tcp_poses",lambda _: (pos[None,:],np.array([[0,0,0,1]])))
        return guard.check(arm,i,np.zeros(6),width)
    assert step(0,[.27,.21,.11],85) == 85
    assert step(1,[.27,.278,.12],68) == 68
    arm.gripper_width_mm = lambda:52.5
    assert step(2,[.27,.278,.112],52) == 50
    assert step(3,[.27,.278,.217],90) == 50
    arm.grip.msg.force = 0
    with pytest.raises(ValueError,match="受力"):
        step(4,[.4,.1,.217],90)
    arm.grip.msg.force = -.6
    assert step(5,[.51,-.02,.217],90) == 50 and guard.done


def test_p5_uses_measured_xyz_radius_even_when_orientation_misses(monkeypatch):
    import tube_box_transfer.policy.pick as pick

    p5 = vp.Point("P5", (0., 0., .217), (0., 0., 0., 1.))
    guard = PickGuard(p5, vp.offline_joint_limits())
    actual = np.zeros(6)
    target = guard.bounds.mean(axis=1)
    arm = SimpleNamespace(joints=SimpleNamespace(msg=actual),
                          grip=SimpleNamespace(msg=SimpleNamespace(force=-.6)),
                          gripper_width_mm=lambda: 85.)
    xyz = np.array([[.005, .005, .217]])
    angle = np.deg2rad(3.89)  # Measured at the first in-range frame on 2026-12-29.

    def fk(joints):
        np.testing.assert_array_equal(joints, actual[None, :])
        return xyz, np.array([[0., np.sin(angle/2), 0., np.cos(angle/2)]])

    monkeypatch.setattr(pick, "tcp_poses", fk)
    guard.check(arm, 0, target, 85.)
    arm.gripper_width_mm = lambda: 52.5
    guard.check(arm, 1, target, 50.)
    assert "held" in guard.events and not guard.done  # Each axis < 6 mm, norm > 6 mm.
    xyz[0] = [0., 0., .2231]
    guard.check(arm, 2, target, 50.)
    assert not guard.done and "p5" not in guard.events
    xyz[0] = [.006, 0., .217]
    arm.grip.msg.force = 0.
    with pytest.raises(ValueError, match="受力"):
        guard.check(arm, 3, target, 50.)
    assert not guard.done
    arm.grip.msg.force = -.6
    assert guard.check(arm, 4, target, 50.) == 50.
    assert guard.done and guard.events["p5"] == 4
    assert guard.p5_at_trigger["position_error_mm"] == pytest.approx(6.)
    assert guard.p5_at_trigger["orientation_error_deg"] == pytest.approx(3.89)


# CAN takeover changed J2 and J3 by over two degrees in run 20261224_145918.
PARKED = np.deg2rad([.653, -2.421, 2.384, 34.811, 1.017, -2.805])
AFTER_CAN = np.deg2rad([.653, 0., .123, 35.03, 1.017, -2.805])


@pytest.fixture
def entry_setup():
    setup = vp.Setup.__new__(vp.Setup)
    setup.task = {"can_port":"can0"}
    setup.q = np.deg2rad([16.65,85.47,-31.67,-48.8,-73.35,0])
    setup.pose = vp.Point("pickup_start", (.275,.250,.216856), (1.,0.,0.,0.))
    setup.width = 40.
    setup.outside_y, setup.table_z = .20554, .078
    setup.target = make_target()
    return setup


def test_direct_sweep_uses_geometry_without_matching_recorded_poses(entry_setup):
    for start in (PARKED, AFTER_CAN, np.zeros(6), entry_setup.q, entry_setup.q*.53):
        entry_setup.screen(start)
    with pytest.raises(ValueError, match="无效"):
        entry_setup.screen(np.full(6,np.nan))
    entry_setup.outside_y = .01
    with pytest.raises(ValueError, match="净空"):
        entry_setup.screen(AFTER_CAN)


@pytest.mark.parametrize("width,force", [(52.,-.55), (89.5,np.nan)])
def test_approach_rejects_load_or_bad_feedback(entry_setup, width, force):
    arm = Mock()
    arm.joints.msg = PARKED
    arm.gripper_width_mm.return_value = width
    arm.grip.msg.force = force
    with pytest.raises(ValueError, match="持盒|夹爪"):
        vp.approach(arm,entry_setup,{})
    arm.ensure_can_control.assert_not_called()
    arm.command_joints.assert_not_called()
    arm.set_gripper_width.assert_not_called()


@pytest.mark.parametrize("takeover,initial_width", [(True,89.5), (False,52.), (False,0.)])
def test_direct_single_move_j_from_settled_pose(entry_setup, monkeypatch, takeover, initial_width):
    from tube_box_transfer.hardware.piper_can import PiperCanArm
    arm = Mock()
    post = AFTER_CAN if takeover else entry_setup.q*.53
    arm.joints.msg = PARKED.copy() if takeover else post.copy()
    arm.gripper_width_mm.return_value = initial_width
    arm.grip.msg.force = 0.
    arm.motion_block.return_value = ""
    arm.controller_fault.return_value = ""
    arm.arm_status.teach_status = 0
    arm.observed.return_value = entry_setup.pose
    arm.target = None
    monkeypatch.setattr(vp.FixturePickup, "gripper_enabled", lambda self:True)
    if takeover:
        arm.motion_block.side_effect = ["standby"] + [""]*10
        arm.ensure_can_control.side_effect = lambda: setattr(arm.joints,"msg",post.copy())
    arm.set_gripper_width.side_effect = lambda mm: setattr(arm.gripper_width_mm,"return_value",mm)
    arm.command_joints = PiperCanArm.command_joints.__get__(arm)
    arm.send_joints = PiperCanArm.send_joints.__get__(arm)
    arm.before_command = arm.on_action = None
    arm.write_command.side_effect = lambda fn, *a:fn(*a)
    arm.robot.move_j.side_effect = lambda q:setattr(arm.joints,"msg",q)
    report = {}
    vp.approach(arm,entry_setup,report)
    assert report["approach"] == "direct_move_j"
    np.testing.assert_allclose(report["move_j_start_rad"], post)
    arm.robot.move_j.assert_called_once_with(entry_setup.q.tolist())
    arm.robot.set_speed_percent.assert_called_once_with(10)
    arm.set_gripper_width.assert_called_once_with(40.)
    arm.accept_feedback.assert_called_once()


def test_execute_accepts_box_already_visible_at_launch(monkeypatch, entry_setup, tmp_path, box_station):
    from contextlib import nullcontext
    image = frame()
    assert vp.table_boxes(image, entry_setup.target.roi)
    cams = Mock()
    cams.pair.return_value = (image, image)
    entry_setup.task["selected_cameras"] = {name: {"serial": name} for name in vp.CAMERAS}
    entry_setup.verify_camera_ids = Mock()
    monkeypatch.setattr(vp, "PROJECT", tmp_path)
    monkeypatch.setattr(vp.shutil, "disk_usage", lambda _:SimpleNamespace(free=10*1024**3))
    monkeypatch.setattr(vp, "camera_session", lambda _:nullcontext(cams))
    monkeypatch.setattr(vp, "table_boxes", Mock(side_effect=AssertionError("early detection")))
    monkeypatch.setattr(vp, "run_pick", Mock())
    for name in ("namedWindow", "destroyAllWindows", "imshow", "waitKey", "getWindowProperty"):
        monkeypatch.setattr(cv2, name, Mock(return_value=1))
    vp.execute(entry_setup, SimpleNamespace(pick_ensemble_steps=50, pick_phase_filter=False), "v8c")
    vp.run_pick.assert_called_once()
    folder = vp.run_pick.call_args.args[-1]
    assert folder.parent == tmp_path / "output/pick_from_table"
    config = json.loads((folder / "config_snapshot.json").read_text())
    assert config["task_config"]["can_transport"] == box_station[1]
    assert (config["policy"], config["horizon"], config["ensemble_steps"]) == ("v8c", 50, 50)
    assert json.loads((folder / "result.json").read_text())["status"] == "interrupted"
    vp.table_boxes.assert_not_called()


@pytest.mark.parametrize("empty_frames", [0, 35])
def test_after_arrival_wait_for_enter_with_preplaced_or_later_box(monkeypatch, empty_frames):
    monkeypatch.setattr(cv2, "imshow", Mock())
    infer = Mock(return_value={"latency_ms":8.})
    monkeypatch.setattr(vp, "infer_once", infer)
    arm, cams = Mock(), Mock()
    arm.joints.msg = np.zeros(6)
    arm.gripper_width_mm.return_value = 40.
    setup = SimpleNamespace(target=make_target(), check_ready=Mock())
    panel = vp.Panel("v8c")
    image = frame()
    cams.latest = {live.CAMERAS[0]: (-1., image)}
    ticks = iter(range(empty_frames+14))

    def poll():
        i = next(ticks)
        if i <= empty_frames:
            infer.assert_not_called()
            assert panel.preview is None
        if i == empty_frames+13:
            assert panel.preview is not None and panel.confirmed is None
            panel.show(cams,setup)
            panel.authorize()
        left = image if i >= empty_frames else np.zeros_like(image)
        cams.latest[live.CAMERAS[0]] = (i/10,left)
        cams.pair.return_value = (left,image)

    arm.poll.side_effect = poll
    color, _, _ = vp.wait_for_box(arm, setup, cams, None, panel, Mock())
    assert color == "red" and arm.poll.call_count == empty_frames+14
    arm.send_joints.assert_not_called()


def test_check_start_cannot_execute(monkeypatch, entry_setup):
    from contextlib import nullcontext
    import can, record_real, station_capture
    for name in ("piper_session","execute","policy_process","camera_session"):
        monkeypatch.setattr(vp, name, Mock(side_effect=AssertionError(name)))
    monkeypatch.setattr(vp,"Setup",lambda *_:entry_setup)
    monkeypatch.setattr(vp,"verify_files",lambda _:[])
    monkeypatch.setattr(record_real,"transport",lambda arm:dict(channel="can0"))
    bus = Mock()
    monkeypatch.setattr(can,"Bus",lambda **kwargs:nullcontext(bus))
    now = vp.time.time_ns()
    def samples(bus,stop):
        for i in range(30):
            stamp = now - (29-i)*10_000_000
            yield [stamp,0,*PARKED,*([0]*6),.0895,0,0,0,0,0,*([stamp]*8)]
    monkeypatch.setattr(station_capture,"feedback_rows",samples)
    vp.main(["--check-start"])
    bus.send.assert_not_called()
    with pytest.raises(SystemExit):
        vp.main(["--check-start", "--execute"])
