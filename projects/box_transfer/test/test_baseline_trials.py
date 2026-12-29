from collections import Counter, deque
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import baseline_trials as batch
import validate_placement as entry
from tube_box_transfer.motion.act_actions import ACT_REPRESENTATIONS, ABSOLUTE_ORIGIN
from tube_box_transfer.motion.relative_tcp import tcp_poses
from tube_box_transfer.policy import live

ROI = [.12, .04, .42, .95]
BOX = (121, 178, 219, 271)


def examples():
    return [dict(trial=i, source_size=[640,480], goal_xyxy=[100,i+100,198,i+193]) for i in range(1,51)]


@pytest.mark.parametrize("trial,flag", [("phase-goal", "phase_goal_v1"), ("continuous-y-v8a", "continuous_y_v8a"),
                                       ("continuous-y-v8c", "continuous_y_v8c"), ("act-7d", "act_7d")])
def test_phase_goal_manual_choice_then_separate_button_and_lock(trial, flag):
    panel = entry.Panel(None, ROI)
    panel.trial = trial
    def click(x,y):
        panel.mouse(entry.cv2.EVENT_LBUTTONDOWN,x,y,0,None)
        panel.mouse(entry.cv2.EVENT_LBUTTONUP,x,y,0,None)
    click(1010,505)
    assert not panel.start_clicked and not panel.start_pick("act-relative")
    click(170,224)
    assert panel.box==BOX and not panel.start_clicked
    click(5,5)
    assert panel.box is None and panel.start_reason()
    click(161,255)
    assert panel.box==entry.fixed_goal_box(161,255,ROI)
    panel.set_block("未就绪")
    click(1010,505)
    assert not panel.start_clicked
    panel.set_block("")
    click(1010,505)
    assert panel.start_clicked and panel.start_pick("act-relative")
    click(170,224)
    assert panel.box==entry.fixed_goal_box(161,255,ROI)
    args=SimpleNamespace(policy="act-relative", **{flag: True})
    assert entry.manual_act_trial(args) == trial
    assert entry.auto_finish_enabled(args,Mock(),50)
    assert not entry.auto_finish_enabled(args,Mock(),8)


def test_paired_baselines_exchange_order_on_two_distinct_goals():
    def generate():
        return batch.schedule(689589282, examples(), lambda x,y: entry.fixed_goal_box(x,y,ROI), paired=True)
    trials = generate()
    assert trials == generate()
    assert [t["index"] for t in trials] == [1,2,3,4]
    kinds = [t["policy"] for t in trials]
    assert set(kinds[:2]) == {"act","act-relative"} and kinds[2:] == kinds[:2][::-1]
    a,b,c,d = [t["goal"] for t in trials]
    assert a == b and c == d and a != c


def test_random_goals_are_balanced_reproducible_and_locked():
    def generate(seed):
        return batch.schedule(seed, examples(), lambda x,y: entry.fixed_goal_box(x,y,ROI))
    trials = generate(7)
    assert trials == generate(7) and trials != generate(8)
    assert Counter(t["policy"] for t in trials) == {k: 3 for k in ACT_REPRESENTATIONS}
    assert len({tuple(t["goal"]) for t in trials}) == 12
    for t in trials:
        panel = entry.Panel(t["goal"], ROI)
        panel.trial = t["index"]
        panel.mouse(entry.cv2.EVENT_LBUTTONDOWN, 180, 180, 0, None)
        assert list(panel.box) == t["goal"]
        assert panel.start_pick(t["policy"]) and not panel.start_pick(t["policy"])


@pytest.mark.parametrize("kind,rep", ACT_REPRESENTATIONS.items())
def test_four_encodings_same_poses_and_finish_offsets(kind, rep, monkeypatch):
    monkeypatch.setattr(live, "_rgb_inputs", lambda frames: np.empty(0))
    link = Mock(requires_goal_uv=False)
    finish = Mock()
    plans = deque()
    solver = entry.fixture_ik(entry.offline_joint_limits()) if rep.endswith("tcp") else None
    target = np.array([.25, 1.8, -.31, -1.42, -1.35, .11])
    xyz, quat = tcp_poses(target[None])
    rot = Rotation.from_quat(quat[0])
    for t in range(3):
        q = target + [.005*t,0,0,0,0,0]
        anchor, orientation = tcp_poses(q[None])
        position = {"absolute_joints": target, "relative_joints": target-q,
                    "absolute_tcp": np.r_[xyz[0], (ABSOLUTE_ORIGIN.inv()*rot).as_rotvec()],
                    "relative_tcp": np.r_[xyz[0]-anchor[0],
                                          (Rotation.from_quat(orientation[0]).inv()*rot).as_rotvec()]}[rep]
        chunk = np.tile(np.r_[position,.04], (50,1))
        raw = chunk.copy()
        link.recv.return_value = t, chunk
        prediction, *_ = live._act_step(link,t,float("inf"),[np.zeros(live.FRAME_SHAPE,np.uint8),None],
                                       np.r_[q,.039],BOX,plans,50,solver=solver,finish=finish,representation=rep)
        np.testing.assert_allclose(prediction, np.r_[target,.04],atol=1e-5)
        np.testing.assert_array_equal(chunk,raw)
        _, actual, grip, offsets = finish.update.call_args.args
        assert grip == .039
        np.testing.assert_allclose(actual,anchor[0],atol=1e-7)
        np.testing.assert_allclose(offsets[:,:3],np.tile(xyz[0]-anchor[0],(50,1)),atol=1e-7)
        assert entry.auto_finish_enabled(SimpleNamespace(policy=kind,baseline_trial=1),link,50)


@pytest.mark.parametrize("failure", [None, "time_limit", "operator_stop", "unconfirmed", "home_failed"])
def test_batch_waits_for_each_operator_start_and_halts_on_failure(tmp_path,monkeypatch,failure):
    audit = tmp_path/"20261211_1412"
    audit.mkdir()
    (audit/"audit.json").write_text(json.dumps(dict(episodes=examples())))
    monkeypatch.setattr(batch,"PROJECT",tmp_path)
    monkeypatch.setattr(batch,"POLICIES",tmp_path)
    monkeypatch.setattr(batch,"checkpoints",lambda: {k:Path(k) for k in ACT_REPRESENTATIONS})
    monkeypatch.setattr(batch,"policy_process",lambda *a:nullcontext((SimpleNamespace(requires_goal_uv=False),50)))
    monkeypatch.setattr(batch.shutil,"disk_usage",lambda _:SimpleNamespace(free=10**11))
    calls = []
    def simulate(args, task, plan, link, horizon, checkpoint, panel):
        assert panel.phase == "ready" and not panel.confirm.is_set()
        assert panel.trial == len(calls)+1
        assert checkpoint == Path(args.policy)
        calls.append(panel.trial)
        panel.directory = args.batch_dir/str(panel.trial)
        panel.directory.mkdir()
        problem = failure if panel.trial == 2 else None
        outcome = problem if problem in ("operator_stop","time_limit") else "withdrawal_complete"
        (panel.directory/"result.json").write_text(json.dumps(dict(
            outcome=outcome, home=dict(status="failed" if problem=="home_failed" else "complete"),
            hold=dict(confirmed=problem!="unconfirmed"))))
    args = SimpleNamespace(side="right",seed=81,execute=True,start_trial=1)
    batch.run_batch(args,{},None,dict(table_roi_normalized=ROI,push_geometry=dict(table_z_mm=78)),
                    entry.Panel,entry.fixed_goal_box,simulate,Mock())
    assert len(calls) == (2 if failure else 12)
    manifest = json.loads(next(tmp_path.rglob("batch.json")).read_text())
    assert manifest["seed"] == 81
    assert sum("outcome" in row for row in manifest["trials"]) == len(calls)


def test_resume_only_original_trials_10_and_11(tmp_path, monkeypatch):
    audit = tmp_path/"20261211_1412"
    audit.mkdir()
    (audit/"audit.json").write_text(json.dumps(dict(episodes=examples())))
    monkeypatch.setattr(batch,"POLICIES",tmp_path)
    monkeypatch.setattr(batch,"PROJECT",tmp_path)
    monkeypatch.setattr(batch,"checkpoints",lambda: {k:Path(k) for k in ACT_REPRESENTATIONS})
    monkeypatch.setattr(batch.shutil,"disk_usage",lambda _:SimpleNamespace(free=10**11))
    loaded, runs = [], []
    def load(project, kind, checkpoint):
        loaded.append(kind)
        return nullcontext((SimpleNamespace(requires_goal_uv=False),50))
    monkeypatch.setattr(batch, "policy_process", load)
    def operate(args, task, plan, link, horizon, checkpoint, panel):
        assert not panel.start_clicked and panel.phase=="ready"
        runs.append((panel.trial,args.policy,panel.box))
        panel.directory = args.batch_dir/str(panel.trial)
        panel.directory.mkdir()
        (panel.directory/"result.json").write_text(json.dumps(dict(
            outcome="withdrawal_complete",home=dict(status="complete"),hold=dict(confirmed=True))))
    args = SimpleNamespace(side="right",seed=2401975740,execute=True,start_trial=10,end_trial=11)
    batch.run_batch(args,{},None,dict(table_roi_normalized=ROI,push_geometry=dict(table_z_mm=78)),
                    entry.Panel,entry.fixed_goal_box,operate,Mock())
    assert loaded == ["act-relative","act"]
    original = batch.schedule(args.seed, examples(), lambda x,y: entry.fixed_goal_box(x,y,ROI))
    assert runs == [(t["index"],t["policy"],tuple(t["goal"])) for t in original[9:11]]
    report = json.loads(next(tmp_path.rglob("batch.json")).read_text())
    assert report["end_trial"]==11 and "outcome" not in report["trials"][11]


def test_home_requires_finished_withdrawal_and_empty_push_pose():
    pick = Mock()
    with pytest.raises(ValueError):
        batch.home_after_finish(pick, live.PostPushFinish(), {}, .078)
    assert not pick.mock_calls
    tcp = np.array([.28,.32,.12])
    quat = ABSOLUTE_ORIGIN.as_quat()
    solver = entry.fixture_ik(entry.offline_joint_limits())
    seed = np.array([.25, 1.8, -.31, -1.42, -1.35, .11])
    q = live.tcp_joint_action(np.r_[tcp,quat,.04],solver,seed)[:6]
    pose = SimpleNamespace(xyz_m=tcp,quat_xyzw=quat)
    rows, clearance = batch.checked_retreat(pose,q,40.,.36,.078)
    assert min(clearance.values()) > 3
    assert rows[-1][3] < rows[0][3]
    for width, peak in [(52.,.36),(40.,.33)]:
        with pytest.raises(ValueError):
            batch.checked_retreat(pose,q,width,peak,.078)


def test_batch_confirmation_requires_press_and_release_on_button():
    panel = entry.Panel(BOX,ROI)
    panel.trial = 1
    up,down = entry.cv2.EVENT_LBUTTONUP,entry.cv2.EVENT_LBUTTONDOWN
    panel.mouse(up,1010,505,0,None)
    assert not panel.start_clicked
    panel.mouse(down,1010,505,0,None)
    panel.mouse(up,100,105,0,None)
    assert not panel.start_clicked
    panel.mouse(down,1010,505,0,None)
    panel.mouse(up,1010,505,0,None)
    assert panel.start_clicked
    panel.phase = "home"
    panel.mouse(down,1010,505,0,None)
    panel.mouse(up,1010,505,0,None)
    assert not panel.start_clicked


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("mode",["moving","timeout","normal","home_fault"])
def test_batch_trial_returns_only_after_detected_finish(tmp_path,monkeypatch,mode,smooth,bound_box):
    arm = Mock()
    arm.joints.msg = [-.01752,-.04218,.04321,.60404,-.03128,-.12755]
    arm.joints_still.return_value = mode != "moving"
    arm.gripper_width_mm.return_value = 52.5
    pose = SimpleNamespace(xyz_m=(.3,.02,.21),quat_xyzw=(0,0,0,1))
    arm.observed.return_value = pose
    monkeypatch.setattr(entry,"piper_session",lambda channel, *, verify_binding: nullcontext(arm))
    pick = Mock()
    monkeypatch.setattr(entry,"FixturePickup",pick)
    monkeypatch.setattr(entry,"measured_state",Mock())
    monkeypatch.setattr("tube_box_transfer.hardware.expert_stop.hold_enabled_joints",
                        lambda robot:dict(sent=True,confirmed=True))
    control = entry.ExpertStop()
    pick.return_value.pick_from_fixture.side_effect = lambda *a:control.write(lambda:None)
    cams = Mock()
    cams.pair.return_value = (np.zeros(live.FRAME_SHAPE,np.uint8),)*2
    def rollout(*a,finish,**kw):
        assert finish is not None
        assert kw["smooth_p5"] is smooth
        finish.done = mode != "timeout"
    monkeypatch.setattr(entry,"rollout",rollout)
    def home(pick,finish,report,z):
        assert finish.done and not control.requested.is_set()
        if mode=="home_fault":
            raise ValueError("failed clearance")
        report.update(status="complete")
    home = Mock(side_effect=home)
    monkeypatch.setattr(batch,"home_after_finish",home)
    panel = entry.Panel(BOX,ROI)
    args = SimpleNamespace(policy="act-absolute-tcp",side="right",baseline_trial=1,
                           batch_dir=tmp_path,table_z=.078,max_seconds=60)
    if smooth:
        args.policy, args.baseline_trial, args.smooth_p5 = "act", None, True
    task = dict(bound_box, trajectory="demo", selected_cameras={},gripper_max_width_mm=90)
    with pytest.raises(ValueError,match="clearance") if mode=="home_fault" else nullcontext():
        entry.run_trial(args,task,SimpleNamespace(handover=pose),cams,panel,control,Mock(),50,Path("best.pt"))
    report = json.loads((panel.directory/"result.json").read_text())
    assert report["action_representation"] == ("absolute_joints" if smooth else "absolute_tcp")
    if smooth:
        assert report["p5_blend_steps"] == 36 and "trial" not in report
    if mode=="moving":
        pick.assert_not_called()
        assert not control.dispatched
    else:
        pick.return_value.pick_from_fixture.assert_called_once()
        assert report["hold"]["confirmed"]
    assert home.call_count == int(mode in ("normal","home_fault"))
    assert report["home"]["status"] == {"moving":"not_started","timeout":"not_started",
                                        "normal":"complete","home_fault":"failed"}[mode]


@pytest.mark.parametrize("mode,teach", [(0,0),(0,2),(2,2),(1,0)])
def test_nonzero_start_waits_for_still_feedback_without_reopening(monkeypatch,mode,teach,bound_box):
    from time import time
    panel = entry.Panel(BOX, ROI)
    panel.trial = 1
    panel.side = "right"
    arm = Mock()
    arm.joints.msg = [-.01752,-.04218,.04321,.60404,-.03128,-.12755]
    arm.joint_limits = entry.offline_joint_limits()
    arm.controller_fault.return_value = ""
    arm.arm_status.ctrl_mode = mode
    arm.arm_status.teach_status = teach
    for v in (arm.joints,arm.grip,arm.pose,arm.status):
        v.timestamp = time()
    arm.joints_still.return_value = False
    monitor = Mock(return_value=nullcontext(arm))
    monkeypatch.setattr(entry,"connected_piper",monitor)
    monkeypatch.setattr(entry,"color_stream",lambda *a:nullcontext(None))
    cams = Mock()
    cams.latest = {"a":0, "b":0}
    frame = np.zeros(live.FRAME_SHAPE, np.uint8)
    cams.pair.return_value = frame, frame
    monkeypatch.setattr(entry,"Cameras",lambda _:cams)
    run = Mock()
    monkeypatch.setattr(entry,"run_trial",run)
    for method in ("namedWindow","destroyAllWindows","setMouseCallback","imshow"):
        monkeypatch.setattr(entry.cv2,method,Mock())
    monkeypatch.setattr(entry.cv2,"getWindowProperty",lambda *a:1.)
    monkeypatch.setattr(entry,"time",SimpleNamespace(monotonic=iter(range(1,12)).__next__))

    def wait(_):
        tick = cams.refresh.call_count
        if tick <= 3:
            assert "等待六轴停稳" in panel.start_blocked
            panel.mouse(entry.cv2.EVENT_LBUTTONDOWN,1000,500,0,None)
            panel.mouse(entry.cv2.EVENT_LBUTTONUP,1000,500,0,None)
            assert not panel.start_clicked
            if tick == 3:
                arm.joints_still.return_value = True
            return 13
        assert not panel.start_blocked
        assert not panel.start_clicked
        return 27
    monkeypatch.setattr(entry.cv2,"waitKey",wait)
    task = dict(bound_box, selected_cameras={k:dict(serial=k) for k in live.CAMERAS},rgb_profile="640x480x30")
    entry.operate(SimpleNamespace(policy="act-relative-joints"),task,None,None,50,None,panel)
    assert panel.box == BOX and panel.trial == 1 and panel.directory is None
    assert entry.cv2.namedWindow.call_count == entry.cv2.destroyAllWindows.call_count == 1
    assert entry.cv2.imshow.call_count == 4
    monitor.assert_called_once()
    assert monitor.call_args.args == ("can1",)
    monitor.call_args.kwargs["verify_binding"]()
    run.assert_not_called()
    arm.ensure_can_control.assert_not_called()


def test_locked_recheck_rejects_drift_before_opening_trial(monkeypatch):
    monkeypatch.setattr(entry,"driver_lease",lambda:nullcontext())
    issue = Mock(side_effect=["起点变化",""])
    monkeypatch.setattr(entry,"start_issue",issue)
    run = Mock()
    monkeypatch.setattr(entry,"run_trial",run)
    arm = Mock()
    assert entry.checked_start(arm,"demo") == "起点变化"
    run.assert_not_called()
    assert entry.checked_start(arm,"demo") is None
    run.assert_called_once_with("demo",active_arm=arm)


@pytest.mark.parametrize("rep,steps", [("absolute_joints", 50), ("absolute_tcp", 50),
                                       ("relative_joints", 30), ("relative_tcp", 30)])
def test_sparse_plan_overlap_and_monitor(monkeypatch, rep, steps):
    from tube_box_transfer.motion.act_actions import BASELINE_WINDOWS
    assert BASELINE_WINDOWS[rep] == steps
    monkeypatch.setattr(live, "_rgb_inputs", lambda _: np.empty(0))
    monkeypatch.setattr(live, "draw_goal", lambda *_: None)
    monkeypatch.setattr(live, "tcp_joint_action", lambda target, *_: target)
    solver = object() if rep.endswith("tcp") else None
    link = Mock(requires_goal_uv=False)
    finish = Mock(events={})
    plans = deque()
    for t in range(111):
        state = np.array([.25+t/10000, 1.8, -.31, -1.42, -1.35, .11, .04])
        chunk = np.zeros((50, 7))
        chunk[:, 6] = t/10000 + np.arange(50)/100000
        link.recv.return_value = (t, chunk)
        if t == 99:
            finish.events["advance"] = t
        y, source, age = live._act_step(link, t, float("inf"), [None, None], state, BOX, plans,
                                        50, solver=solver, finish=finish, representation=rep,
                                        execution_steps=steps)
        starts = [i for i in range(0, t+1, steps) if t-i < 50]
        assert (source, age) == (starts[-1], t-starts[-1])
        assert [i for i, _ in plans] == starts
        values = [i/10000 + (t-i)/100000 for i in starts]
        assert y[-1] == pytest.approx(np.average(values, weights=np.exp(-.01*np.arange(len(starts)))))
        if rep == "relative_joints":
            assert plans[-1][1][0, 0] == pytest.approx(.25+source/10000)
        if rep == "relative_tcp":
            xyz, _ = tcp_poses(np.array([[.25+source/10000, *state[1:6]]]))
            np.testing.assert_allclose(plans[-1][1][0,:3], xyz[0])
    assert finish.update.call_count == 111
    assert [c.args[0][0] for c in link.send.call_args_list] == [i for i in range(111) if i%steps == 0 or i>=99]


def test_windowed_finish_requires_fresh_forecasts():
    finish = live.PostPushFinish()
    quiet = np.zeros((50, 7))
    # No new command plan is due while the feedback sequence crosses the push gate.
    for tick, y in enumerate([.30]*3 + [.21]*3 + [.24]*3 + [.32]):
        width = .08 if tick < 3 else .005 if tick < 6 else .04
        finish.update(tick, np.array([.25, y, .12]), width, None)
    assert finish.events["advance"] == 9
    for tick in range(10, 42):
        finish.update(tick, np.array([.25, .30, .12]), .04, None if tick == 25 else quiet)
        assert finish.done == (tick == 41)


def test_shared_random_goals_without_demonstrations():
    from baseline_goals import select_goals
    def choose(seed):
        return select_goals({}, ROI, entry.fixed_goal_box, seed, preview=False)
    boxes = choose(42)
    assert boxes == choose(42) and boxes != choose(43)
    for x,y,r,b in boxes:
        assert x >= ROI[0]*640 and y >= ROI[1]*480 and r <= ROI[2]*640 and b <= ROI[3]*480
        assert (r-x,b-y) == (98,93)
    trials = batch.shared_schedule(42, boxes)
    assert len(trials) == 12 and trials == batch.shared_schedule(42, boxes)
    for k in ACT_REPRESENTATIONS:
        assert [tuple(t["goal"]) for t in trials if t["policy"] == k] == boxes
    assert all("source_trial" not in t for t in trials)
    with pytest.raises(ValueError):
        batch.shared_schedule(42, boxes[:2]+boxes[:1])


def test_relative_tcp_short_ensemble_uses_elapsed_ticks_with_full_forecast(monkeypatch):
    monkeypatch.setattr(live, "_rgb_inputs", lambda _: np.empty(0))
    monkeypatch.setattr(live, "draw_goal", lambda *_: None)
    monkeypatch.setattr(live, "tcp_joint_action", lambda target, *_: target)
    link = Mock(requires_goal_uv=False)
    finish = Mock(events={})
    plans = deque()
    points = [*range(17), 20, 31]
    for tick in points:
        state = np.array([.25+.001*tick, 1.8, -.31, -1.42, -1.35, .11, .04])
        chunk = np.zeros((50, 7))
        chunk[:, 0] = tick*.001 + np.arange(50)*.0001
        link.recv.return_value = (tick, chunk)
        value, origin, age = live._act_step(link, tick, float("inf"), [None,None], state, BOX,
                                           plans, 50, solver=object(), finish=finish,
                                           representation="relative_tcp", ensemble_steps=10)
        assert (origin, age) == (tick, 0)
        recent = [i for i in points if 0 <= tick-i < 10]
        assert [t for t,_ in plans] == recent
        xyz,_ = tcp_poses(np.array([[.25+.001*i,*state[1:6]] for i in recent]))
        expected = [x+.001*i+.0001*(tick-i) for i,x in zip(recent,xyz[:,0])]
        assert value[0] == pytest.approx(np.average(expected,weights=np.exp(-.01*np.arange(len(recent)))))
        assert finish.update.call_args.args[-1].shape == (50,7)
    assert link.send.call_count == len(points)
