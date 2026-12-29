import csv
from contextlib import nullcontext
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import validate_placement as entry
from tube_box_transfer.hardware.expert_stop import ExpertStop
from tube_box_transfer.policy import live


BOX = (100, 140, 198, 233)
FRAMES = tuple(np.full(live.FRAME_SHAPE, bgr, np.uint8) for bgr in ((10,20,30), (40,50,60)))


def test_multistage_keeps_native_before_control_edits_and_rejection(tmp_path):
    from collections import deque
    import time
    from export_multistage_act import export
    from tube_box_transfer.policy.act_trace import ActTick
    state = np.array([.3, 1.67, -.54, -1.05, -.85, -1.6, .0524], dtype=np.float32)
    chunk = np.zeros((50, 7), dtype=np.float32)
    chunk[:, 6] = .049
    link = Mock(requires_goal_uv=False)
    link.recv.return_value = ((0, "push"), chunk)
    stage = Mock()
    stage.update.return_value = "push"
    stage.query_tag.return_value = (0, "push")
    def overwrite(tick, plans, measured, target):
        target[1] += .01
        return target
    stage.aggregate_push.side_effect = overwrite
    stage.policy_target.side_effect = ValueError("rejected")
    row = ActTick(0, 0., (0., 0.), 0., 0., FRAMES, state)
    with pytest.raises(ValueError, match="rejected"):
        live._act_step(link, 0, time.monotonic()+1, FRAMES, state, BOX, deque(), 50,
                       row, Mock(), multistage=stage)
    assert row.ensemble_tcp is None and row.policy_stage == "push"
    row.error = "rejected"
    with entry.ActTrace(tmp_path/"act_trace.sqlite3", 50, relative_tcp=True, multistage=True) as trace:
        trace.submit(row)
    report = dict(action_representation="relative_tcp", action_horizon=50,
                  multistage=dict(entries=dict(push=0)))
    (tmp_path/"result.json").write_text(json.dumps(report))
    summary, chunks = export(tmp_path)
    with summary.open() as src:
        record, = csv.DictReader(src)
    assert float(record["native_y_mm"]) == pytest.approx(float(record["feedback_y_mm"]))
    assert float(record["first_jaw_mm"]) == pytest.approx(49.)
    assert record["sent_y_mm"] == record["controller_y_mm"] == ""
    assert record["error"] == "rejected"
    with chunks.open() as src:
        assert [int(r["k"]) for r in csv.DictReader(src)] == list(range(50))


def test_act_requires_goal_before_pick_and_locks_it_until_finished(monkeypatch):
    panel = entry.Panel(None, [.12, .04, .42, .95])
    assert not panel.start_pick("act-relative")
    assert panel.phase == "ready"
    panel.mouse(cv2.EVENT_LBUTTONDOWN, 149, 186, 0, None)
    assert panel.box == BOX
    assert panel.start_pick("act-relative")
    for phase in ("pick", "policy"):
        panel.phase = phase
        panel.mouse(cv2.EVENT_LBUTTONDOWN, 180, 230, 0, None)
        assert panel.box == BOX
        assert not panel.confirm.is_set()
    show = Mock()
    monkeypatch.setattr(cv2, "imshow", show)
    preview = panel.show(FRAMES, "act-relative")
    image = show.call_args.args[1]
    np.testing.assert_array_equal(preview, image[:480])
    assert tuple(image[140, 100]) == (0,255,0)
    np.testing.assert_equal(image[:480,640:], FRAMES[1])
    model_input = live.policy_images(FRAMES, BOX)
    assert tuple(model_input[0,35,25]) != (30,20,10)
    np.testing.assert_equal(model_input[1,35,25], [60,50,40])
    np.testing.assert_equal(FRAMES[0][140,100], [10,20,30])


def test_preset_and_reposition_use_the_same_fixed_size():
    panel = entry.Panel((135, 174, 163, 198), [.12, .04, .42, .95])
    assert panel.box == BOX
    panel.phase = "goal"
    panel.mouse(cv2.EVENT_LBUTTONDOWN, 200, 230, 0, None)
    assert panel.box == (151, 184, 249, 277)
    panel.mouse(cv2.EVENT_LBUTTONDOWN, 700, 100, 0, None)  # wrist camera
    assert panel.box == (151, 184, 249, 277)
    panel.mouse(cv2.EVENT_LBUTTONDOWN, 200, 22, 0, None)  # fixed box would cross top
    panel.confirm_goal()
    assert panel.box is None and not panel.confirm.is_set()


def fake_arm():
    arm = Mock()
    arm.joint_limits = {k: [-2.,2.] for k in live.ARM_JOINTS}
    arm.joints.msg = np.zeros(6)
    arm.motion_block.return_value = ""
    arm.gripper_width_mm.return_value = 51.
    arm.observed.return_value.xyz_m = (.30, 0., .20)
    return arm


def test_policy_commands_continuous_width_with_hardware_limits():
    arm = fake_arm()
    q = arm.joints.msg
    limits = live.CommandLimits(arm, 90.)
    for width_m, expected_mm in ((.0717, 71.7), (.0405, 40.5), (.095, 90.), (-.01, 0.)):
        target, width = limits.apply(np.array([.09]*6 + [width_m]), q)
        assert width == pytest.approx(expected_mm)
        assert np.max(target) == pytest.approx(.48/30)
    for invalid in (np.nan, 3., .2):
        with pytest.raises(ValueError):
            limits.apply(np.array([invalid]*6 + [.09]), q)
    with pytest.raises(ValueError):
        limits.apply(np.array([0.]*6 + [np.nan]), q)


class Clock:
    def __init__(self):
        self.t = 0.

    def monotonic(self):
        return self.t

    time = monotonic

    def sleep(self, seconds):
        self.t += seconds + 1e-7


def observed(clock):
    def capture(steps):
        return clock.t - np.arange(steps-1, -1, -1)/live.FPS, [FRAMES]*steps
    return capture


@pytest.mark.parametrize("offset", [.08, .16])
def test_smooth_p5_uses_first_feedback_and_checks_raw_action(monkeypatch, offset):
    clock = Clock()
    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(live.FixturePickup, "check_gripper", lambda self: None)
    arm = fake_arm()
    def poll():
        arm.joints.timestamp = arm.grip.timestamp = clock.t
        arm.joints.msg[:] = .2 if clock.t == 0 else .21
    arm.poll.side_effect = poll
    # Start with settled feedback and let subsequent measurements drift.
    arm.joints.msg[:] = .2
    link = Mock()
    link.poll.return_value = True
    chunk = np.tile([.2 + offset]*6 + [.052], (50, 1))
    def request(msg):
        link.recv.return_value = (msg[0], chunk)
    link.send.side_effect = request
    log = Mock()
    def run():
        live.rollout(arm, observed(clock), BOX, link, "act", 50, 90., 1.4, log, smooth_p5=True)
    if offset > .15:
        with pytest.raises(ValueError, match="策略输出"):
            run()
        arm.send_joints.assert_not_called()
        arm.set_gripper_width.assert_not_called()
        return
    run()
    rows = np.array([call.args[0] for call in log.writerow.call_args_list])
    assert len(rows) > 36
    u = np.minimum(np.arange(1, len(rows)+1)/36, 1)
    expected = .2 + offset*(10*u**3 - 15*u**4 + 6*u**5)
    np.testing.assert_allclose(rows[:, 8:14], .2 + offset)
    np.testing.assert_allclose(rows[:, 15:21], np.tile(expected[:, None], (1, 6)))
    np.testing.assert_allclose(rows[:, 21], .052)


@pytest.mark.parametrize("kind,horizon", [("dp",15), ("act",50)])
def test_rollout_executes_only_current_predictions_with_live_history(kind, horizon, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(live, "time", clock)
    arm = fake_arm()
    arm.poll.side_effect = lambda: [setattr(s, "timestamp", clock.t) for s in (arm.joints, arm.grip)]
    monkeypatch.setattr(live.FixturePickup, "check_gripper", lambda self: None)
    link = Mock()
    requested = []

    def request(message):
        arm.write_command.assert_called_once_with(arm.robot.set_speed_percent, 30)
        tag, images, states = message
        n = 2 if kind == "dp" else 1
        assert images.shape == (n,2,120,160,3) and states.shape == (n,7)
        requested.append(tag)
        chunk = np.zeros((horizon,7))
        chunk[:,0] = (np.arange(horizon) + tag)*.001 + tag*.0001
        chunk[:,6] = .075 - .001*(np.arange(horizon) + tag)
        link.recv.return_value = (tag, chunk)
    link.send.side_effect = request
    link.poll.return_value = True
    out = io.StringIO()
    live.rollout(arm, observed(clock), BOX, link, kind, horizon, 90., .5, csv.writer(out))
    rows = np.array([[float(v) for v in row] for row in csv.reader(io.StringIO(out.getvalue()))])
    assert requested[0] == (1 if kind == "dp" else 0)
    assert arm.send_joints.call_count == arm.set_gripper_width.call_count == len(rows) > 8
    predicted_widths_m = rows[:, 14]
    np.testing.assert_allclose(predicted_widths_m, .075 - .001*rows[:, 0])
    np.testing.assert_allclose(rows[:, 21], predicted_widths_m)
    np.testing.assert_allclose([call.args[0] for call in arm.set_gripper_width.call_args_list],
                               predicted_widths_m*1000)
    np.testing.assert_equal(np.diff(requested), 6 if kind == "dp" else 1)
    for row in rows:
        tick, source, step = map(int, row[[0, -2, -1]])
        if kind == "dp":
            assert step >= 2  # 1 tick to receive the result, then the 10 ms scheduling margin.
            assert step == tick - source
            assert row[8] == pytest.approx(tick*.001 + source*.0001)
        else:
            assert source == tick and step == 0
            weights = np.exp(-.01*np.arange(tick+1))
            assert row[8] == pytest.approx(tick*.001 + .0001*np.average(np.arange(tick+1), weights=weights))


@pytest.mark.parametrize("kind,horizon", [("dp",15), ("act",50)])
def test_expired_inference_never_commands_motion(kind, horizon, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(live, "time", clock)
    arm = fake_arm()
    arm.poll.side_effect = lambda: [setattr(s, "timestamp", clock.t) for s in (arm.joints, arm.grip)]
    monkeypatch.setattr(live.FixturePickup, "check_gripper", lambda self: None)
    link = Mock()
    link.poll.return_value = False
    with pytest.raises(TimeoutError, match="过期"):
        live.rollout(arm, observed(clock), BOX, link, kind, horizon, 90., 1., Mock())
    arm.send_joints.assert_not_called()
    arm.set_gripper_width.assert_not_called()


def test_fixture_failure_prevents_policy_handover(tmp_path, monkeypatch, bound_box):
    arm = fake_arm()
    monkeypatch.setattr(entry, "PROJECT", tmp_path)
    monkeypatch.setattr(entry, "piper_session", lambda port, *, verify_binding: nullcontext(arm))
    monkeypatch.setattr(entry, "measured_state", Mock())
    pickup = Mock()
    pickup.pick_from_fixture.side_effect = RuntimeError("P5 not reached")
    monkeypatch.setattr(entry, "FixturePickup", lambda a,p: pickup)
    rollout = Mock()
    monkeypatch.setattr(entry, "rollout", rollout)
    args = SimpleNamespace(policy="dp", side="right")
    task = dict(bound_box, trajectory="demo", selected_cameras={})
    with pytest.raises(RuntimeError, match="P5 not reached"):
        entry.run_trial(args, task, None, Mock(), entry.Panel(None, []), ExpertStop(),
                        Mock(), 8, Path("best.pt"))
    rollout.assert_not_called()
    result, = (tmp_path / "output/place_on_table").glob("*_dp/result.json")
    assert json.loads((result.parent / "config_snapshot.json").read_text())["policy"] == "dp"
    events = [json.loads(line) for line in (result.parent / "events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["started", "stage", "finished"]
    assert events[1]["name"] == "fixture_pick"
    assert "P5 not reached" in events[-1]["error"]
    log = (result.parent / "console.log").read_text()
    assert " | INFO | 本次验证记录" in log
    assert " | ERROR | 放盒验证结束 · dp · interrupted" in log and "P5 not reached" in log
    assert "validate_placement.py [" in log and "\x1b" not in log
    assert json.loads(result.read_text())["outcome"] == "interrupted"


@pytest.mark.parametrize("kind", ["dp", "act", "act-relative"])
@pytest.mark.parametrize("settled_at_handover", [True, False])
def test_nonzero_pick_start_reaches_policy_only_after_settled_p5(tmp_path, monkeypatch, settled_at_handover, kind, bound_box):
    arm = fake_arm()
    arm.gripper_width_mm.return_value = 52.4
    arm.joints.msg[3] = .4
    arm.joints_still.return_value = settled_at_handover
    target = SimpleNamespace(xyz_m=(.3, 0., .2), quat_xyzw=(0., 0., 0., 1.))
    arm.observed.return_value = target
    monkeypatch.setattr(entry, "PROJECT", tmp_path)
    monkeypatch.setattr(entry, "piper_session", lambda channel, *, verify_binding: nullcontext(arm))
    panel = entry.Panel(BOX, [.12, .04, .42, .95])
    panel.phase = "pick"
    stages = []

    def pick(start, fixture):
        assert start.holding == "empty" and fixture == "base" and start.joints_rad[3] == .4
        assert panel.phase == "pick"
        stages.append("pickup")

    arm.feedback.return_value = dict(joint_names=live.ARM_JOINTS, positions=arm.joints.msg, pose_stamp_s=1.)
    monkeypatch.setattr(entry, "FixturePickup", lambda arm, plan: SimpleNamespace(pick_from_fixture=pick, check_gripper=Mock()))

    def confirm(timeout):
        assert stages == ["pickup"] and panel.phase == "goal"
        stages.append("goal")
        panel.confirm_goal()
        return panel.confirm.is_set()

    monkeypatch.setattr(panel.confirm, "wait", confirm)
    def start_policy(*args, push_y, hybrid, finish, smooth_p5):
        assert not smooth_p5
        assert hybrid is None and finish is None
        assert isinstance(push_y, live.PushYAggregation) == (kind == "act-relative")
        if push_y is not None:
            assert push_y.restore_position
        stages.append("policy")

    rollout = Mock(side_effect=start_policy)
    monkeypatch.setattr(entry, "rollout", rollout)
    args = SimpleNamespace(policy=kind, side="right", max_seconds=1., incremental_y=kind=="act-relative")
    task = dict(bound_box, trajectory="demo", selected_cameras={}, gripper_max_width_mm=90.)
    cams = SimpleNamespace(pair=lambda **kwargs: FRAMES, observation=Mock())
    trial_args = (args, task, SimpleNamespace(handover=target), cams, panel, ExpertStop(),
                  Mock(), 8, Path("best.pt"))
    if settled_at_handover:
        entry.run_trial(*trial_args)
        assert stages == (["pickup", "goal", "policy"] if kind == "dp" else ["pickup", "policy"])
    else:
        with pytest.raises(ValueError, match="P5"):
            entry.run_trial(*trial_args)
        rollout.assert_not_called()
    result, = tmp_path.rglob("result.json")
    assert json.loads(result.read_text())["start_joints_rad"][3] == .4


def test_camera_history_uses_latest_observation_clock(monkeypatch):
    cams = entry.Cameras({})
    stamps = [10.0, 10.034, 10.067]
    for i, key in enumerate(live.CAMERAS):
        cams.history[key] = tuple((t - .005*i, (i,j)) for j,t in enumerate(stamps))
    monkeypatch.setattr(entry.time, "monotonic", lambda: 10.08)
    grid, pairs, chosen_stamps = cams.observation(2, include_frame_stamps=True)
    np.testing.assert_allclose(chosen_stamps, [[10.0, 10.029], [10.067, 10.062]])
    np.testing.assert_allclose(grid, [10.067-1/30, 10.067])
    assert pairs == [[(0,0),(1,1)], [(0,2),(1,2)]]


@pytest.mark.parametrize("failure", ["none", "inference", "guard", "gripper", "late"])
def test_act_trace_reproduces_observation_ensemble_and_dispatch(tmp_path, monkeypatch, failure):
    import sqlite3

    clock = Clock()
    monkeypatch.setattr(live, "time", clock)
    arm = fake_arm()
    monkeypatch.setattr(live.FixturePickup, "check_gripper", lambda self: None)

    def feedback():
        arm.joints.timestamp = clock.t - .001
        arm.grip.timestamp = clock.t - .002

    arm.poll.side_effect = feedback
    link = Mock()
    queries = []

    def send(message):
        tick, model_input, qpos = message
        chunk = np.full((3, 7), tick*.002, np.float32)
        chunk += np.arange(3, dtype=np.float32)[:, None]*.004
        chunk[:, 6] += .051
        if tick == 2 and failure == "guard":
            chunk[:, 0] = 1.5
        queries.append((model_input, qpos, chunk))
        link.recv.return_value = (tick, chunk)
        link.poll.return_value = tick != 2 or failure != "inference"
        if tick == 2 and failure == "late":
            def late_reply():
                clock.t += .035
                return tick, chunk
            link.recv.side_effect = late_reply
        if tick == 2 and failure == "gripper":
            arm.set_gripper_width.side_effect = RuntimeError("gripper failure")

    link.send.side_effect = send
    def capture(steps):
        return [clock.t], [FRAMES], [(clock.t, clock.t-.005)]

    path = tmp_path/"act_trace.sqlite3"
    out = io.StringIO()
    with entry.ActTrace(path, 3) as trace:
        context = nullcontext() if failure == "none" else pytest.raises((TimeoutError, ValueError, RuntimeError))
        with context:
            live.rollout(arm, capture, BOX, link, "act", 3, 90., .2, csv.writer(out), trace)
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM ticks ORDER BY tick").fetchall()
    sent_log = list(csv.reader(io.StringIO(out.getvalue())))
    with (tmp_path/"timing.csv").open() as f:
        timing = list(csv.DictReader(f))
    assert len(timing) == len(queries)
    assert bool(timing[-1]["error"]) == (failure != "none")
    if failure == "late":
        assert float(timing[-1]["inference_wait_ms"]) == pytest.approx(35.)
        assert float(timing[-1]["margin_ms"]) < 0
        assert not timing[-1]["send_joints_ms"]
    if failure == "none":
        assert all(float(t["margin_ms"]) > 0 and t["send_gripper_ms"] for t in timing)
    assert len(rows) == len(queries) == trace.saved
    assert len(sent_log) == len(rows) - (failure != "none")
    for r in rows:
        t = r["tick"]
        assert r["d455_mono_s"] - r["d435_mono_s"] == pytest.approx(.005)
        assert r["joints_unix_s"] - r["gripper_unix_s"] == pytest.approx(.001)
        frames = [cv2.imdecode(np.frombuffer(r[k], 'u1'), cv2.IMREAD_COLOR) for k in ("d455_png","d435_png")]
        np.testing.assert_array_equal(frames[0], live.draw_goal(FRAMES[0], BOX))
        np.testing.assert_array_equal(frames[1], FRAMES[1])
        np.testing.assert_array_equal(live._rgb_inputs(frames), queries[t][0][0])
        np.testing.assert_array_equal(np.frombuffer(r["qpos_f32"], "<f4"), queries[t][1][0])
        failed = failure != "none" and t == 2
        assert bool(r["error"]) == failed
        if failed and failure == "inference":
            assert all(r[k] is None for k in ("chunk_f32", "ensemble_f64", "sent_joints_f64", "sent_gripper_m"))
            continue
        np.testing.assert_array_equal(np.frombuffer(r["chunk_f32"], "<f4").reshape(3,7), queries[t][2])
        votes = [np.frombuffer(rows[i]["chunk_f32"], "<f4").reshape(3,7)[t-i] for i in range(max(0,t-2),t+1)]
        expected = np.average(votes, axis=0, weights=np.exp(-.01*np.arange(len(votes))))
        np.testing.assert_array_equal(np.frombuffer(r["ensemble_f64"], "<f8"), expected)
        if failed and failure in ("guard", "late"):
            assert r["sent_joints_f64"] is None and r["sent_gripper_m"] is None
        else:
            np.testing.assert_array_equal(np.frombuffer(r["sent_joints_f64"], "<f8"), arm.send_joints.call_args_list[t].args[0])
            if failed:
                assert r["sent_gripper_m"] is None
            else:
                np.testing.assert_array_equal(np.frombuffer(r["sent_joints_f64"], "<f8"), np.asarray(sent_log[t][15:21],dtype=float))
                assert r["sent_gripper_m"] == float(sent_log[t][21])


@pytest.mark.parametrize("unreachable", [False, True])
@pytest.mark.parametrize("incremental_y", [False, True])
def test_relative_act_uses_each_query_anchor_and_guards_ik(tmp_path, monkeypatch, unreachable, incremental_y):
    import sqlite3
    from scipy.spatial.transform import Rotation
    from tube_box_transfer.motion.relative_tcp import tcp_poses
    from common.diagnostics import TaskError

    clock = Clock()
    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(live.FixturePickup, "check_gripper", lambda self: None)
    arm = fake_arm()
    arm.joint_limits = entry.offline_joint_limits()
    q0 = np.array([.25, 1.8, -.31, -1.42, -1.35, .11])
    arm.joints.msg = q0.copy()
    def feedback():
        arm.joints.timestamp = arm.grip.timestamp = clock.t
        arm.joints.msg = q0 + [clock.t*.03, 0, 0, 0, 0, clock.t*.04]
    arm.poll.side_effect = feedback
    recorded = []
    link = Mock()
    def request(message):
        t, _, q = message
        chunk = np.zeros((3, 7), dtype="f4")
        chunk[:, 1] = [.001, .002, .003]
        chunk[:, 3] = [.001, .002, .003]
        if unreachable and t == 1:
            chunk[:, 2] = 3.
        chunk[:, 6] = .0345
        recorded.append((t, q[0].copy(), chunk.copy()))
        link.recv.return_value = (t, chunk)
    link.send.side_effect = request
    link.poll.return_value = True
    def capture(steps):
        return [clock.t], [FRAMES], [(clock.t, clock.t)]
    trace_path = tmp_path / "act_trace.sqlite3"
    with entry.ActTrace(trace_path, 3, relative_tcp=True) as trace:
        with pytest.raises(TaskError) if unreachable else nullcontext():
            live.rollout(arm, capture, BOX, link, "act-relative", 3, 90., .15, Mock(), trace,
                         push_y=live.PushYAggregation() if incremental_y else None)
    count = len(recorded) - int(unreachable)
    assert arm.send_joints.call_count == arm.set_gripper_width.call_count == count
    arm.write_command.assert_called_once_with(arm.robot.set_speed_percent, 30)
    with sqlite3.connect(trace_path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (2,)
        for t, q, chunk in recorded:
            raw, pred, sent, error = db.execute(
                "SELECT chunk_f32, ensemble_f64, sent_joints_f64, error FROM ticks WHERE tick=?", (t,)).fetchone()
            np.testing.assert_array_equal(np.frombuffer(raw, "<f4").reshape(3,7), chunk)
            pose = np.frombuffer(db.execute("SELECT xyz_quat_width_f64 FROM tcp_targets WHERE tick=?", (t,)).fetchone()[0], "<f8")
            proposals, rotations = [], []
            for old, anchor, candidate in recorded[max(0, t-2):t+1]:
                xyz, quat = tcp_poses(anchor[None, :6])
                proposals.append(xyz[0] + candidate[t-old, :3])
                rotations.append(Rotation.from_quat(quat[0]) * Rotation.from_rotvec(candidate[t-old, 3:6]))
            weights = np.exp(-.01*np.arange(len(proposals)))
            expected = np.average(proposals, weights=weights, axis=0)
            # Without the release/close/push sequence even the staged mode
            # must preserve the entire original absolute ensemble.
            np.testing.assert_allclose(pose[:3], expected)
            average = Rotation.concatenate(rotations).mean(weights=weights)
            assert (Rotation.from_quat(pose[3:7]).inv() * average).magnitude() < 1e-7
            if unreachable and t == 1:
                assert error and pred is None and sent is None
            else:
                xyz, quat = tcp_poses(np.frombuffer(pred, "<f8")[None, :6])
                np.testing.assert_allclose(xyz[0], pose[:3], atol=5e-4)
                assert (Rotation.from_quat(quat[0]).inv() * average).magnitude() < .005
                assert arm.set_gripper_width.call_args_list[t].args[0] == pytest.approx(34.5)


def test_act_uv_uses_exact_selected_box(monkeypatch):
    from collections import deque
    link = Mock(requires_goal_uv=True)
    link.poll.return_value = True
    frames = FRAMES
    for tick, box in enumerate((BOX, (112,209,210,302))):
        link.recv.return_value = (tick, np.zeros((50,7)))
        live._act_step(link, tick, live.time.monotonic()+1, frames, np.zeros(7), box, deque(), 50)
        tag, images, state, chosen = link.send.call_args.args[0]
        assert tag == tick and state.shape == (1,7) and chosen == box
        np.testing.assert_array_equal(images[0], live.policy_images(frames, box))


def test_post_push_finish_requires_both_directions_and_a_continuous_quiet_window():
    finish = live.PostPushFinish()
    chunk = np.zeros((50, 7))
    chunk[:, 6] = .04
    tick = 0

    def feed(n, y, width=.04, x=.25):
        nonlocal tick
        for _ in range(n):
            finish.update(tick, np.array([x, y, .12]), width, chunk)
            tick += 1

    feed(3, .30, .08)
    feed(30, .21, .005)  # first withdrawal after release
    feed(30, .24)         # push posture only
    feed(30, .22)         # retreat without advancing
    assert not finish.done and "advance" not in finish.events
    feed(30, .37)         # pause at the forward peak
    feed(30, .365)
    assert not finish.done and "withdraw" not in finish.events
    feed(15, .33)
    chunk[24, :3] = [.004, 0, .004]  # interior step exceeds 5 mm in 3D
    feed(1, .33)
    chunk[24, :3] = 0
    feed(15, .33)
    tick += 1
    feed(15, .33)
    feed(1, .37)          # renewed push invalidates the previous quiet interval
    feed(15, .33)
    feed(15, .33, x=.254)
    assert not finish.done
    feed(1, .33, x=.254)
    assert finish.done and finish.events["finish"] == tick-1
    assert finish.report["retreat_mm"] == pytest.approx(40)


def test_seven_centimetre_advance_and_independent_retreat_threshold():
    finish = live.PostPushFinish()
    chunk = np.zeros((50, 7))
    for t, y in enumerate([.30]*3 + [.21]*3 + [.24]*3 + [.309] + [.27]*20):
        width = .08 if t < 3 else .005 if t < 6 else .04
        finish.update(t, np.array([.25,y,.12]), width, chunk)
    assert "push" in finish.events and "advance" not in finish.events
    assert not finish.done
    finish.update(30, np.array([.25,.310,.12]), .04, chunk)
    assert finish.events["advance"] == 30
    for t in range(31, 51):
        finish.update(t, np.array([.25,.296,.12]), .04, chunk)
    assert "withdraw" not in finish.events and not finish.done
    for t in range(51, 67):
        finish.update(t, np.array([.25,.295,.12]), .04, chunk)
    assert finish.done and finish.events["withdraw"] == 51
    assert finish.report["min_advance_mm"] == 70 and finish.report["min_retreat_mm"] == 15


def test_finish_default_only_for_v9a():
    args = SimpleNamespace(policy="act-relative")
    link = SimpleNamespace(goal_site="encoder")
    assert entry.auto_finish_enabled(args, link, 50)
    assert not entry.auto_finish_enabled(args, link, 8)
    assert not entry.auto_finish_enabled(args, SimpleNamespace(goal_site="query"), 50)
    args.no_auto_finish = True
    assert not entry.auto_finish_enabled(args, link, 50)


@pytest.mark.parametrize("mode", ["withdrawal_complete", "time_limit", "operator_stop", "operator_finished", "empty"])
def test_v9a_termination_and_hold(tmp_path, monkeypatch, mode, bound_box):
    clock = Clock()
    arm = fake_arm()
    arm.joints_still.return_value = True
    arm.poll.side_effect = lambda: [setattr(s, "timestamp", clock.t) for s in (arm.joints, arm.grip)]
    pose = SimpleNamespace(xyz_m=(.3, 0., .2), quat_xyzw=(0., 0., 0., 1.))
    arm.observed.return_value = pose
    monkeypatch.setattr(entry, "PROJECT", tmp_path)
    monkeypatch.setattr(entry, "piper_session", lambda channel, *, verify_binding: nullcontext(arm))
    monkeypatch.setattr(entry, "measured_state", Mock())
    monkeypatch.setattr(entry, "FixturePickup", Mock())
    monkeypatch.setattr(live.FixturePickup, "check_gripper", lambda self: None)
    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(live, "fixture_ik", Mock())
    monkeypatch.setattr(live, "tcp_joint_action", lambda *args: np.zeros(7))
    monkeypatch.setattr(live, "_rgb_inputs", lambda frames: np.zeros((2,120,160,3), np.uint8))
    hold = Mock(return_value={"sent": True, "confirmed": True})
    monkeypatch.setattr("tube_box_transfer.hardware.expert_stop.hold_enabled_joints", hold)
    control = ExpertStop()
    arm.write_command.side_effect = control.write
    panel = entry.Panel(BOX, [.12, .04, .42, .95])
    panel.start_pick("act-relative")
    link = Mock(goal_site="encoder", requires_goal_uv=True)
    link.poll.return_value = True
    samples = [(.30,.08)]*3 + [(.21,.005)]*3 + [(.24,.04)]*3 + [(.36,.04)] + [(.32,.04)]*30
    arm.gripper_width_mm.side_effect = [50. if mode == "empty" else 52.5] + [w*1000 for _,w in samples]

    def decode(chunk, joints):
        y = samples[link.send.call_count-1][0]
        return np.tile([.25, y, .12, 0., 0., 0., 1., .04], (50,1))

    monkeypatch.setattr(live, "decode_chunk", decode)
    def query(message):
        tick = message[0]
        if tick == 4 and mode.startswith("operator"):
            panel.finished = mode == "operator_finished"
            control.request()
            control.check()
        chunk = np.zeros((50,7), dtype=np.float32)
        if mode == "time_limit":
            chunk[49, 2] = .02
        link.recv.return_value = (tick, chunk)

    link.send.side_effect = query
    cams = SimpleNamespace(pair=lambda **kw: FRAMES, observation=lambda *a, **kw: ([clock.t], [FRAMES], [(clock.t,clock.t)]))
    args = SimpleNamespace(policy="act-relative", side="right", max_seconds=1.)
    task = dict(bound_box, trajectory="demo", selected_cameras={}, gripper_max_width_mm=90.)
    trial_args = (args, task, SimpleNamespace(handover=pose), cams, panel, control, link, 50, Path("A.pt"))
    if mode == "empty":
        with pytest.raises(ValueError, match="P5 夹爪开度"):
            entry.run_trial(*trial_args)
        link.send.assert_not_called()
        arm.send_joints.assert_not_called()
        return
    entry.run_trial(*trial_args)
    result = json.loads(next(tmp_path.rglob("result.json")).read_text())
    assert result["outcome"] == mode and result["hold"]["confirmed"]
    hold.assert_called_once_with(arm.robot)
    log = (panel.directory / "console.log").read_text()
    level = "INFO" if mode == "withdrawal_complete" else "WARNING"
    assert f" | {level} | 放盒验证结束 · act-relative · {mode} · 原位保持已确认" in log
    assert log.count("放盒验证结束") == 1 and "expert_stop.py [" in log
    assert log.count(" | INFO | 停止反馈已确认") == 1
    if mode == "withdrawal_complete":
        assert " | INFO | 撤手判定触发 · 第 25 拍 · 实测 TCP 沿 Y 推进 120.0 mm · 撤回 40.0 mm" in log
        assert result["post_push_finish"]["events"]["finish"] == 25
        assert result["act_trace"]["ticks_saved"] == link.send.call_count == arm.send_joints.call_count == 26
    else:
        assert "撤手判定触发" not in log
        assert "finish" not in result["post_push_finish"]["events"]


def test_video_combines_pickup_and_marked_act_after_hold(tmp_path, monkeypatch):
    import shutil
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    panel = entry.Panel(BOX, [.12, .04, .42, .95])
    panel.directory = tmp_path
    assert panel.start_pick("act")
    monkeypatch.setattr(cv2, "imshow", Mock())
    with ThreadPoolExecutor(1) as pool:
        panel.pickup.sample(pool, 10.-2/30, panel.show(FRAMES, "act"))
    assert len(panel.pickup.frames) == 1
    db = sqlite3.connect(tmp_path/"act_trace.sqlite3")
    db.execute("create table ticks (tick, started_mono_s, d455_png, d435_png)")
    for tick, value in [(0, 100), (2, 200)]:
        left = live.draw_goal(np.full_like(FRAMES[0], value), BOX)
        right = np.full_like(FRAMES[1], value+20)
        db.execute("insert into ticks values (?,?,?,?)", (tick, 10.+tick/30,
                   *(cv2.imencode(".png", frame)[1].tobytes() for frame in (left,right))))
    db.commit()
    db.close()
    result = tmp_path/"result.json"
    movie = tmp_path/"cameras.mp4"
    result.write_text(json.dumps({"hold": {"confirmed": False}, "act_trace": {"ticks_saved": 2}}))
    entry.save_video(panel)
    assert not movie.exists()
    result.write_text(json.dumps({"hold": {"confirmed": True}, "act_trace": {"ticks_saved": 2}}))
    entry.save_video(panel)
    video = cv2.VideoCapture(str(movie))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == 30
        for value in (20, 20, 100, 100, 200):
            ok, image = video.read()
            assert ok and image.shape == (480, 1280, 3)
            assert image[140, 125, 1] > 190  # green top edge throughout
            assert abs(int(image[250, 250, 1])-value) < 8
            assert abs(int(image[250, 900, 1])-(50 if value == 20 else value+20)) < 8
        assert not video.read()[0]
    finally:
        video.release()
