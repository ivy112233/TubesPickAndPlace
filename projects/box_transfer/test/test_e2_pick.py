"""Offline D455 selection, authorization and E2/E3-C pick routing. No cameras or CAN."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import validate_pick as vp

E2 = "roll-jepa-e2"
BOX = (120, 170, 216, 262)
LEFT, RIGHT = cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN


def image(x=120, y=170):
    result = np.zeros((480, 640, 3), np.uint8)
    result[y:y+92, x:x+96] = (0, 0, 255)
    return result


@pytest.fixture
def setup(monkeypatch):
    for name in ("piper_session", "camera_session", "check_start_feedback", "policy_process"):
        monkeypatch.setattr(vp, name, Mock(side_effect=AssertionError(name)))
    monkeypatch.setattr(cv2, "imshow", Mock())
    rows = [dict(goal_xyxy=[x, y, x+96, y+92], split="train")
            for x in (85, 160) for y in (135, 214)]
    target = vp.PickTarget(dict(table_roi_normalized=[.12, .04, .42, .95],
                                settle_seconds=1., settle_jitter_px=2), rows)
    return SimpleNamespace(target=target, check_ready=Mock())


@pytest.fixture(params=["e2", "e3-c"])
def version(request):
    return request.param


def test_offline_uses_pick_worker_and_cannot_start_hardware(monkeypatch, setup, version, capsys):
    policy = f"roll-jepa-{version}"
    link = SimpleNamespace(requires_goal_uv=True, goal_site=None, pick_phase_filter=False,
                           pick_ensemble_steps=16)
    worker = Mock(return_value=nullcontext((link, 16)))
    monkeypatch.setattr(vp, "Setup", Mock(return_value=setup))
    monkeypatch.setattr(vp, "verify_files", Mock(return_value=[]))
    monkeypatch.setattr(vp, "policy_process", worker)
    monkeypatch.setattr(vp, "preflight", Mock())
    monkeypatch.setattr(vp, "execute", Mock(side_effect=AssertionError()))
    vp.main(["--policy", policy, "--target-selection", "click"])
    output = capsys.readouterr().out
    assert output.count(f" | INFO | Roll-JEPA {version.upper()} 取盒") == 1
    assert output.count(" | INFO | 取盒离线预检通过") == 1
    assert "validate_pick.py [" in output and "\x1b" not in output
    worker.assert_called_once_with(vp.PROJECT, f"pick-{policy}",
                                   vp.roll_jepa.checkpoint(vp.PROJECT, "pick", version))
    vp.preflight.assert_called_once_with(setup, link)
    assert link.action_horizon == 16
    assert vp.Panel(policy).target_selection == "click"
    assert vp.Panel(policy, "auto").target_selection == "auto"
    for old in ("act", "v8c", "v8c-xyz", "roll-jepa"):
        assert vp.Panel(old).target_selection == "auto"
        assert vp.Panel(old, "click").target_selection == "click"


def test_manual_wait_binds_visible_box_rechecks_after_movement_and_ignores_early_enter(monkeypatch, setup):
    panel = vp.Panel(E2)
    cams, arm = Mock(), Mock()
    cams.latest = {}
    arm.joints.msg = np.zeros(6)
    arm.gripper_width_mm.return_value = 40.
    infer = Mock(return_value={"latency_ms": 4.})
    monkeypatch.setattr(vp, "infer_once", infer)
    frames = [image()]*14 + [image(135)]*15
    ticks = iter(enumerate(frames))

    def poll():
        tick, frame = next(ticks)
        if tick in (11, 12, 13, 14, 26, 27, 28):
            panel.show(cams, setup)
            if tick in (12, 27):
                panel.mouse(LEFT, 145, 200, 0, setup.target)
                panel.authorize()
                assert panel.confirmed is None  # no green preview yet
            if tick in (11, 26):
                panel.authorize()
                assert panel.preview is panel.confirmed is panel.click is None
                assert infer.call_count == (0 if tick == 11 else 2)
            if tick in (14, 28):
                panel.authorize()
                assert panel.confirmed is setup.target.locked
        cams.latest[vp.CAMERAS[0]] = (tick / 10, frame)
        cams.pair.return_value = frame, frame

    arm.poll.side_effect = poll
    color, box, _ = vp.wait_for_box(arm, setup, cams, None, panel, Mock())
    assert color == "red" and box == (135, 170, 231, 262)
    assert infer.call_args.args[3] == box and panel.click == (145, 200)
    assert panel.waiting and panel.claim(setup.target.locked)
    assert not panel.waiting
    panel.mouse(RIGHT, 145, 200, 0, setup.target)
    assert panel.bound is setup.target.locked
    arm.send_joints.assert_not_called()
    arm.set_gripper_width.assert_not_called()


def test_empty_table_click_must_match_real_center_and_no_overlay_in_inputs(setup):
    target, panel = setup.target, vp.Panel(E2)
    panel.mouse(LEFT, 168, 216, 0, target)
    assert panel.click is None
    panel.waiting = True
    for x, y in [(30, 180), (800, 216), (165, 500)]:
        panel.mouse(LEFT, x, y, 0, target)
        assert panel.click is None
    panel.mouse(LEFT, 168, 216, 0, target)
    assert panel.click == (168, 216)
    blank = image() * 0
    panel.show(SimpleNamespace(pair=lambda: (blank, blank)), setup)
    assert not blank.any()
    for i, frame in enumerate([blank]*12 + [image(135)]*12 + [image(120)]*12):
        match = target.update(i / 10, frame)
        ok = panel.eligible(target, match)
        if i < 34:
            assert not ok
    assert ok and panel.bound[1] == BOX
    assert not panel.publish(match, {"latency_ms": 7.})
    assert panel.preview is match and panel.confirmed is None


def test_early_click_on_yellow_box_waits_for_the_stable_measured_box(setup):
    target, panel = setup.target, vp.Panel(E2)
    panel.waiting = True
    frame = image()
    assert target.update(0., frame) is None
    panel.show(SimpleNamespace(pair=lambda: (frame, frame)), setup)
    panel.mouse(LEFT, 125, 180, 0, target)
    assert panel.click == (125, 180) and panel.clicked_box == ("red", BOX)
    for i in range(1, 11):
        match = target.update(i / 10, frame)
        assert panel.eligible(target, match) == (i == 10)
    assert panel.bound is match and match[1] == BOX
    assert not panel.claim(match)
    assert not panel.claim(None)


@pytest.mark.parametrize("cancel", ["right", "timeout", "blackout", "multiple", "missing", "move", "outside"])
def test_enter_cannot_survive_cancellation_or_late_inference(setup, cancel):
    panel, target, frame = vp.Panel(E2), setup.target, image()
    panel.waiting = True
    cams = Mock()
    cams.pair.return_value = frame, frame
    for tick in range(11):
        match = target.update(tick / 10, frame)
    assert match is not None
    panel.show(cams, setup)
    panel.mouse(LEFT, 150, 200, 0, target)
    assert panel.eligible(target, match)
    prediction = {"latency_ms": 5.}
    panel.publish(match, prediction)
    panel.show(cams, setup)
    panel.authorize()
    assert panel.confirmed is match
    if cancel == "right":
        panel.mouse(RIGHT, 150, 200, 0, target)
    elif cancel == "timeout":
        cams.pair.side_effect = TimeoutError()
        assert panel.fresh_pair(cams) is None
    elif cancel == "blackout":
        cams.pair.side_effect = TimeoutError()
        panel.show(cams, setup)
        assert not cv2.imshow.call_args.args[1][:480].any()
    else:
        other = {"multiple": image(y=50)+image(y=210), "missing": frame*0,
                 "move": image(130), "outside": image(y=40)}[cancel]
        assert not panel.eligible(target, target.update(1.1, other))
    assert not panel.publish(match, prediction)
    panel.authorize()
    assert panel.preview is panel.confirmed is panel.click is None
    assert not panel.claim(match)


def test_click_callback_and_version_are_recorded_before_approach(monkeypatch, setup, tmp_path, box_station, version):
    setup.task = {"selected_cameras": {name: {"serial": name} for name in vp.CAMERAS}}
    setup.verify_camera_ids = Mock()
    cams = Mock()
    cams.pair.return_value = image(), image()
    monkeypatch.setattr(vp, "PROJECT", tmp_path)
    monkeypatch.setattr(vp, "model_info", Mock(return_value={}))
    monkeypatch.setattr(vp.shutil, "disk_usage", lambda _: SimpleNamespace(free=10*1024**3))
    monkeypatch.setattr(vp, "camera_session", lambda _: nullcontext(cams))
    monkeypatch.setattr(vp, "run_pick", Mock())
    for name in ("namedWindow", "destroyAllWindows", "setMouseCallback", "waitKey", "getWindowProperty"):
        monkeypatch.setattr(cv2, name, Mock(return_value=1))
    vp.execute(setup, SimpleNamespace(pick_ensemble_steps=16, pick_phase_filter=False), f"roll-jepa-{version}")
    panel = vp.run_pick.call_args.args[3]
    cv2.setMouseCallback.assert_called_once_with(vp.WINDOW, panel.mouse, setup.target)
    folder = vp.run_pick.call_args.args[-1]
    config = json.loads((folder / "config_snapshot.json").read_text())
    assert (config["model_version"], config["target_selection"], config["horizon"]) == (version.upper(), "click", 16)


@pytest.mark.parametrize("confirmed", [True, False])
def test_final_recheck_can_revoke_enter_and_only_measured_box_reaches_rollout(
        monkeypatch, setup, tmp_path, bound_box, version, confirmed):
    panel, cams, arm = vp.Panel(f"roll-jepa-{version}"), Mock(), Mock()
    arm.joints.msg = [0.] * 6
    arm.gripper_width_mm.return_value = 40.
    setup.task = dict(bound_box, selected_cameras={})
    setup.guard = SimpleNamespace(bounds=np.zeros((6, 2)), done=True, events={"p5": 2408},
                                  p5_at_trigger={"position_error_mm": 5.934, "orientation_error_deg": 3.889})
    link = SimpleNamespace(pick_ensemble_steps=16, pick_phase_filter=False)
    control = Mock(report={"confirmed": confirmed})
    control.attached.return_value = nullcontext()
    monkeypatch.setattr(vp, "piper_session", Mock(return_value=nullcontext(arm)))
    monkeypatch.setattr(vp, "approach", Mock())
    monkeypatch.setattr(vp, "infer_once", Mock(return_value={"latency_ms": 4.}))
    monkeypatch.setattr(vp, "rollout", Mock())
    frame = image()
    cams.pair.return_value = (frame, frame)
    cams.latest = {}
    ticks = iter(range(18))

    def poll():
        tick = next(ticks)
        cams.latest[vp.CAMERAS[0]] = (tick / 10, frame)
        if tick in (11, 14):
            panel.show(cams, setup)
            panel.mouse(LEFT, 140 + tick, 207, 0, setup.target)
        if tick in (12, 15):
            panel.show(cams, setup)
            panel.authorize()
            assert panel.confirmed is setup.target.locked
        if tick == 13:
            # The operator cancels after Enter while the last pre-motion checks run.
            panel.mouse(RIGHT, 151, 207, 0, setup.target)
            assert panel.confirmed is None

    arm.poll.side_effect = poll
    with vp.record_run(tmp_path, task="pick_from_table", config={}):
        vp.run_pick(setup, cams, link, panel, control, vp.box_cycle.verify_box_binding, tmp_path)
    assert vp.piper_session.call_args.args == ("can1",)
    vp.piper_session.call_args.kwargs["verify_binding"]()
    vp.rollout.assert_called_once()
    assert vp.rollout.call_args.args[2:6] == (BOX, link, "roll-jepa", 16)
    report = json.loads((tmp_path / "result.json").read_text())
    outcome = "p5_reached" if confirmed else "hold_unconfirmed"
    assert report["outcome"] == outcome and report["model_version"] == version.upper()
    log = (tmp_path / "console.log").read_text()
    assert " | WARNING | 放行前目标发生变化" in log
    assert log.count(" | INFO | P5 到位触发 · 第 2408 拍 · XYZ 距离 5.934 mm") == 1
    assert "3.889°（仅记录）" in log
    level, status = ("INFO", "已确认") if confirmed else ("ERROR", "未确认")
    assert f" | {level} | 取盒验证结束 · {panel.policy} · {outcome} · 原位保持{status}" in log
    assert log.count("取盒验证结束") == 1 and "\x1b" not in log
    assert report["p5_position_radius_mm"] == 6.
    assert report["p5_at_trigger"] == setup.guard.p5_at_trigger
    assert report["events"]["p5"] == 2408
    control.request.assert_called_once()
    assert report["checkpoint"] == str(vp.roll_jepa.checkpoint(vp.PROJECT, "pick", version))
    assert report["operator_click_xy_px"] == [154, 207] and report["goal_xyxy_px"] == list(BOX)
    assert report["target_selection"] == "click" and not panel.waiting
