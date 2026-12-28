"""Physical GUI protocol on a virtual arm only."""
import io
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import deploy, grid_station, hardware, slots, post_press
from .motion import Gates, workspace
from .policy_io import PAIR, ga, tool_xyz
from .test_pick_survey import side_calibration
from .test_startup import simulate_startup_jaw, virtual_station


@pytest.fixture(scope="module")
def bench():
    # Camera fixtures only. Device feedback and targets come from the virtual arm.
    run = deploy.ROOT / "runs/20261219T104553110985Z_single"
    if not run.exists():
        pytest.skip("缺少双相机测试画面")
    sides = [cv2.imread(str(run / (name+"_side.png"))) for name in ("before_lift", "lift")]
    images = [cv2.imread(str(run / (name+"_verified_0_wrist.png"))) for name in ("source", "dest")]
    images.extend([images[1], cv2.imread(str(run / "final_wrist.png"))])
    return deploy.live_setup(), run, (images, sides)


def station(bench, tmp_path, monkeypatch, fault="already", *, initial=None):
    setup, run, photos = bench
    live = deploy.PickSurvey(PAIR, ga.read(run / "observation/camera_intrinsics.json"), side_calibration())
    plant, calls = virtual_station((setup, live, None, photos), tmp_path / "fake", monkeypatch,
                                   fault=fault, initial=initial)
    simulate_startup_jaw(plant, calls)
    original = deploy.legacy.register

    def register(rig, device, out):
        rig.out = out
        original(rig, device, out)
        folder = run / "observation"
        wrist = cv2.cvtColor(cv2.imread(str(folder / "wrist_original.png")), cv2.COLOR_BGR2RGB)
        side = cv2.cvtColor(cv2.imread(str(run / "survey_side_original.png")), cv2.COLOR_BGR2RGB)
        live.register(wrist, side, ga.read(folder / "frame.json")["T_base_flange"], out)

    monkeypatch.setattr(deploy.legacy, "register", register)
    monkeypatch.setattr(deploy, "offline", lambda *a, **kw: pytest.fail("offline rollout"))
    plant.enable_at_rest = lambda *args: calls.append("enable")
    plant.close = lambda: calls.append("close") or []
    monkeypatch.setattr(grid_station, "signal", deploy.signal)
    monkeypatch.setattr(grid_station, "os", SimpleNamespace(getppid=lambda: 12345))
    monkeypatch.setattr(ga, "load", lambda: calls.append("load") or setup.actor)
    return plant, calls


def test_survey_refresh_then_click_reuses_lease_and_actor(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch)
    move_tcp = plant.move_tcp
    down = []

    def check_timeout(target, speed, **kwargs):
        if target[2] == .236:
            down.append((kwargs["timeout_s"], kwargs["tolerance_m"]))
        return move_tcp(target, speed, **kwargs)

    monkeypatch.setattr(plant, "move_tcp", check_timeout)
    # Simulate one off-axis feedback sample during the open-jaw ascent.
    read = hardware.Live.read
    shifted = False

    def withdrawal_feedback(adapter):
        nonlocal shifted
        state = read(adapter)
        if plant.released and not shifted and .259 < plant.p[2] < .262:
            state.pose[:2] += adapter.reg.axis[1] - tool_xyz(state.pose)[:2] + [.0016, 0.]
            shifted = True
        return state

    monkeypatch.setattr(hardware.Live, "read", withdrawal_feedback)

    def wait(rig, out):
        assert rig is plant and rig.survey.inventory_only
        assert ga.read(out / "complete.json")["status"] == "inventory_completed"
        assert not plant.jaws and not plant.poses
        calls.append("wait")
        if calls.count("wait") == 1:
            return "inventory", ()
        return "single", ("AF5", "BF3")

    monkeypatch.setattr(grid_station, "_wait", wait)
    monkeypatch.setattr(deploy, "gui_confirm", lambda *_: pytest.fail("unexpected dialog"))
    grid_station.run(12345)
    assert calls == ["read", "enable", "jaw", "settle", "register", "load", "wait",
                     "register", "wait", "close"]
    assert plant.released and shifted
    assert down == [(15., .001)]
    assert plant.config["arm"]["place_approach_timeout_s"] == 3.
    entry = deploy.startup.plan(plant.config, (plant.p, plant.q, plant.w),
                                dict(bench[0].profile, grid_startup=True))
    assert entry["targets"] and entry["speed_percent"] == 10
    out, = tmp_path.glob("*_single")
    assert ga.read(out / "complete.json")["press_executed"]
    assert 3 not in plant.camera_views
    evidence = out / "pick_evidence"
    assert (evidence / "before_release.png").exists()
    for name in ("after_release", "retreat", "press_down", "press_retreat", "reopen_after_press"):
        assert not (evidence / f"{name}.png").exists()
        assert "verified_feedback" in ga.read(evidence / f"{name}.json")
    assert not (out / "offline").exists() and (out / "contact/result.json").is_file()
    assert not (out / "rack_drift.json").exists()
    assert ga.read(out / "clearance.json")["profile"]["rack_batch"]["live_checked"]
    assert ga.read(out / "io.json")["held_width_m"] == .00581
    assert "initial_open" not in ga.read(out / "complete.json")["events"]
    assert "initial_open" not in (out / "live.jsonl").read_text()
    assert not (out / "survey.json").exists() and not (out / "entry.json").exists()
    assert plant.jaws == [.0051, .012, 0., .010]
    latest = sorted(tmp_path.glob("*_inventory"))[-1]
    assert (out / "inventory.json").stat().st_mtime_ns == (latest / "inventory.json").stat().st_mtime_ns
    assert ga.read(out / "operator.json")["inventory_run"] == latest.name


def test_auto_return_then_cancel_does_not_grasp(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch, fault="")

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(grid_station, "_wait", stop)
    with pytest.raises(KeyboardInterrupt):
        grid_station.run(12345)
    assert calls == ["read", "enable", "jaw", "settle", "move", "register", "load", "close"]
    assert not plant.jaws and not plant.poses and plant.hold_requests == 1


def test_open_withdrawal_tolerance_only_applies_to_feedback():
    cfg, _, _ = deploy.live.settings()
    p = np.array([.316, -.074, .258, np.pi, 0., -np.pi/2])
    reg = SimpleNamespace(axis=np.array([[.3, .08], tool_xyz(p)[:2]]), down=p[3:],
                          xy_min=[.2, -.2], xy_max=[.4, .2], rack_xyz=tool_xyz,
                          carry_m=.279, align_m=.257)
    gate = Gates(started=True, source_checked=True, closed=True, lifted=True, transport=True,
                 arrived=True, dest_checked=True, withdrawal_tol_m=cfg["arm"]["motion_position_tolerance_m"])
    p[0] += .0016
    with pytest.raises(ValueError, match="Outside destination axis"):
        workspace(p, reg, gate, measured=True)
    gate.released = True
    workspace(p, reg, gate, measured=True)
    with pytest.raises(ValueError, match="Outside destination axis"):
        workspace(p, reg, gate)
    p[0] += .0005
    with pytest.raises(ValueError, match="2.100 mm > 2 mm"):
        workspace(p, reg, gate, measured=True)


@pytest.mark.parametrize("fault", ["", "width", "contact"])
def test_after_press_returns_without_another_jaw_command(bench, tmp_path, monkeypatch, fault):
    cfg = bench[0].cfg
    q = np.array(cfg["survey_seed"]["joint_rad"])
    q[2] += .021
    initial = ga.PiperModel(cfg).fk(q), q, .00581 if fault == "width" else .010
    plant, calls = station(bench, tmp_path, monkeypatch, fault="", initial=initial)
    if fault == "contact":
        msg = plant.get_gripper_status()
        msg.msg.force = -.3
        plant.get_gripper_status = lambda: msg

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(grid_station, "_wait", stop)
    if fault:
        with pytest.raises(ValueError, match="复位状态|接触力"):
            grid_station.run(12345, after_press=("AF5", "BF3"))
        assert "move" not in calls
    else:
        def confirm():
            assert calls[-1] == "register"
            return f"{plant.out.name} confirm_result once\n"

        monkeypatch.setattr(grid_station, "secrets", SimpleNamespace(token_hex=lambda _: "once"))
        monkeypatch.setattr(grid_station, "sys", SimpleNamespace(stdin=SimpleNamespace(readline=confirm)))
        monkeypatch.setattr(grid_station, "select", SimpleNamespace(select=lambda *_: ([1], [], [])))
        with pytest.raises(KeyboardInterrupt):
            grid_station.run(12345, after_press=("AF5", "BF3"))
        assert calls == ["read", "enable", "move", "register", "load", "close"]
        assert ga.read(plant.out / "inventory.json")["A"]["F5"] is True
        assert ga.read(plant.out / "confirmed_inventory.json")["A"]["F5"] is False
        assert ga.read(plant.out / "complete.json")["previous_transfer"]["confirmed_by"] == "operator"
        assert plant.survey.present["B"][grid_station.vision.wrist.NAMES.index("F3")]
    assert not plant.jaws and "jaw" not in calls


@pytest.mark.parametrize("src,dst", [(False, True), (None, True), (False, False)])
def test_result_review_only_on_mismatch_and_no_correction_on_cancel(tmp_path, monkeypatch, src, dst):
    inventory = {"A": {"F5": src}, "B": {"F3": dst}}
    rig = SimpleNamespace(out=tmp_path, survey=SimpleNamespace(inventory=inventory), check=lambda: None)
    pair = ("AF5", "BF3")
    if src is False and dst is True:
        monkeypatch.setattr(grid_station, "_review", lambda *_: pytest.fail("unexpected review"))
        assert grid_station._verify_transfer(rig, pair)["confirmed_by"] == "inventory"
    else:
        monkeypatch.setattr(grid_station, "_review", lambda *_: False)
        with pytest.raises(ValueError, match="未确认"):
            grid_station._verify_transfer(rig, pair)
    assert not (tmp_path / "confirmed_inventory.json").exists()
    assert inventory == {"A": {"F5": src}, "B": {"F3": dst}}


def test_bad_start_never_enables_or_moves(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch, fault="joint_limit")
    with pytest.raises(ValueError, match="限位|法兰反馈不符"):
        grid_station.run(12345)
    assert calls == ["read", "close"] and not plant.jaws


def test_waiting_arm_drift_does_not_trigger_another_return(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch)

    def move_while_selecting(*args):
        plant.p[0] += .01
        return "inventory", ()

    monkeypatch.setattr(grid_station, "_wait", move_while_selecting)
    with pytest.raises(ValueError, match="观察位"):
        grid_station.run(12345)
    assert calls == ["read", "enable", "jaw", "settle", "register", "load", "close"]
    assert not plant.jaws and not plant.poses


@pytest.mark.parametrize("command", ["", "old single AG4 BE4", "now single AA1 BE4",
                                     "now single AG4 BE4", "now inventory", "now single AG4 BE5"])
def test_click_is_bound_to_current_inventory(command, tmp_path, monkeypatch):
    rig = SimpleNamespace(check=lambda: None, survey=SimpleNamespace(
        inventory={"A": {"G4": True}, "B": {"E4": False, "E5": True}}))
    monkeypatch.setattr(grid_station, "sys", SimpleNamespace(stdin=io.StringIO(command)))
    monkeypatch.setattr(grid_station, "select", SimpleNamespace(select=lambda *args: ([1], [], [])))
    args = (rig, tmp_path / "now")
    if command == "now single AG4 BE4":
        assert grid_station._wait(*args) == ("single", PAIR)
    elif command == "now inventory":
        assert grid_station._wait(*args) == ("inventory", ())
    else:
        with pytest.raises(ValueError):
            grid_station._wait(*args)


def test_place_refines_large_stationary_offset_before_opening(bench, tmp_path, monkeypatch):
    plant, _ = station(bench, tmp_path, monkeypatch)
    monkeypatch.setattr(grid_station, "_wait", lambda *_: ("single", ("AF5", "BF3")))
    measure = hardware.wrist_measurement

    def shifted_hole(frame, pose, survey, opts, *, source, verify):
        if source:
            return measure(frame, pose, survey, opts, source=True, verify=verify)
        assert plant.loaded and not plant.released
        xy = slots.locations(survey, survey.pair)[1, :2] + [.0039, 0.]
        gap = np.linalg.norm(xy - tool_xyz(pose)[:2])
        return dict(xy_m=xy, pixel_uv=[320., 220.], error_m=gap, verify=verify)

    monkeypatch.setattr(hardware, "wrist_measurement", shifted_hole)
    grid_station.run(12345)
    report = ga.read(plant.out / "io.json")
    assert plant.released and report["press_executed"]
    checks = report["dest_checks"]
    assert len(checks) >= 3 and all(not row["aligned"] for row in checks[:-1])
    assert max(checks[-1]["residuals_m"]) <= .001 and checks[-1]["aligned"]
    assert report["dest_fine"]["fine_rounds"] == len(checks) - 1
    assert all(r["command_m"] <= .0012 + 1e-12 for r in report["dest_fine"]["fine_responses"])
    result = ga.read(plant.out / "complete.json")
    assert result["events"]["dest_verified"] == result["events"]["release"] == report["verified_step"]


@pytest.mark.parametrize("fault", ["moving", "outside", "cancel", "drift", "no_hold"])
def test_press_review_refuses_unsafe_or_cancelled_retreat(tmp_path, fault):
    pose = np.array([.315, -.073, .237025, np.pi, 0., 0.])
    goal = pose.copy()
    goal[2] = .236
    if fault == "outside":
        pose[2] = .240
    post = dict(offset=np.array([0., 0., .113]), axis=goal, angle_tol=.02, xy=goal[:2],
                floor=.220, ceiling=.275, pos_tol=.002)
    status = SimpleNamespace(msg=SimpleNamespace(motion_status=int(fault == "moving")))
    driver = SimpleNamespace(robot=SimpleNamespace(get_arm_status=lambda: status),
                             wait_for_joints_still=lambda: None)
    device = SimpleNamespace(arm=SimpleNamespace(driver=driver), hold=lambda: dict(requested=fault != "no_hold"))
    state = SimpleNamespace(pose=pose)
    def review(check, target, actual):
        assert fault in ("drift", "cancel")
        if fault == "drift":
            status.msg.motion_status = 1
        return fault != "cancel"

    adapter = SimpleNamespace(dev=device, rig=SimpleNamespace(review_press=review), report={},
                              check=lambda: None, read=lambda: state, stationary=lambda _: state,
                              record=lambda *a, **kw: None)
    with pytest.raises(ValueError):
        post_press._review_press(adapter, None, post, goal, tmp_path)
    assert not adapter.report.get("operator_confirmed_seated")


@pytest.mark.parametrize("force", [None, np.nan])
def test_reset_review_rejects_invalid_force_before_prompt(force):
    driver = SimpleNamespace(wait_for_joints_still=lambda: None)
    dev = SimpleNamespace(hold=lambda: {"requested": True}, arm=SimpleNamespace(driver=driver))
    adapter = SimpleNamespace(dev=dev, check=lambda: None, report={"empty_reset": {}},
                              read=lambda: SimpleNamespace(force=force))
    with pytest.raises(ValueError, match="力反馈无效"):
        post_press._review_reset(adapter, None, None)


@pytest.mark.parametrize("persistent", [False, True])
def test_reset_review_rechecks_feedback_without_more_commands(bench, tmp_path, monkeypatch, persistent):
    plant, _ = station(bench, tmp_path, monkeypatch)
    feedback = plant.pick_feedback
    replies = []

    def noisy_reset():
        row = feedback()
        if plant.released and plant.w == .010 and (persistent or not replies):
            row["force_n"] = -.12
        return row

    def confirm():
        replies.append(plant.w)
        return f"{plant.out.name} confirm_reset once\n"

    monkeypatch.setattr(plant, "pick_feedback", noisy_reset)
    monkeypatch.setattr(grid_station, "_wait", lambda *_: ("single", ("AF5", "BF3")))
    monkeypatch.setattr(grid_station, "secrets", SimpleNamespace(token_hex=lambda _: "once"))
    monkeypatch.setattr(grid_station, "sys", SimpleNamespace(stdin=SimpleNamespace(readline=confirm)))
    monkeypatch.setattr(grid_station, "select", SimpleNamespace(select=lambda *_: ([1], [], [])))
    if persistent:
        with pytest.raises(post_press.insert.EmptyResetTimeout):
            grid_station.run(12345)
        assert not (plant.out / "complete.json").exists()
    else:
        grid_station.run(12345)
        assert ga.read(plant.out / "complete.json")["operator_confirmed_reset"]
        assert ga.read(plant.out / "io.json")["empty_reset"]["consecutive"] >= 5
    assert replies == [.010]
    assert plant.jaws == [.0051, .012, 0., .010] and len(plant.vertical_moves) == 2


def test_press_timeout_review_retracts_without_second_descent(bench, tmp_path, monkeypatch):
    plant, _ = station(bench, tmp_path, monkeypatch)
    monkeypatch.setattr(grid_station, "_wait", lambda *_: ("single", ("AF5", "BF3")))
    monkeypatch.setattr(grid_station, "secrets", SimpleNamespace(token_hex=lambda _: "once"))
    original = plant.move_tcp
    stops = []

    def short_press(target, speed, **kwargs):
        if target[2] == .236:
            stop = target.copy()
            stop[2] += .001025
            original(stop, speed, **kwargs)
            stops.append((plant.p.copy(), plant.hold_requests))
            raise post_press.TCPArrivalTimeout("simulated press timeout")
        assert len(stops) == 1 and target[2] > stops[0][0][2]
        np.testing.assert_allclose(target[:2], stops[0][0][:2], atol=1e-9)
        return original(target, speed, **kwargs)

    def confirm():
        assert plant.hold_requests == stops[0][1] + 1 and plant.w == 0.
        return f"{plant.out.name} confirm_press once\n"

    monkeypatch.setattr(plant, "move_tcp", short_press)
    monkeypatch.setattr(grid_station, "sys", SimpleNamespace(stdin=SimpleNamespace(readline=confirm)))
    monkeypatch.setattr(grid_station, "select", SimpleNamespace(select=lambda *_: ([1], [], [])))
    grid_station.run(12345)
    result = ga.read(plant.out / "complete.json")
    assert result["operator_confirmed_seated"] and result["press_retracted"]
    assert not result["press_executed"] and not result["seating_verified"]
    assert plant.jaws == [.0051, .012, 0., .010] and len(plant.vertical_moves) == 2
    assert ga.read(plant.out / "post_press/motion_failure.json")["step"] == "press_down"
    assert (plant.out / "post_press/review_retreat.json").is_file()


def test_pick_has_no_open_or_width_gate(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch)
    def choose(*args):
        plant.w = .013  # Outside both the old 12 mm limit and the 10 ± 1 mm check.
        monkeypatch.setattr(deploy.legacy, "start_sample", lambda *a: pytest.fail("second startup"))
        monkeypatch.setattr(deploy.startup, "plan", lambda *a: pytest.fail("second entry"))
        return "pick", ("AF5", "BF3")

    monkeypatch.setattr(grid_station, "_wait", choose)
    monkeypatch.setattr(deploy, "gui_confirm", lambda msgs, phrase: calls.append(phrase))
    grid_station.run(12345)
    out, = tmp_path.glob("*_pick")
    assert calls.count("jaw") == calls.count("register") == 1
    assert "RUN STREAM PICK AF5 BF3" in calls
    assert plant.jaws == [.0051] and plant.loaded and not plant.released
    assert ga.read(out / "complete.json")["lift_confirmed"]
    assert not (out / "offline").exists()


@pytest.mark.parametrize("reply", ["old confirm_lift current", "now confirm_lift old", "timeout"])
def test_lift_review_rejects_stale_or_late_reply(tmp_path, monkeypatch, reply):
    marks = SimpleNamespace(pair=PAIR, shift=(0., 0.))
    rig = SimpleNamespace(out=tmp_path / "now", survey=SimpleNamespace(marks=marks))
    monkeypatch.setattr(grid_station, "secrets", SimpleNamespace(token_hex=lambda _: "current"))
    monkeypatch.setattr(grid_station, "sys", SimpleNamespace(stdin=io.StringIO(reply)))
    checks = []

    def wait(*args):
        return ([] if reply == "timeout" else [1], [], [])

    monkeypatch.setattr(grid_station, "select", SimpleNamespace(select=wait))
    times = iter([0, 1, 31])
    monkeypatch.setattr(grid_station, "time", SimpleNamespace(monotonic=lambda: next(times)))
    with pytest.raises(TimeoutError if reply == "timeout" else ValueError):
        grid_station._review_lift(rig, lambda: checks.append(True))
    assert len(checks) == (2 if reply == "timeout" else 1)


@pytest.mark.parametrize("reply", ["confirm", "lost_grip", "cancel"])
def test_review_when_side_image_unchanged(bench, tmp_path, monkeypatch, reply):
    plant, _ = station(bench, tmp_path, monkeypatch)
    plant.fault = "no_lift"
    monkeypatch.setattr(grid_station, "_wait", lambda *_: ("single", ("AF5", "BF3")))
    monkeypatch.setattr(grid_station, "secrets", SimpleNamespace(token_hex=lambda _: "current"))

    def answer():
        assert plant.loaded and not plant.released
        if reply == "lost_grip":
            plant.fault = "weak"
        return "" if reply == "cancel" else f"{plant.out.name} confirm_lift current\n"

    monkeypatch.setattr(grid_station, "sys", SimpleNamespace(stdin=SimpleNamespace(readline=answer)))
    monkeypatch.setattr(grid_station, "select", SimpleNamespace(select=lambda *_: ([1], [], [])))
    if reply == "confirm":
        grid_station.run(12345)
        assert plant.released and ga.read(plant.out / "complete.json")["press_executed"]
        assert ga.read(plant.out / "io.json")["lift_confirmation"] == "operator"
    else:
        reason = "gripping force" if reply == "lost_grip" else "复核已取消"
        with pytest.raises(ValueError, match=reason):
            grid_station.run(12345)
        assert not plant.released and ga.read(plant.out / "failure_hold.json")["requested"]
        assert not ga.read(plant.out / "io.json").get("lift_confirmed")
    assert not ga.read(plant.out / "shaft.json")["detected"]


@pytest.mark.parametrize("shift_m", [.0028, .004])
def test_selected_pair_uses_current_rack_coordinates(bench, tmp_path, monkeypatch, shift_m):
    from .vision import rgb
    plant, calls = station(bench, tmp_path, monkeypatch)
    pair = ("AF5", "BF3")

    def select(rig, out):
        monkeypatch.setattr(rgb, "selected_pixel", lambda *a: pytest.fail("D415 recheck"))
        monkeypatch.setattr(rgb, "side_registration", lambda *a: pytest.fail("second D415 survey"))
        monkeypatch.setattr(deploy.legacy, "register", lambda *a: pytest.fail("second rack survey"))
        for rack in "AB":
            rig.survey.poses[rack][0, 3] += shift_m
        return "pick", pair

    def checked(setup, rig, device, out, dry, reg, profile, preview, *args, **kwargs):
        assert reg.pair == pair and profile["rack_batch"]["live_checked"]
        assert reg.valid_slot(0, reg.centres[0])
        assert not reg.valid_slot(0, reg.centres[0] + [.012545, 0])
        assert len(preview) and (out / "contact/result.json").exists()
        raise KeyboardInterrupt

    monkeypatch.setattr(grid_station, "_wait", select)
    monkeypatch.setattr(deploy, "gui_confirm", lambda *args: None)
    monkeypatch.setattr(deploy, "stream_cycle", checked)
    with pytest.raises(KeyboardInterrupt):
        grid_station.run(12345)
    out, = tmp_path.glob("*_pick")
    report = ga.read(out / "clearance.json")
    assert report["pair"] == list(pair)
    assert not (out / "rack_drift.json").exists()
    assert calls.count("register") == 1 and not plant.poses
