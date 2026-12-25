"""Physical GUI protocol on a virtual arm only."""
import io
from types import SimpleNamespace

import cv2
import pytest

from . import deploy, grid_station
from .policy_io import PAIR, ga
from .test_live import bench
from .test_startup import simulate_startup_jaw, virtual_station


def station(bench, tmp_path, monkeypatch, fault="already"):
    setup, survey, start, photos = bench
    run = deploy.ROOT / "runs/20261219T095326240713Z_single"
    sides = [cv2.imread(str(run / (name+"_side.png"))) for name in ("before_lift", "lift")]
    live = deploy.PickSurvey(PAIR, ga.read(ga.A / "wrist_d435.intrinsics.json"),
                             ga.read(ga.A / "side_d415.intrinsics.json"))
    plant, calls = virtual_station((setup, live, start, (photos[0], sides)),
                                   tmp_path / "fake", monkeypatch, fault=fault)
    simulate_startup_jaw(plant, calls)
    original = deploy.legacy.register

    def register(rig, device, out):
        original(rig, device, out)
        folder = run / "observation"
        wrist = cv2.cvtColor(cv2.imread(str(folder / "wrist_original.png")), cv2.COLOR_BGR2RGB)
        side = cv2.cvtColor(cv2.imread(str(run / "survey_side_original.png")), cv2.COLOR_BGR2RGB)
        live.register(wrist, side, ga.read(folder / "frame.json")["T_base_flange"], out)

    monkeypatch.setattr(deploy.legacy, "register", register)
    monkeypatch.setattr(deploy, "offline", lambda *a, **kw: pytest.fail("offline rollout"))
    monkeypatch.setattr(ga, "recorded", lambda out: (survey, setup.ref))
    monkeypatch.setattr(deploy, "reference_views", lambda ref: setup.references)
    plant.enable_at_rest = lambda *args: calls.append("enable")
    plant.close = lambda: calls.append("close") or []
    monkeypatch.setattr(grid_station, "signal", deploy.signal)
    monkeypatch.setattr(grid_station, "os", SimpleNamespace(getppid=lambda: 12345))
    monkeypatch.setattr(ga, "settings", lambda: (None, setup.opts, setup.profile, setup.cfg, None))
    monkeypatch.setattr(ga, "load", lambda: calls.append("load") or setup.actor)
    return plant, calls


def test_survey_refresh_then_click_reuses_lease_and_actor(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch)

    def wait(rig, out):
        assert rig is plant and rig.survey.inventory_only
        assert ga.read(out / "complete.json")["status"] == "inventory_completed"
        assert not plant.jaws and not plant.poses
        calls.append("wait")
        if calls.count("wait") == 1:
            return "inventory", ()
        return "single", PAIR

    monkeypatch.setattr(grid_station, "_wait", wait)
    monkeypatch.setattr(deploy, "gui_confirm", lambda *_: pytest.fail("unexpected dialog"))
    grid_station.run(12345)
    assert calls == ["load", "read", "enable", "jaw", "settle", "register", "wait",
                     "register", "wait", "close"]
    assert plant.released
    out, = tmp_path.glob("*_single")
    assert ga.read(out / "complete.json")["press_executed"]
    assert not (out / "offline").exists() and (out / "contact/result.json").is_file()
    assert ga.read(out / "rack_drift.json")["report_only"]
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
    assert calls == ["load", "read", "enable", "jaw", "settle", "move", "register", "close"]
    assert not plant.jaws and not plant.poses and plant.hold_requests == 1


def test_bad_start_never_enables_or_moves(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch, fault="joint_limit")
    with pytest.raises(ValueError, match="限位|法兰反馈不符"):
        grid_station.run(12345)
    assert calls == ["load", "read", "close"] and not plant.jaws


def test_waiting_arm_drift_does_not_trigger_another_return(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch)

    def move_while_selecting(*args):
        plant.p[0] += .01
        return "inventory", ()

    monkeypatch.setattr(grid_station, "_wait", move_while_selecting)
    with pytest.raises(ValueError, match="观察位"):
        grid_station.run(12345)
    assert calls == ["load", "read", "enable", "jaw", "settle", "register", "close"]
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


def test_pick_has_no_open_or_width_gate(bench, tmp_path, monkeypatch):
    plant, calls = station(bench, tmp_path, monkeypatch)
    def choose(*args):
        plant.w = .013  # Outside both the old 12 mm limit and the 10 ± 1 mm check.
        monkeypatch.setattr(deploy.legacy, "start_sample", lambda *a: pytest.fail("second startup"))
        monkeypatch.setattr(deploy.startup, "plan", lambda *a: pytest.fail("second entry"))
        return "pick", PAIR

    monkeypatch.setattr(grid_station, "_wait", choose)
    monkeypatch.setattr(deploy, "gui_confirm", lambda msgs, phrase: calls.append(phrase))
    grid_station.run(12345)
    out, = tmp_path.glob("*_pick")
    assert calls.count("jaw") == calls.count("register") == 1
    assert "RUN STREAM PICK AG4" in calls
    assert plant.jaws == [.0051] and plant.loaded and not plant.released
    assert ga.read(out / "complete.json")["lift_confirmed"]
    assert not (out / "offline").exists()


@pytest.mark.parametrize("shift_m", [.0028, .004])
def test_selected_pair_uses_cached_fields_and_only_reports_drift(bench, tmp_path, monkeypatch, shift_m):
    from .vision import rgb
    plant, calls = station(bench, tmp_path, monkeypatch)
    pair = ("AF5", "BF3")

    def select(rig, out):
        monkeypatch.setattr(rgb, "selected_pixel", lambda *a: pytest.fail("D415 recheck"))
        monkeypatch.setattr(rgb, "side_registration", lambda *a: pytest.fail("second D415 survey"))
        monkeypatch.setattr(deploy.legacy, "register", lambda *a: pytest.fail("second rack survey"))
        rig.survey.poses["A"][0, 3] += shift_m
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
    report = ga.read(out / "rack_drift.json")
    assert report["report_only"] and not report["absolute_ok"]
    assert report["selected"]["pair"] == list(pair) and not report["selected"]["absolute_ok"]
    assert not report["relative_ok"] and not report["selected"]["relative_ok"]
    assert calls.count("register") == 1 and not plant.poses
