"""Offline integration. No SDK factory, network, real camera, or CAN connection."""
from __future__ import annotations

from contextlib import nullcontext
import io
import json
from types import SimpleNamespace as Obj
import time

import cv2
import numpy as np
import pytest

from . import deploy, hardware, review
from .policy_io import Reading, Registration, ga
from .sensing import clearance
from .replay import A, frames, pair_frames, schedule, table, times
from tube_sorting.common.workflow.types import RobotSnapshot


def message(data, delay=0.):
    return Obj(timestamp=time.time()-delay, msg=data)


def load_images():
    w, s, states = map(table, ("wrist_d435.frames", "side_d415.frames", "arm_state"))
    seq = schedule(states, times(w), times(s))["pick"]
    sel = [seq[39], seq[68]]
    pairs = pair_frames(sel, w, s, states)
    ids = [pairs[i]["side_index"] for i in sel]
    side = frames("side_d415", set(ids))
    wrist = [cv2.imread(str(A / name)) for name in (
        "hover/pick/vision/fine_aligned/raw.png", "upright/upright_view/current/wrist_original.png",
        "insert/pick_evidence/before_release.png", "insert/pick_evidence/lift_after_release.png")]
    return wrist, [cv2.cvtColor(side[i], cv2.COLOR_RGB2BGR) for i in ids]


class Plant:
    """A minimal V4 stand-in following the issued references. Image data are recorded."""
    backend = "test_double"
    def __init__(self, out, setup, start, survey, photos):
        self.config, self.out, self.survey = setup.cfg, out, survey
        self.q, self.p, self.w = start.q.copy(), start.pose.copy(), start.width
        self.model = ga.PiperModel(self.config)
        self.poses, self.camera_views = [], []
        self.speeds, self.jaws = [10], []
        self.vertical_moves = []
        self.fk = self.model.fk
        self.wrist, self.camera = Obj(serial=self.config["camera"]["serial"]), self
        self.photos = photos
        self.name = ""
        self.moving, self.loaded, self.released, self.fault = False, False, False, ""
        self.driver = self.arm = self.robot = self.gripper = self
        self.guard = Obj(raise_if_failed=self.check)
        self.frame_id = 0

    def check(self):
        if self.fault == "stop":
            raise RuntimeError("stop requested")

    def get_gripper_status(self):
        flags = Obj(voltage_too_low=False, motor_overheating=False, driver_overcurrent=False,
                    driver_overheating=False, sensor_status=False, driver_error_status=False)
        return message(Obj(value=self.w, force=0., foc_status=flags))

    def get_joint_angles(self):
        return message(self.q.copy(), .3 if self.fault == "stale" else 0.)

    def get_tcp_pose(self):
        return message(self.p.copy())

    def get_arm_status(self):
        return message(Obj(arm_status=int(self.fault == "estop"), err_code=0, motion_status=0))

    def set_speed_percent(self, pct):
        assert pct in (10, 20)
        if pct == 20:
            assert self.p[2] >= .277
        self.speeds.append(pct)

    def command_joint_target_nowait(self, q):
        self.poses.append((self.speeds[-1], q.copy()))
        if self.fault != "stuck":
            self.q = q.copy()
            self.p = self.model.fk(q)

    def move_joint(self, goal, pct, *, progress_callback):
        assert not self.loaded and not self.jaws and pct == 10
        before = self.q.copy()
        for u in np.linspace(0., 1., 80):
            self.q = before + u*(goal-before)
            self.p = self.model.fk(self.q)
            progress_callback()

    def wait_for_joints_still(self):
        self.check()

    def move_tcp(self, target, pct, *, linear, keep_vertical, tolerance_m, timeout_s, progress_callback):
        # Only the optional V4 press may invoke this endpoint interface.
        assert self.released and self.w == 0. and pct == 10 and linear and keep_vertical
        self.vertical_moves.append(target[2])
        ik = ga.Transport(self.model, self.config).ik
        pose = self.p.copy()
        for f in np.linspace(0., 1., 13):
            waypoint = np.asarray(target).copy()
            if f < 1.:
                waypoint[:3] = pose[:3] + f*(waypoint[:3]-pose[:3])
            self.q = ik.solve(waypoint, [self.q], continuity_seed=self.q)
            self.p = self.fk(self.q)
            # This ideal MoveL ends exactly at the V4 ceiling. Only remove
            # FK(IK(z)) round-off in the test double, never real feedback.
            assert abs(self.p[2] - waypoint[2]) <= 16 * np.finfo(float).eps
            self.p[2] = waypoint[2]
            progress_callback()
        return self.snapshot()

    def move_gripper(self, width, force, *, grasp=False, tolerance_m):
        assert tolerance_m == .001
        if grasp:
            assert not self.loaded and width == .0051 and force == .3
            assert abs(self.p[2] - .22) <= .0015
            self.loaded = True
            self.w = .00581
        elif self.loaded:
            assert width == .012 and abs(self.p[2] - .257) <= .0015
            self.loaded, self.released = False, True
            self.w = width
        elif self.released:
            assert self.p[2] > .258 and width == (0. if self.jaws[-1] == .012 else .010)
            self.w = width
        else:
            assert not self.jaws and width == .010
            self.w = width
        self.jaws.append(width)

    def pick_feedback(self):
        stamp = time.time()
        good = self.loaded and self.fault != "weak"
        return dict(captured_at=time.monotonic(), tcp_source_s=stamp, gripper_source_s=stamp,
                    flange_pose=self.p.tolist(), width_m=self.w, force_n=-.3 if good else 0.)

    def snapshot(self):
        return RobotSnapshot(self.q.copy(), self.p.copy(), self.w, time.monotonic(),
                             dict.fromkeys(("joint", "tcp", "gripper"), time.time()))

    def hold(self):
        self.hold_requests = getattr(self, "hold_requests", 0) + 1
        return dict(requested=True, simulated=True)

    def verify_pose(self, expected, width=None):
        assert np.linalg.norm(self.p[:3] - expected[:3]) <= .002
        if width is not None:
            assert abs(self.w-width) <= .001
        return self.snapshot()

    def capture(self):
        self.frame_id += 1
        return Obj(color=np.zeros((30, 40, 3), np.uint8), timestamp=time.monotonic(),
                   source_frame_number=self.frame_id)

    def next_pair(self):
        self.frame_id += 1
        j = 0 if self.p[1] > 0 else (3 if self.released else (2 if self.p[2] < .25 else 1))
        self.camera_views.append(j)
        wrist = self.photos[0][j]
        if self.fault == "no_be4" and j == 1:
            wrist = np.zeros_like(wrist)
        if self.fault == "no_ag4" and j == 0:
            wrist = np.zeros_like(wrist)
        lifted = self.loaded and self.p[2] > .25 and self.fault != "no_lift"
        ts = time.monotonic()
        return tuple(Obj(color=rgb, timestamp=ts, source_frame_number=self.frame_id,
                         source_timestamp_ms=time.time()*1000) for rgb in (wrist, self.photos[1][int(lifted)]))


@pytest.fixture(scope="module")
def bench(tmp_path_factory, recording):
    out = tmp_path_factory.mktemp("v4_replay")
    setup = deploy.offline(out)
    survey, ref = ga.recorded(out)
    obs = ref["observation"]
    start = Reading(np.asarray(obs["flange_pose_m_rad"]), np.asarray(obs["joint_rad"]), ref["width"], 0.)
    return setup, survey, start, load_images()


def run(bench, out, dry, fault="", *, press=False):
    setup, survey, start, photos = bench
    reg = Registration(survey, setup.ref, start.pose)
    profile = clearance(setup.profile, reg, survey)
    plant = Plant(out, setup, start, survey, photos)
    plant.fault = fault
    result = deploy.stream_cycle(setup, plant, plant, out, dry, reg, profile,
                                 setup.dry_path if dry else setup.single_path,
                                 (start.pose, start.q, start.width), press=press)
    return result, plant


@pytest.mark.parametrize("dry", (True, False))
def test_wall_clock_with_recorded_images(bench, tmp_path, dry):
    result, plant = run(bench, tmp_path, dry)
    report = ga.read(tmp_path / "io.json")
    assert result["motion"]["ticks"] == len(plant.poses)
    assert result["steps"] == (497 if dry else 389) and result["hold"]["requested"]
    assert result["release_command_sent"] is (not dry)
    assert not result["seating_verified"]
    assert set(plant.speeds) == {10, 20}
    assert report["timing"]["min_ms"] >= 1000/120-1e-4
    trace = review.read(tmp_path)
    assert result["logging"]["rows"] == len((tmp_path / "live.jsonl").read_text().splitlines())
    assert result["logging"] == ga.read(tmp_path / "log_timing.json")
    assert trace["commands"] == len(plant.poses) and trace["decisions"] == result["steps"]
    assert abs(trace["active_interval_ms"]["peak"]-report["timing"]["max_ms"]) < .0001
    assert trace["planned_pauses_between_commands"] == (0 if dry else 9)
    if dry:
        assert not plant.jaws and (tmp_path / "returned_obs3.json").is_file()
        ga.verify_start(bench[0].cfg, plant.p, plant.q, plant.w)
    else:
        assert plant.jaws == [.010, .0051, .012]
        assert "insert_z_lead_mm" not in trace and "insert_waits" not in report
        assert report["release_verified"] and report["lift_confirmed"]
        assert report["contact"]["outcome"] == "likely_held"
        assert plant.p[2] - report["release_z_m"] >= .015 and not plant.loaded
        assert set(plant.camera_views) == {0, 1, 3}
    print("REPLAY", dry, result["events"], report["timing"])


def test_after_policy_press(bench, tmp_path):
    result, plant = run(bench, tmp_path, False, press=True)
    assert result["steps"] == 389 and result["press_executed"] and not result["seating_verified"]
    assert plant.jaws == [.010, .0051, .012, 0., .010]
    rows = [json.loads(line) for line in (tmp_path / "live.jsonl").read_text().splitlines()]
    verified, opened, withdrawn = [i for i, row in enumerate(rows) if row["kind"] == "event"
                                   and row["name"] in ("dest_verified", "release", "withdrawn")]
    jaw, = [i for i, row in enumerate(rows) if row["kind"] == "jaw_request" and row["width_m"] == .012]
    assert rows[jaw]["trigger"] == "dest_verified" and rows[opened]["demand_mm"] == 12.
    assert verified < jaw < opened < withdrawn < next(i for i, r in enumerate(rows) if r["kind"] == "post_press")
    assert not any(r["kind"] == "command" for r in rows[verified:opened])
    assert not any(r["kind"] == "policy" for r in rows[verified:])
    assert rows[verified]["pose"] == rows[opened]["pose"]
    # Avoid executing the release or the 17 mm withdrawal twice.
    assert len(plant.vertical_moves) == 2
    assert plant.vertical_moves[0] == .236
    assert abs(plant.vertical_moves[1] - .274) < .001
    assert plant.p[2] == plant.vertical_moves[1]


@pytest.mark.parametrize("fault", ("stop", "stale", "estop"))
def test_no_command_on_fault(bench, tmp_path, fault):
    setup, survey, start, photos = bench
    plant = Plant(tmp_path, setup, start, survey, photos)
    reg = Registration(survey, setup.ref, start.pose)
    adapter = hardware.Live(plant, plant, setup.opts, setup.profile, reg, setup.pitch,
                            start, True, io.StringIO())
    plant.fault = fault
    with pytest.raises((ValueError, RuntimeError)):
        adapter.issue(0, start.q, start.pose, 10, lambda s: None)
    assert not plant.jaws and not plant.poses
    adapter.close()


def test_refuse_loaded_motion_after_alignment(bench, tmp_path):
    setup, survey, start, photos = bench
    plant = Plant(tmp_path, setup, start, survey, photos)
    reg = Registration(survey, setup.ref, start.pose)
    adapter = hardware.Live(plant, plant, setup.opts, setup.profile, reg, setup.pitch,
                            start, False, io.StringIO())
    adapter.report["destination_verified"] = True
    low = start.pose.copy()
    low[2] -= .00101
    with pytest.raises(ValueError, match="No arm movement"):
        adapter.issue(0, start.q, low, 10, lambda s: None)
    assert not plant.poses and not plant.jaws
    adapter.close()


@pytest.mark.parametrize("fault", ("stuck", "no_ag4", "weak", "no_lift", "no_be4"))
def test_aborts_without_release_or_recovery(bench, tmp_path, fault):
    setup, survey, start, photos = bench
    plant = Plant(tmp_path, setup, start, survey, photos)
    plant.fault = fault
    reg = Registration(survey, setup.ref, start.pose)
    profile = clearance(setup.profile, reg, survey)
    with pytest.raises((ValueError, RuntimeError)):
        deploy.stream_cycle(setup, plant, plant, tmp_path, False, reg, profile, setup.single_path,
                            (start.pose, start.q, start.width), press=True)
    assert plant.hold_requests == 1
    assert ga.read(tmp_path / "failure_hold.json")["requested"]
    assert not plant.released and not plant.vertical_moves
    assert plant.jaws == ([.010] if fault in ("stuck", "no_ag4") else [.010, .0051])
    if fault == "no_ag4":
        assert 0 in plant.camera_views
        assert abs(plant.p[2] - .240) < .0015
    if fault == "no_be4":
        assert 1 in plant.camera_views and 2 not in plant.camera_views
        assert .255 <= plant.p[2] <= .260
    elif fault == "no_lift":
        assert not ga.read(tmp_path / "shaft.json")["detected"]
    elif fault == "weak":
        assert abs(plant.p[2] - .220) < .0015


def test_staged_cli_with_fake_devices(bench, tmp_path, monkeypatch):
    """Test the dry handoff and once-only claim in a disposable fake station."""
    setup, survey, start, photos = bench
    order = []
    created = []
    def rig_factory(cfg, out):
        plant = Plant(out, setup, start, survey, photos)
        plant.is_set = lambda: False
        plant.session = plant.monitor = nullcontext
        plant.close = lambda: []
        plant.preview = dict(destination_rim_direct=False)
        plant.connect_at_rest = lambda *args, parked: (start.pose, start.q, start.width)
        plant.enable_at_rest = lambda *args: order.append("enable")
        created.append(plant)
        return plant
    def register(rig, device, out):
        assert rig is device
        ga.save(out / "survey.json", dict(test_only=True))
    monkeypatch.setattr(deploy, "RUNS", tmp_path)
    monkeypatch.setattr(deploy, "Rig", rig_factory)
    monkeypatch.setattr(deploy, "PickDevices", lambda *args, cancel_event: cancel_event)
    monkeypatch.setattr(deploy, "binding", lambda: dict(channel="fake", serial=deploy.TUBE_CAN))
    monkeypatch.setattr(deploy.legacy, "register", register)
    monkeypatch.setattr(deploy.legacy, "prompt", lambda phrase: order.append(phrase))
    monkeypatch.setattr(deploy, "signal", Obj(SIGINT=2, SIGTERM=15, SIGHUP=1, signal=lambda *args: None))
    monkeypatch.setattr(deploy, "sys", Obj(stdin=Obj(isatty=lambda: True), stdout=Obj(isatty=lambda: True)))
    first, second = tmp_path / "fake_dry", tmp_path / "fake_single"
    first.mkdir()
    second.mkdir()
    deploy.manual("dry", None, first, setup)
    assert deploy.prior_dry(first.name, setup.code)[1].shape == (497, 6)
    # A change to any bound evidence must block the follow-up.
    proof = first / "returned_obs3.json"
    initial = proof.read_bytes()
    proof.write_bytes(initial + b" ")
    with pytest.raises(ValueError, match="evidence changed"):
        deploy.prior_dry(first.name, setup.code)
    proof.write_bytes(initial)
    deploy.manual("single", first.name, second, setup)
    assert order == ["RUN STREAM DRY AG4 BE4 RETURN OBS3", "enable",
                     "RUN STREAM SINGLE AG4 BE4", "enable"]
    assert not created[0].jaws and created[1].released
    assert ga.read(second / "complete.json")["status"] == "single_completed"
    with pytest.raises(ValueError):
        deploy.prior_dry(first.name, setup.code)


def test_direct_single_cli_without_any_dry_run(bench, tmp_path, monkeypatch):
    from .test_startup import virtual_station

    plant, calls = virtual_station(bench, tmp_path / "virtual", monkeypatch, fault="already")
    del plant.preview

    def rig(cfg, out):
        plant.out = out
        return plant

    def unexpected(*args, **kwargs):
        pytest.fail("Direct single must not read or execute a dry run")

    plant.enable_at_rest = lambda *args: calls.append("enable")
    monkeypatch.setattr(deploy, "Rig", rig)
    monkeypatch.setattr(deploy, "prior_dry", unexpected)
    monkeypatch.setattr(deploy, "return_from_dry", unexpected)
    deploy.main(["single"])
    out, = tmp_path.glob("*_single")
    assert calls == ["RUN STREAM SINGLE AG4 BE4", "read", "register", "enable"]
    assert plant.obs3_first and plant.released and plant.hold_requests == 1
    assert plant.jaws == [.010, .0051, .012] and not plant.vertical_moves
    assert not list(tmp_path.glob("*_dry"))
    for name in ("offline/dry", "high", "return.jsonl", "single.claim"):
        assert not (out / name).exists()
    assert ga.read(out / "operator.json")["prior"] is None
    assert ga.read(out / "contact/result.json")["simulated_release"]
    result = ga.read(out / "complete.json")
    assert result["status"] == "single_completed" and not result["dry"]
    assert result["steps"] == 389 and result["pair"] == ["AG4", "BE4"]
    assert result["release_command_sent"] and not result["press_executed"]
    assert result["events"]["lift"] < result["events"]["over_destination"]
    assert result["events"]["dest_verified"] == result["events"]["release"] == result["events"]["withdrawn"]
    report = ga.read(out / "io.json")
    assert report["release_verified"] and report["release_axis_error_m"] <= .001
    assert not list(out.glob("before_open*"))
    assert (out / "pick_evidence/before_release.png").is_file()
    assert result["evidence"]["shaft.json"] == ga.digest(out / "shaft.json")


def test_direct_single_from_park_stops_at_failed_survey(bench, tmp_path, monkeypatch):
    from .test_startup import virtual_station

    plant, calls = virtual_station(bench, tmp_path, monkeypatch, fault="camera")
    del plant.preview
    with pytest.raises(RuntimeError, match="No new image"):
        deploy.manual("single", None, tmp_path, bench[0])
    assert calls == ["RUN STREAM SINGLE AG4 BE4", "read", "enable", "move", "register"]
    assert not plant.poses and not plant.jaws and plant.hold_requests == 1
    assert not (tmp_path / "complete.json").exists()
