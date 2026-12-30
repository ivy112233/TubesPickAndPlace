"""No device I/O. Exercise the same control loop and HDF5 paths as the workstation."""
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from piperx_capture import __main__ as cli, live, replay_live as hw
from piperx_capture.demo import synthetic_config
from piperx_capture.episode import Take, aligned_views, export
from piperx_capture.replay_control import force_ok
from piperx_capture.replay_plan import GAP_RATE_MM_S, RATE, SPEED, holds, make_plan
from piperx_capture.replay_sim import SimPort, fixture, simulate
from piperx_capture.signals import CAMERAS, GRIP, NS, STATUS, check_mode


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return fixture(tmp_path_factory.mktemp("recorded")/"take")


@pytest.fixture(scope="module")
def plan(source):
    return make_plan(source)


def test_contact_requires_stationary_enabled_gripper():
    t = np.arange(101)*10_000_000
    f = np.full(len(t), -.3)
    on = np.ones(len(t), bool)
    gap = np.full(len(t), 56.)
    assert list(holds(t, gap, f, on)) == [(0, NS, -.3)]
    assert not list(holds(t, gap, f, ~on))
    assert not list(holds(t, gap, -f, on))
    assert not list(holds(t, gap*.01, f, on))
    assert not list(holds(t, gap+np.linspace(0,10,len(t)), f, on))
    assert not list(holds(t[:15], gap[:15], f[:15], on[:15]))


def test_mode_separation():
    check_mode(STATUS, (1,0,0,0), replay=True)
    with pytest.raises(ValueError):
        check_mode(STATUS, (1,0,0,0))
    for values in [(2,11,1,0),(1,0,3,0),(1,4,0,0),(1,0,0,1)]:
        with pytest.raises(ValueError):
            check_mode(STATUS, values, replay=True)
    for status in (0,65):
        with pytest.raises(ValueError):
            check_mode(GRIP, (.056,status,0,-.32), replay=True)


def test_live_rejects_fixture_before_device_access(source, plan, tmp_path, monkeypatch):
    def never(*args, **kwargs):
        pytest.fail("real hardware path reached")
    monkeypatch.setattr(live, "open_rig", never)
    with pytest.raises(ValueError, match="模拟"):
        make_plan(source, live=True)
    with pytest.raises(ValueError):
        hw.execute(plan, tmp_path, dict(synthetic_config(), sim=False))
    for args in (["--fixture","--live"],[str(source),"--live"],["--fixture",str(source)]):
        monkeypatch.setattr(sys, "argv", ["piperx_capture","replay", *args])
        with pytest.raises(ValueError):
            cli.main()


def test_invalid_sources_fail_closed(tmp_path, source):
    path = tmp_path/"bad.h5"
    path.write_bytes(source.read_bytes())
    with h5py.File(path, "r+") as f:
        f.attrs["outcome"] = "pending_review"
    with pytest.raises(ValueError, match="复核"):
        make_plan(path)
    with h5py.File(path, "r+") as f:
        f.attrs["outcome"] = "success"
        d = f["feedback/0x2A8"]
        row = d[2]
        row["rx_mono_ns"] = d[1]["rx_mono_ns"]
        d[2] = row
    with pytest.raises(ValueError, match="连续"):
        make_plan(path)
    with h5py.File(path, "r+") as f:
        del f.attrs["sync_version"]
    with pytest.raises(ValueError, match="旧片"):
        make_plan(path)
    with pytest.raises(ValueError):
        make_plan(source, speed=float("nan"))


def test_native_limit_violation_even_between_grid_samples(tmp_path, source):
    path = tmp_path/"over_limit.h5"
    path.write_bytes(source.read_bytes())
    with h5py.File(path, "r+") as f:
        ds = f["feedback/0x2A6"]
        assert 1 not in f["alignment/feedback_index"][:,5]
        row = ds[1]
        row["joint4_rad"] = -1.576
        ds[1] = row
    with pytest.raises(ValueError, match="关节 4"):
        make_plan(path)


def test_original_time_and_bounded_steps(plan,source):
    assert np.max(abs(np.diff(plan.q,axis=0))) <= SPEED/RATE+1e-9
    assert np.max(abs(np.diff(plan.gap))) <= GAP_RATE_MM_S/RATE+1e-9
    assert np.all(np.diff(plan.time_ns)>0)
    slow = make_plan(source,speed=.5)
    assert len(slow.q)>len(plan.q)
    np.testing.assert_allclose(slow.q[[0,-1]], plan.q[[0,-1]])
    assert [a["kind"] for a in plan.events] == ["hold","release","open","close"]*2
    assert plan.events[4]["source_ns"] == 2_200_000_000
    with h5py.File(source) as f:
        d = f["feedback/0x2A5"][:]
        expected = np.interp(plan.origin_ns, d["rx_mono_ns"], d["joint1_rad"])
        assert plan.q[0,0] == pytest.approx(expected)
    hw.check_start(plan, plan.q[0], 56., -.32)
    for delta,width,force in [(.02,56,-.32),(0.,59,-.32),(0.,56,.32)]:
        with pytest.raises(ValueError):
            hw.check_start(plan, plan.q[0]+delta,width,force)


def test_complete_trace_and_causal_action_mapping(plan,tmp_path):
    out = tmp_path/"capture"
    result = simulate(plan,out)
    assert result["adjustments"] > 0 and not any(result["frame_gaps"].values())
    assert result["camera_span_ms_p50_p95_max"] == [4.]*3
    assert result["events"][1]["opened_0_5mm_s"] > result["events"][1]["open_sent_s"]
    e = result["events"][4]
    assert force_ok(e["confirmed_n"], e["force_n"]) and e["confirmed_s"]-e["elapsed_s"] >= .2
    with h5py.File(out/"raw.h5") as f:
        assert f.attrs["sim"] and f.attrs["outcome"] == "replay_complete"
        replay = f["replay"]
        log = replay["ticks"][:]
        assert np.all(np.diff(log["step"]) >= 0)
        writes = log["grip_end_ns"] >= 0
        assert np.all((log["drive_n"][writes] > 0) & (log["drive_n"][writes] <= 1))
        assert log["gap_mm"][writes][0] > 56.
        assert not writes[log["step"] < plan.events[1]["step"]].any()
        for kind in (b"release", b"engage"):
            dispatch = log[log["phase"]==kind]
            assert len(dispatch) and np.all(dispatch["joint_end_ns"] < 0)
            assert np.max(abs(dispatch["actual_rad"]-dispatch["q_rad"])) <= .005
        tune = log["phase"] == b"adjust"
        assert (log["joint_end_ns"][tune] < 0).all()
        assert np.ptp(log["step"][tune]) == 0
        assert np.ptp(log["gap_mm"][tune]) == 0
        assert len(dict(aligned_views(f,f["time_ns"][:]))) == 3
        for key in (*CAMERAS,"grid"):
            t = (f[key]["timing"]["rx_mono_ns"] if key != "grid"
                 else f["alignment/time_mono_ns"][:])
            for col, field in enumerate(("joint_end_ns","grip_end_ns")):
                for stamp, idx in zip(t,replay[key][:,col],strict=True):
                    rows = np.flatnonzero((log[field]>=0)&(log[field]<=stamp))
                    assert idx == (rows[-1] if len(rows) else -1)
    with pytest.raises(ValueError):
        export(out/"raw.h5",tmp_path/"train.h5")
    with pytest.raises(ValueError):
        make_plan(out/"raw.h5")


@pytest.mark.parametrize("fault,reason", [("stale","过期"),("slip","持盒"),("miss","未检测到接触"),
                                          ("lag","循环超时"),("camera","相机断流"),("stuck","松爪后")])
def test_abort_without_opening_on_fault(tmp_path,plan,fault,reason):
    class Broken(SimPort):
        def gripper(self, gap, drive):
            if fault != "stuck":
                super().gripper(gap,drive)

        def read(self):
            s = super().read()
            if self.now() >= 500_000_000:
                if fault == "slip":
                    s.force = 0
                elif fault == "stale":
                    s.stamp -= NS
                elif fault == "miss":
                    self.gain = 0.
                elif fault == "lag":
                    self.t += NS
                elif fault == "camera":
                    raise ValueError("相机断流")
            return s

    with pytest.raises((ValueError,TimeoutError),match=reason):
        simulate(plan,tmp_path/"out", Broken)
    with h5py.File(tmp_path/"out/raw.h5") as f:
        assert f.attrs["outcome"] == "interrupted"
        trace = f["replay/ticks"][:]
        if fault == "stuck":
            assert trace["step"][-1] < plan.events[3]["step"]
        elif fault != "miss":
            assert (trace["grip_end_ns"] < 0).all()
        else:
            assert trace["step"][-1] == plan.events[4]["step"]


@pytest.mark.parametrize("lost", [True,False])
def test_sdk_dispatch_and_stop_with_fake_station(monkeypatch,tmp_path,plan,lost):
    vp = hw.load_backend()
    import tube_box_transfer.hardware.expert_stop as emergency
    holds_issued = []
    def stop(robot,**kw):
        holds_issued.append(True)
        return dict(confirmed=True)
    monkeypatch.setattr(emergency,"hold_enabled_joints", stop)
    def create(folder, config, **kwargs):
        t = Take(folder, config, simulated=True, **kwargs)
        rig.sim = SimPort(t,plan.q[0],56.,-.32,[56.])
        return t
    def snapshot():
        if lost and rig.sim.now() > 800_000_000:
            raise ValueError("相机掉线")
        return {},rig.sim.latest,""
    rig = SimpleNamespace(attach=lambda take:None, detach=lambda:None, snapshot=snapshot, error=None)
    writes = []
    arm = SimpleNamespace(robot=SimpleNamespace(set_speed_percent=lambda speed: writes.append(speed)),
                          gripper=SimpleNamespace())
    arm.write_command = lambda fun,*a,**kw: arm.stop_control.write(fun,*a,**kw)
    arm.send_joints = lambda q: arm.write_command(rig.sim.joints, np.array(q))
    arm.gripper.move_gripper_m = lambda value,force: rig.sim.gripper(value*1000,force)
    monkeypatch.setattr(hw, "Take",create)
    monkeypatch.setattr(hw, "read_arm",lambda arm,**kw:(rig.sim.q,rig.sim.gap,rig.sim.force))
    monkeypatch.setattr(hw, "select", SimpleNamespace(select=lambda *a:([],[],[])))
    monkeypatch.setattr(hw.ArmPort, "now", staticmethod(lambda:rig.sim.now()))
    monkeypatch.setattr(hw,"time",SimpleNamespace(
        sleep=lambda dt:rig.sim.wait_until(rig.sim.now()+round(dt*NS))))
    args = vp,arm,rig,lambda:None,plan,synthetic_config(),tmp_path/"out"
    if lost:
        with pytest.raises(ValueError, match="掉线"):
            hw.drive(*args)
    else:
        assert hw.drive(*args)["steps"] == len(plan.q)-1
    assert holds_issued == [True] and writes == [10]
    with h5py.File(tmp_path/"out/raw.h5") as f:
        assert f.attrs["outcome"] == ("interrupted" if lost else "replay_complete")
