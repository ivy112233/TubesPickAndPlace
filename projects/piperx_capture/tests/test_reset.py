"""Synthetic feedback and offline kinematics. Never attach to a device."""
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from piperx_capture import desktop, p5, pickup_worker, reset, reset_worker as worker, reset_ui


@pytest.fixture(scope="module")
def planner():
    return reset.Planner(pickup_worker.load_backend())


def test_all_reset_poses_in_base_axes(planner):
    for i in range(19,55):
        row = p5.TRIALS[i]
        goal = reset.goal(i)
        q = planner.solve(goal)
        xyz, rotation = p5.deviation(q)
        planned = [row[k] for k in ("dx_mm","dy_mm","dz_mm")]
        np.testing.assert_allclose(xyz, planned, atol=.001)
        np.testing.assert_allclose(rotation, [row["angle_deg"] if row["axis"]==k else 0
                                              for k in "XYZ"], atol=.001)
        planner.screen(planner.seed, q, 70)
        path = reset.reference(np.zeros(6), q)
        np.testing.assert_allclose(path[-1], q)
        assert abs(np.diff(path,axis=0)).max() <= reset.SPEED/reset.RATE+1e-9
    with pytest.raises(ValueError):
        reset.goal(18)
    with pytest.raises(ValueError):
        planner.screen(np.array([0,9,0,0,0,0]),q,90)
    with pytest.raises(ValueError):
        planner.screen(planner.seed, q, 120)
    with pytest.raises(ValueError):
        reset.goal(19).check(planner.seed)


def test_reset_tolerance_boundaries():
    assert reset.within_tolerance(1.5, .3)
    assert not reset.within_tolerance(1.50001, .3)
    assert not reset.within_tolerance(1.5, .30001)
    assert not reset.within_tolerance(float("nan"), .1)


def test_occupied_seat_is_excluded(planner):
    vp = planner.vp
    plan=vp.plan_pick(vp.PROJECT/vp.load_task("place_on_table")["trajectory"])
    insert=vp.solve_waypoint(planner.solver, plan.insert, plan.overhead_joints_rad)
    with pytest.raises(ValueError, match="净空|盒座"):
        planner.envelope(insert, 90)
    lift=vp.solve_waypoint(planner.solver, plan.lift, plan.overhead_joints_rad)
    with pytest.raises(ValueError, match="盒座"):
        planner.envelope(lift, 90)


def receipt(planner, trial=19, request="sample"):
    return dict(kind="reset",request=request,plan_id=p5.PLAN_ID,trial=trial,can_port="can1",
                hold_confirmed=True, loaded=True, gap_mm=56.7, loading_width_mm=75, grasp_command_mm=55,
                held_joints_rad=planner.solve(reset.goal(trial)).tolist())


@pytest.mark.parametrize("bad", [dict(loaded=False),dict(gap_mm=89),dict(trial=22),dict(request="old"),
                                 dict(can_port="can0"),dict(hold_confirmed=False),dict(plan_id="other"),
                                 dict(grasp_command_mm=50),dict(grasp_command_mm=56),dict(loading_width_mm=55),dict(held_joints_rad=[0.]*6)])
def test_stale_or_invalid_handover(planner,bad):
    with pytest.raises(ValueError):
        reset.validate_handover(dict(receipt(planner),**bad),19,"sample")


class FakeArm:
    def __init__(self, start):
        self.q = np.array(start)
        self.robot = SimpleNamespace(set_speed_percent=lambda x:None)
        self.gripper = SimpleNamespace(move_gripper_m=self.claw)
        self.gripper_status = SimpleNamespace(driver_error_status=False, driver_overcurrent=False,
            voltage_too_low=False, driver_overheating=False, motor_overheating=False,
            sensor_status=False, driver_enable_status=True, homing_status=True)
        self.grip = SimpleNamespace(msg=SimpleNamespace(mode="width",force=0.), timestamp=0.)
        self.arm_status = SimpleNamespace(teach_status=0)
        self.gap = 70.
        self.writes = []
        self.joints = SimpleNamespace(msg=self.q)
        self.stop_control = None

    def poll(self):
        self.joints.msg=self.q
        self.grip.timestamp=worker.time.time()
    def gripper_width_mm(self): return self.gap
    def motion_block(self): return ""
    def controller_fault(self): return ""
    def joints_still(self): return True
    def observed(self): pass
    def ready_for_next(self): return True
    def wait_for_feedback(self,channel): pass
    def write_command(self,func,val):
        self.stop_control.write(func,val)
    def send_joints(self,q):
        self.stop_control.write(self.move_to, q)
    def move_to(self,q):
        self.q=np.array(q)
        self.writes.append("joint")
    def claw(self,*,value,force):
        self.writes.append(("grip",value,force))
        self.gap = value*1000
        if self.gap==55:
            self.gap = 56.7
            self.grip.msg.force = -.181


def test_trial_19_feedback_and_timeout(planner, monkeypatch):
    # Replay the previously rejected feedback through the final five-second check.
    target = reset.goal(19)
    q = np.radians([-3.830, 95.855, -44.125, -46.569, -5.235, -89.914])
    assert target.check(q) == pytest.approx((1.13929986, .19919015), abs=1e-6)
    arm = FakeArm(q)
    end = planner.solve(target)
    now = [0.]
    def sleep(dt):
        now[0] += dt
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(worker, "check_cancel", lambda: None)
    monkeypatch.setattr(arm, "write_command", lambda *_: None)
    monkeypatch.setattr(arm, "send_joints", lambda *_: None)
    monkeypatch.setattr(worker, "read_arm", lambda _: (q, 56.7, 0.))
    worker.follow(arm, target, q, end, 56.7)
    monkeypatch.setattr(arm, "joints_still", lambda: False)
    with pytest.raises(TimeoutError, match="停稳或控制器就绪未确认"):
        worker.follow(arm, target, q, end, 56.7)
    monkeypatch.setattr(arm, "joints_still", lambda: True)
    q[0] += .003
    with pytest.raises(TimeoutError, match="位姿超限.*1.5 mm.*0.3°"):
        worker.follow(arm, target, q, end, 56.7)


def test_motion_then_loading(planner,monkeypatch):
    from tube_box_transfer.hardware import expert_stop
    goal=reset.goal(20)
    end=planner.solve(goal)
    arm=FakeArm(planner.seed)
    vp=planner.vp
    def hold(*args, **kwargs):
        arm.writes.append("hold")
        return dict(confirmed=True,feedback_rad=arm.q.tolist())
    monkeypatch.setattr(expert_stop,"hold_enabled_joints",hold)
    monkeypatch.setattr(vp.box_cycle,"verify_box_binding",lambda task:None)
    monkeypatch.setattr(vp.box_cycle,"ready_for_cycle",lambda *args:None)
    monkeypatch.setattr(worker,"check_cancel",lambda:None)
    guard=lambda:None
    worker.move(vp,arm,{},planner,goal,end,np.array(planner.seed),70,guard)
    assert arm.writes[-1]=="hold" and set(arm.writes[:-1])=={"joint"}
    # The empty-arm sample precedes grip loading and must not be overwritten.
    arm.q = end.copy()
    arm.q[0] += .0022
    initial = arm.q.copy()
    events={}
    monkeypatch.setattr(worker,"notify",lambda state,**kw:events.update({state:kw}))
    monkeypatch.setattr(worker.select,"select",lambda *_:([0],[],[]))
    commands=iter(["WIDTH 75","LOCK","GRASP"])
    def feed(*_):
        cmd=next(commands)
        if cmd=="GRASP":
            arm.q[:] = end
            assert "locked" in events and arm.writes[-1]==("grip",.075,1.)
        return (cmd+" sample\n").encode()
    monkeypatch.setattr(worker.os,"read",feed)
    data=worker.Loading(arm,planner,goal,guard).run("sample")
    assert reset.validate_handover(data,20,"sample")["gap_mm"]==56.7
    assert data["grasp_command_mm"] == 55
    assert data["grasp_force_threshold_n"] == .18
    assert events["sample"] == dict(gap=56.7, force_n=-.181)
    assert data["position_tolerance_mm"] == 1.5 and data["orientation_tolerance_deg"] == .3
    xyz, mm, deg = goal.measure(initial)
    assert 1 < mm < 1.5 and data["error_mm"] < .001
    assert data["arrival"] == dict(joints_rad=initial.tolist(), delta_xyz_mm=xyz.tolist(),
                                   error_mm=mm, error_deg=deg)
    assert events["arrived"]["mm"] == mm and events["arrived"]["deg"] == deg
    np.testing.assert_allclose(events["arrived"]["delta_xyz_mm"], xyz)
    altered = dict(data, arrival=dict(data["arrival"], error_mm=0))
    with pytest.raises(ValueError, match="到位记录"):
        reset.validate_handover(altered, 20, "sample")
    assert arm.writes[-3:]==["hold", ("grip",.075,1.),("grip",.055,1.)]
    assert "arrived" in events and "adjusted" in events


@pytest.mark.parametrize("force_n", [-.181, -.18, .18, .181])
def test_loaded_range_is_not_treated_as_empty(force_n):
    with pytest.raises(ValueError, match="可能持盒"):
        worker.empty(56.5, force_n)
    worker.empty(56.5, -.179)


@pytest.mark.parametrize("force_n", [0., -.179, -.180, .181])
def test_grasp_needs_force_even_at_target_width(planner, monkeypatch, force_n):
    arm = FakeArm(planner.seed)
    station = worker.Loading(arm, planner, reset.goal(21), lambda: None)
    monkeypatch.setattr(worker, "check_cancel", lambda: None)
    def no_contact(*, value, force):
        arm.writes.append(("grip", value, force))
        arm.gap = 55.
        arm.grip.msg.force = force_n
    arm.gripper.move_gripper_m = no_contact
    ticks = iter(range(20))
    monkeypatch.setattr(worker.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(worker.time, "sleep", lambda *_: None)
    with pytest.raises(ValueError, match="不允许"):
        station.adjust(50, grasp=True)
    with pytest.raises(TimeoutError, match="未确认持盒"):
        station.adjust(55, grasp=True)
    assert arm.writes == [("grip", .055, 1.)]


def test_force_must_be_continuous(planner, monkeypatch):
    # A single dip below the required closing magnitude resets the stability timer.
    arm = FakeArm(planner.seed)
    station = worker.Loading(arm, planner, reset.goal(21), lambda: None)
    elapsed = [0.]
    def advance(dt):
        elapsed[0] += dt
        arm.grip.msg.force = -.179 if .13 < elapsed[0] < .17 else -.19
    monkeypatch.setattr(worker, "time", SimpleNamespace(
        monotonic=lambda: elapsed[0], time=lambda: elapsed[0], sleep=advance))
    monkeypatch.setattr(worker, "check_cancel", lambda: None)
    monkeypatch.setattr(worker, "notify", lambda *_args, **_kwargs: None)
    _, gap = station.adjust(55, grasp=True)
    assert gap == 56.7 and .38 <= elapsed[0] < .45


@pytest.mark.parametrize("extra", [[], ["--grasp-mm", "50"], ["--grasp-mm", "56"]])
def test_old_or_mismatched_gui_rejected_before_preflight(extra, monkeypatch):
    import sys
    monkeypatch.setattr(sys, "argv", ["reset_worker", "--trial", "19", "--request", "a"*32, *extra])
    monkeypatch.setattr(worker, "load_backend", lambda: pytest.fail("started preflight"))
    with pytest.raises(ValueError, match="夹持目标不一致"):
        worker.main()


def test_gripper_rejects_unverified_and_fault(planner,monkeypatch):
    arm=FakeArm(planner.seed)
    station=worker.Loading(arm,planner,reset.goal(21),lambda:None)
    for invalid in (-1,0,49,91,70.4):
        with pytest.raises(ValueError):
            station.adjust(invalid)
    arm.grip.msg.mode="angle"
    with pytest.raises(ValueError, match="开度模式"):
        station.adjust(90)
    arm.grip.msg.mode="width"
    arm.q=np.zeros(6)
    with pytest.raises(ValueError, match="误差"):
        station.adjust(90)
    arm.q=planner.seed
    arm.arm_status.teach_status=1
    with pytest.raises(ValueError, match="示教"):
        station.adjust(90)
    arm.arm_status.teach_status=0
    monkeypatch.setattr(worker.select,"select",lambda *_:([0],[],[]))
    monkeypatch.setattr(worker.os,"read",lambda *_:b"GRASP sample\n")
    with pytest.raises(ValueError, match="阶段"):
        station.run("sample")
    assert not arm.writes


def test_arm_stop_holds_and_never_grips(planner,monkeypatch):
    from tube_box_transfer.hardware import expert_stop
    vp=planner.vp
    arm=FakeArm(planner.seed)
    calls=[]
    def cancel():
        if arm.writes: raise RuntimeError("lost UI")
    monkeypatch.setattr(expert_stop,"hold_enabled_joints",
                        lambda *a,**k:calls.append("hold") or dict(confirmed=True))
    monkeypatch.setattr(vp.box_cycle,"verify_box_binding",lambda task:None)
    monkeypatch.setattr(vp.box_cycle,"ready_for_cycle",lambda *args:None)
    monkeypatch.setattr(worker,"check_cancel",cancel)
    goal=reset.goal(19)
    with pytest.raises(RuntimeError, match="lost UI"):
        worker.move(vp,arm,{},planner,goal,planner.solve(goal),planner.seed,70,lambda:None)
    assert calls==["hold"] and arm.writes==["joint"]


def test_precheck_and_commands(qt_app, tmp_path, monkeypatch, planner):
    ui=reset_ui.ResetDialog(19,tmp_path)
    cmds=[]
    monkeypatch.setattr(ui.proc,"start",lambda _,args:cmds.append(args))
    monkeypatch.setattr(ui.proc,"write",lambda data:cmds.append(data) or len(data))
    ui.show()
    assert not ui.go.isEnabled() and not ui.width.isEnabled() and not ui.enter.isEnabled()
    ui.precheck.click()
    assert "piperx_capture.reset_worker" in cmds[0] and len(cmds)==1
    assert ui.grasp.text() == "确认夹持至 55 mm"
    assert cmds[0][cmds[0].index("--grasp-mm")+1] == "55"
    assert "−0.18 N" in ui.grip_limit.text()
    ui.receive(dict(state="ready",seconds=2,gap=70))
    ui.go.click()
    assert len(cmds)==1
    ui.clear.setChecked(True)
    ui.go.click()
    assert cmds[-1].startswith(b"GO ") and not ui.apply.isEnabled()
    assert "1.5 mm" in ui.tolerance.text() and "0.3°" in ui.tolerance.text()
    ui.receive(dict(state="arrived",gap=70,mm=1.1393,deg=.19919,delta_xyz_mm=[-.179,.202,-1.107]))
    assert "1.139 mm" in ui.error_text.text() and "0.199°" in ui.error_text.text()
    assert "-1.11" in ui.error_text.text()
    ui.jaw_clear.setChecked(True)
    ui.width.setValue(75)
    ui.apply.click()
    assert len(cmds)==2
    ui.jaw_clear.setChecked(True)
    ui.apply.click()
    assert cmds[-1].startswith(b"WIDTH 75 ")
    ui.receive(dict(state="adjusted",gap=75,width=75))
    ui.lock.click()
    assert cmds[-1].startswith(b"LOCK ") and not ui.width.isEnabled()
    ui.receive(dict(state="locked",gap=75))
    assert not ui.apply.isEnabled() and not ui.grasp.isEnabled()
    ui.loaded.setChecked(True)
    ui.grasp.click()
    assert cmds[-1].startswith(b"GRASP ")
    assert "75" not in ui.gap.text()
    ui.receive(dict(state="sample",gap=56.7,force_n=-.181))
    assert "56.7 mm" in ui.gap.text() and "-0.181 N" in ui.grip_force.text()
    assert not ui.enter.isEnabled()
    ui.receive(dict(state="released",evidence=receipt(planner,request=ui.request)))
    assert not ui.manual.isEnabled()
    ui.completed(0,ui.proc.NormalExit)
    assert "持盒交接误差" in ui.status.text() and "1.139 mm" in ui.error_text.text()
    assert ui.manual.isEnabled() and not ui.enter.isEnabled()
    ui.manual.setChecked(True)
    ui.enter.click()
    assert ui.result()==QDialog.Accepted


def test_launcher_reset_cancel_never_opens_rig(qt_app,tmp_path,monkeypatch):
    from piperx_capture.demo import synthetic_split
    calls=[]
    def dialog(self):
        calls.append((self.trial,self.phase))
        return QDialog.Rejected
    monkeypatch.setattr(reset_ui.ResetDialog,"exec_",dialog)
    monkeypatch.setattr(desktop,"open_rig",lambda *a:pytest.fail("claimed devices"))
    desktop.session("record",None,tmp_path,lambda _:dict(synthetic_split(),sim=False),p5_trial=54)
    assert calls==[(54,"idle")]


def test_passive_start_can_samples_and_active_teaching(monkeypatch):
    import struct
    from piperx_capture import signals
    class Reader:
        received = 0
        active = 0
        def recv(self, n):
            key=signals.IDS[self.received%8]
            self.received+=1
            payload=bytes(8)
            if key==signals.STATUS:
                payload=struct.pack(">6BH",1,0,0,self.active,0,0,0)
            if key==signals.GRIP:
                payload=struct.pack(">ihBB",75000,0,0xc0,0)
            return struct.pack("=IB3x8s",key,8,payload)
    r=Reader()
    monkeypatch.setattr(worker.live,"receiver",lambda stack:r)
    monkeypatch.setattr(worker,"check_cancel",lambda:None)
    monkeypatch.setattr(worker.time,"monotonic_ns",lambda:r.received*1_000_000)
    q,gap=worker.passive_start()
    assert gap==75 and not q.any()
    r.active=1
    with pytest.raises(ValueError,match="示教"):
        worker.passive_start()


def test_reset_gui_child_and_handover(qt_app,tmp_path,monkeypatch,planner):
    import json
    from PyQt5.QtTest import QTest
    def wait(ui,phase):
        for _ in range(300):
            if ui.phase==phase: return
            QTest.qWait(10)
        pytest.fail(ui.phase + " " + ui.status.text())
    ui=reset_ui.ResetDialog(19,tmp_path)
    # This child only simulates the pipe. It cannot execute the live backend.
    code="""
import sys,json
data=json.loads(sys.argv[1])
def post(event,**kw):
    print('@@P5_PICK@@'+json.dumps(dict(state=event,**kw)),flush=True)
def command(name):
    assert sys.stdin.readline().strip()==name+' '+data['request']
post('ready',seconds=1,gap=55)
command('GO')
post('arrived',gap=55,mm=.5,deg=.1)
command('WIDTH 75')
post('adjusted',gap=75,width=75)
command('LOCK')
post('locked',gap=75)
command('GRASP')
post('released',evidence=data)
"""
    start=ui.proc.start
    def fake(program,args):
        assert args[2]=="piperx_capture.reset_worker" and args[-1]==ui.request
        start(program,["-u","-c",code,json.dumps(receipt(planner,request=ui.request))])
    monkeypatch.setattr(ui.proc,"start",fake)
    ui.show()
    ui.precheck.click()
    wait(ui,"ready")
    ui.clear.setChecked(True)
    ui.go.click()
    wait(ui,"adjust")
    ui.width.setValue(75)
    ui.jaw_clear.setChecked(True)
    ui.apply.click()
    wait(ui,"adjust")
    ui.lock.click()
    wait(ui,"locked")
    ui.loaded.setChecked(True)
    ui.grasp.click()
    wait(ui,"handover")
    assert ui.proc.state()==ui.proc.NotRunning and ui.evidence["trial"]==19
    ui.manual.setChecked(True)
    ui.enter.click()
    assert ui.result()==QDialog.Accepted


def test_trim_about_fixed_base_axes(planner):
    from scipy.spatial.transform import Rotation
    for number in range(19, 55):
        original = reset.goal(number)
        target = reset.trimmed_goal(number, [.5, -1, 1.5])
        np.testing.assert_array_equal(target.xyz, original.xyz)
        expected = original.rotation
        for axis, angle in zip("XYZ", [.5, -1, 1.5]):
            expected = Rotation.from_euler(axis, angle, degrees=True) * expected
        np.testing.assert_allclose(target.rotation.as_matrix(), expected.as_matrix(), atol=1e-12)
        end = planner.solve(target)
        target.check(end)
        planner.screen(planner.solve(original), end, 70)
    # Row 19 already calls for Z +1.5°. A -0.5° trim leaves Z +1.0° from standard P5.
    q = planner.solve(reset.trimmed_goal(19, [0, 0, -.5]))
    np.testing.assert_allclose(p5.deviation(q)[1], [0, 0, 1.], atol=.001)
    with pytest.raises(ValueError):
        reset.trimmed_goal(18, reset.NO_TRIM)


@pytest.mark.parametrize("bad", [None, [1], [1,2,3,4], [-2,0,0], [0,1.51,0], [0,0,.1],
                                 [True,0,0], ["1",0,0], [0,np.nan,0], [0,0,np.inf]])
def test_bad_trim_angles(bad):
    with pytest.raises(ValueError):
        reset.trimmed_goal(19, bad)


def test_trim_protocol(monkeypatch):
    valid = b"TRIM 1 -0.5 0 1.5 sample\n"
    for raw in (valid, valid.replace(b"sample", b"old"), valid.replace(b"1 -", b"2 -"),
                valid.replace(b"-0.5", b"nan"), valid.replace(b"1.5", b"2"),
                valid + valid, valid + b"STOP\n"):
        monkeypatch.setattr(worker.os, "read", lambda *_:raw)
        for phase in (["GO"], ["GRASP"]):
            with pytest.raises(ValueError):
                worker.receive("sample", phase)
        if raw == valid:
            assert worker.receive("sample", ["LOCK"], trim_sequence=1) == (-.5, 0., 1.5)
        else:
            with pytest.raises(ValueError):
                worker.receive("sample", ["LOCK"], trim_sequence=1)


@pytest.fixture
def trim_station(planner, monkeypatch):
    from tube_box_transfer.hardware import expert_stop
    target = reset.goal(19)
    arm = FakeArm(planner.solve(target))
    now = [0.]
    def sleep(dt):
        now[0] += max(dt, .00001)
    def hold(*args, **kwargs):
        arm.writes.append("hold")
        return dict(confirmed=True, feedback_rad=arm.q.tolist())
    monkeypatch.setattr(expert_stop, "hold_enabled_joints", hold)
    monkeypatch.setattr(planner.vp.box_cycle, "verify_box_binding", lambda task: None)
    monkeypatch.setattr(planner.vp.box_cycle, "ready_for_cycle", lambda *_: pytest.fail("unexpected re-enable"))
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(worker, "check_cancel", lambda: None)
    monkeypatch.setattr(worker, "notify", lambda *a, **kw: None)
    return worker.Loading(arm, planner, target, lambda: None, task={})


@pytest.mark.parametrize("last", [(0.,0.,0.), (.5,-1.,1.5)])
def test_trim_through_handover(trim_station, monkeypatch, last, qt_app, tmp_path):
    station = trim_station
    initial = station.arm.q.copy()
    events = []
    monkeypatch.setattr(worker, "notify", lambda state, **kw: events.append((state, kw)))
    monkeypatch.setattr(worker, "select", SimpleNamespace(select=lambda *_: ([0], [], [])))
    commands = iter(["TRIM 1 0 0 -0.5", "WIDTH 75", reset.trim_command(2, last), "LOCK", "GRASP"])
    monkeypatch.setattr(worker, "os", SimpleNamespace(read=lambda *_: (next(commands) + " sample\n").encode()))
    record = station.run("sample")
    assert [w for w in station.arm.writes if w != "joint"] == ["hold", ("grip", .075, 1.), "hold", ("grip", .055, 1.)]
    assert [e["sequence"] for s,e in events if s == "trimmed"] == [1,2]
    assert [e["trim_deg"] for e in record["trim_history"]] == [[0.,0.,-.5], list(last)]
    assert record["arrival"]["joints_rad"] == list(initial)
    assert record["trim_deg"] == list(last)
    reset.trimmed_goal(19, last).check(record["held_joints_rad"])
    item = p5.new_attempt(19, "test", record)
    assert item["reset_handover"] == record and item["angle_deg"] == 1.5
    verify_trim_export(tmp_path, record)
    legacy = dict(record)
    legacy.pop("offset_xyz_mm")
    legacy["trim_history"] = [{k: v for k,v in t.items() if k != "offset_xyz_mm"} for t in record["trim_history"]]
    reset.validate_handover(legacy, 19, "sample", expected_position=reset.planned_position(19))
    with pytest.raises(ValueError):
        reset.validate_handover(record, 19, "sample", expected_trim=[1.,1.,1.])
    for key in ("sequence", "error_mm", "error_deg"):
        bad = dict(record, trim_history=[dict(record["trim_history"][0], **{key: 42}), record["trim_history"][1]])
        with pytest.raises(ValueError):
            reset.validate_handover(bad, 19, "sample")
    for change in (dict(trim_history=[]), dict(target_xyz_mm=[0]*3), dict(target_quat_xyzw=[0]*4)):
        with pytest.raises(ValueError):
            reset.validate_handover(dict(record, **change), 19, "sample")


def verify_trim_export(tmp_path, record):
    import json
    import h5py
    from PyQt5.QtWidgets import QLabel
    from piperx_capture import p5_ui
    from piperx_capture.demo import synthetic_split, simulate
    from piperx_capture.episode import Take, export
    take = Take(tmp_path/"test", dict(synthetic_split(), sim=False), p5_trial=19, handover=record)
    simulate(take, 35)
    raw = take.finish("pending_review")
    dlg = p5_ui.Result(raw)
    assert dlg.item["reset_handover"] == record
    assert any("微调后误差" in w.text() and reset.trim_text(record["trim_deg"]) in w.text()
               for w in dlg.findChildren(QLabel))
    p5.review(raw, dict(result="合格", mass_g="320", actual_grasp="居中", sync_review="通过"), [])
    with h5py.File(export(raw, tmp_path/"export.hdf5")) as f:
        assert json.loads(f.attrs["collection_trial"])["reset_handover"] == record


def test_trim_blocks_load_drift_and_cancel(trim_station, monkeypatch):
    station, arm = trim_station, trim_station.arm
    with pytest.raises(ValueError):
        station.trim(reset.NO_TRIM)
    arm.gap, arm.grip.msg.force = 56., -.2
    with pytest.raises(ValueError, match="持盒"):
        station.trim((1,0,0))
    arm.gap, arm.grip.msg.force = 70., 0.
    original = arm.q.copy()
    arm.q[1] += .05
    with pytest.raises(ValueError, match="位姿"):
        station.trim((1,0,0))
    arm.q = original
    assert not arm.writes
    def stop():
        if arm.writes:
            raise RuntimeError("STOP")
    monkeypatch.setattr(worker, "check_cancel", stop)
    with pytest.raises(RuntimeError, match="STOP"):
        station.trim((1,0,0))
    assert arm.writes == ["joint", "hold"] and not station.trims


def test_trim_ui_previews_and_requires_new_confirmation(qt_app, tmp_path, monkeypatch):
    ui = reset_ui.ResetDialog(19, tmp_path)
    sent = []
    monkeypatch.setattr(ui.proc, "start", lambda *_: None)
    monkeypatch.setattr(ui.proc, "write", lambda data: sent.append(data) or len(data))
    ui.show()
    ui.precheck.click()
    ui.receive(dict(state="ready", seconds=2, gap=70))
    ui.clear.setChecked(True)
    ui.go.click()
    assert not ui.trim_step.isEnabled() and not ui.trim_buttons[0,1].isEnabled()
    ui.receive(dict(state="arrived", gap=70, mm=.5, deg=.12))
    ui.jaw_clear.setChecked(True)
    ui.trim_buttons[0,1].click()
    ui.trim_clear.setChecked(True)
    ui.trim_step.setCurrentIndex(1)
    ui.trim_buttons[1,-1].click()
    ui.trim_step.setCurrentIndex(2)
    ui.trim_buttons[2,1].click()
    ui.trim_apply.click()
    assert not ui.trim_clear.isChecked() and not ui.jaw_clear.isChecked()
    assert ui.trim_values == (.5,-1.,1.5) and not ui.trim_buttons[2,1].isEnabled()
    assert not ui.width.isEnabled() and len(sent) == 1
    ui.trim_clear.setChecked(True)
    ui.trim_apply.click()
    ui.trim_apply.click()
    assert sent[-1] == f"TRIM 1 0.5 -1 1.5 {ui.request}\n".encode() and len(sent) == 2
    assert ui.stop.isEnabled() and not ui.trim_step.isEnabled() and not ui.lock.isEnabled()
    event = dict(state="trimmed", sequence=1, trim_deg=list(ui.trim_values), mm=.4, deg=.15, gap=70)
    for bad in (dict(sequence=2), dict(trim_deg=[0,0,0]), dict(deg=.31), dict(mm=1.6)):
        with pytest.raises(ValueError):
            ui.receive(dict(event, **bad))
    ui.receive(event)
    assert ui.applied_trim == (.5,-1.,1.5) and ui.width.isEnabled()
    ui.jaw_clear.setChecked(True)
    ui.apply.click()
    ui.receive(dict(state="adjusted", gap=90, width=90))
    ui.zero_trim.click()
    assert ui.trim_values == reset.NO_TRIM and not ui.lock.isEnabled() and len(sent) == 3
    ui.undo_trim.click()
    assert ui.trim_values == ui.applied_trim and ui.lock.isEnabled()
    ui.lock.click()
    ui.receive(dict(state="locked", gap=90))
    assert not ui.zero_trim.isEnabled() and not ui.trim_step.isEnabled()
    assert not any(b.isEnabled() for b in ui.trim_buttons.values())
    ui.hide()


def test_position_is_total_in_base_frame(planner):
    for n in range(19,55):
        base = reset.goal(n)
        np.testing.assert_allclose(base.xyz - p5.P5_XYZ_MM, reset.planned_position(n))
        for offset in ((-4,4,3), (4,-4,-3), (.5,-1.,0.)):
            target = reset.trimmed_goal(n, reset.NO_TRIM, offset)
            np.testing.assert_allclose(target.xyz - p5.P5_XYZ_MM, offset)
            np.testing.assert_allclose(target.rotation.as_matrix(), base.rotation.as_matrix())
            # A simultaneous angle change must not rotate the XYZ offset.
            both = reset.trimmed_goal(n, (1.5, -1.5, .5), offset)
            np.testing.assert_array_equal(both.xyz, target.xyz)
            planner.screen(planner.solve(base), planner.solve(both), 70)
    with pytest.raises(ValueError):
        reset.trimmed_goal(18, reset.NO_TRIM, [1,0,0])


@pytest.mark.parametrize("bad", [None, [], [0,0], [0,0,0,0], [4.5,0,0], [0,-4.5,0], [0,0,-3.5],
                                 [0.,.25,0], [True,1,0], ["1",0,0], [np.inf,0,0], [0,0,np.nan]])
def test_position_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        reset.position_mm(bad)


def test_pose_command_bound_to_stage_and_request(monkeypatch):
    good = b"POSE 2 -4 2.5 3 1.5 -1 0 sample\n"
    for raw in (good, good.replace(b"sample", b"old"), good.replace(b" 2 ", b" 1 "),
                good.replace(b"-4", b"-4.5"), good.replace(b"2.5", b"2.4"),
                good.replace(b" 3 ", b" 3.5 "), good.replace(b"1.5", b"2"),
                good.replace(b"-4", b"nan"), good + b"STOP\n", good + good):
        monkeypatch.setattr(worker, "os", SimpleNamespace(read=lambda *_:raw))
        for phase in (["GO"], ["GRASP"]):
            with pytest.raises(ValueError):
                worker.receive("sample", phase)
        if raw == good:
            assert worker.receive("sample", ["LOCK"], trim_sequence=2) == (-4.,2.5,3.,1.5,-1.,0.)
        else:
            with pytest.raises(ValueError):
                worker.receive("sample", ["LOCK"], trim_sequence=2)


def test_translation_and_rotation_export(trim_station, monkeypatch, qt_app, tmp_path):
    station = trim_station
    initial = station.arm.q.copy()
    events = []
    monkeypatch.setattr(worker, "notify", lambda state, **kw: events.append((state, kw)))
    monkeypatch.setattr(worker, "select", SimpleNamespace(select=lambda *_: ([0], [], [])))
    commands = iter(["POSE 1 -1 2 0.5 0 0 0", "WIDTH 75", "POSE 2 -1 2 0.5 0 0 -0.5",
                     "POSE 3 2 -2 -3 0 0 -0.5", "LOCK", "GRASP"])
    monkeypatch.setattr(worker, "os", SimpleNamespace(read=lambda *_: (next(commands) + " sample\n").encode()))
    data = station.run("sample")
    assert [w for w in station.arm.writes if w != "joint"] == [
        "hold", ("grip", .075, 1.), "hold", "hold", ("grip", .055, 1.)]
    expected = [[-1,2,.5],[-1,2,.5],[2,-2,-3]]
    assert [e["offset_xyz_mm"] for state,e in events if state == "trimmed"] == expected
    assert [e["offset_xyz_mm"] for e in data["trim_history"]] == expected
    assert data["offset_xyz_mm"] == expected[-1] and data["arrival"]["joints_rad"] == list(initial)
    np.testing.assert_allclose(data["target_xyz_mm"], p5.P5_XYZ_MM + expected[-1])
    reset.validate_handover(data, 19, "sample", expected_trim=(0,0,-.5), expected_position=expected[-1])
    with pytest.raises(ValueError):
        reset.validate_handover(data, 19, "sample", expected_position=expected[0])
    for position in ([0,0,0], [0,0,4], None):
        with pytest.raises(ValueError):
            reset.validate_handover(dict(data, offset_xyz_mm=position), 19, "sample")
    bad = dict(data["trim_history"][0])
    bad.pop("offset_xyz_mm")
    with pytest.raises(ValueError):
        reset.validate_handover(dict(data, trim_history=[bad,*data["trim_history"][1:]]), 19, "sample")
    verify_trim_export(tmp_path, data)


def test_restore_position_and_reject_implicit_changes(trim_station):
    station = trim_station
    station.trim((0,0,0), [1,1,1])
    count = len(station.arm.writes)
    with pytest.raises(ValueError, match="必须包含"):
        station.trim((0,0,.5))
    with pytest.raises(ValueError, match="目标未改变"):
        station.trim((0,0,0), [1,1,1])
    assert len(station.arm.writes) == count
    station.trim((0,0,0), reset.NO_TRIM)
    reset.goal(19).check(station.arm.q)
    assert station.trims[-1]["offset_xyz_mm"] == [0.,0.,0.]


def test_position_gui_boundaries_and_ack(qt_app, tmp_path, monkeypatch):
    ui = reset_ui.ResetDialog(20, tmp_path)
    sent = []
    monkeypatch.setattr(ui.proc, "start", lambda *_: None)
    monkeypatch.setattr(ui.proc, "write", lambda data: sent.append(data) or len(data))
    ui.show()
    ui.precheck.click()
    ui.receive(dict(state="ready", seconds=2, gap=70))
    ui.clear.setChecked(True)
    ui.go.click()
    assert not ui.position_step.isEnabled() and not any(b.isEnabled() for b in ui.position_buttons.values())
    ui.receive(dict(state="arrived", gap=70, mm=.5, deg=.12, delta_xyz_mm=[0,0,.5]))
    assert ui.position_values == (-2.,4.,2.) and not ui.position_buttons[1,1].isEnabled()
    assert "(-2.00, +4.00, +2.50)" in ui.measured_xyz.text()
    ui.position_buttons[0,1].click()
    ui.trim_clear.setChecked(True)
    ui.position_step.setCurrentIndex(2)
    ui.position_buttons[1,-1].click()
    assert not ui.trim_apply.isEnabled() and not ui.position_buttons[2,1].isEnabled()
    ui.position_step.setCurrentIndex(1)
    ui.position_buttons[2,1].click()
    assert ui.position_values == (-1.5,2.,3.) and not ui.position_buttons[2,1].isEnabled()
    assert not ui.width.isEnabled() and not ui.lock.isEnabled() and len(sent) == 1
    ui.trim_clear.setChecked(True)
    ui.trim_apply.click()
    assert sent[-1] == f"POSE 1 -1.5 2 3 0 0 0 {ui.request}\n".encode()
    assert ui.stop.isEnabled() and not ui.position_step.isEnabled()
    event = dict(state="trimmed", sequence=1, trim_deg=[0,0,0], mm=.2, deg=.1,
                 gap=70, delta_xyz_mm=[.2,0,0])
    with pytest.raises(ValueError):
        ui.receive(event)
    with pytest.raises(ValueError):
        ui.receive(dict(event, offset_xyz_mm=[-1.,2.,3.]))
    ui.receive(dict(event, offset_xyz_mm=[-1.5,2.,3.]))
    assert ui.applied_position == (-1.5,2.,3.) and "(-1.30, +2.00, +3.00)" in ui.measured_xyz.text()
    ui.trim_buttons[2,1].click()
    ui.restore_position.click()
    assert ui.position_values == (-2.,4.,2.) and ui.trim_values == (0,0,.5)
    ui.undo_trim.click()
    assert ui.position_values == ui.applied_position and ui.trim_values == (0,0,0)
    ui.trim_buttons[2,1].click()
    ui.trim_clear.setChecked(True)
    ui.trim_apply.click()
    assert sent[-1] == f"POSE 2 -1.5 2 3 0 0 0.5 {ui.request}\n".encode()
    ui.receive(dict(event, sequence=2, trim_deg=[0,0,.5], offset_xyz_mm=[-1.5,2.,3.]))
    ui.jaw_clear.setChecked(True)
    ui.apply.click()
    ui.receive(dict(state="adjusted", gap=90, width=90))
    ui.restore_position.click()
    assert not ui.lock.isEnabled()
    ui.undo_trim.click()
    ui.lock.click()
    ui.receive(dict(state="locked", gap=90))
    assert not ui.restore_position.isEnabled() and not ui.position_step.isEnabled()
    assert not any(b.isEnabled() for b in ui.position_buttons.values())
    ui.hide()
