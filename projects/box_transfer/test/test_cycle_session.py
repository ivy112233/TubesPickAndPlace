from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import tkinter as tk

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import box_cycle as cycle
from tube_box_transfer import placement_session as panel
from tube_box_transfer.cycle_session import read_cycle_progress, load_cycle_plan
from tube_box_transfer.hardware.expert_stop import ExpertStop

PLAN = load_cycle_plan(PROJECT/"config/box_cycle_50.json")


def save_pair(root, name, number, *, picked=True, color=None, source=None, side="right"):
    t = PLAN["trials"][number-1]
    a, b = root/"place"/name, root/"pick"/name
    (a/"placement_mark").mkdir(parents=True)
    common = dict(cycle_sample=t, cycle_id=name, cycle_plan_id=PLAN["plan_id"], mass_g=123,
                  parameters=dict(side=side), cycle_trial=dict(x_m=t["x_mm"]/1000), push_mm=t["push_mm"])
    save = cycle.place.save
    save(a/"episode.json", dict(common, task="place_on_table"))
    save(a/"result.json", dict(outcome="success", box_color=color or t["color"], settled_frame=123))
    save(a/"capture.json", dict(complete=True))
    save(a/"placement_mark/bbox.json", dict(camera="global_d455", frame_index=123))
    if picked:
        b.mkdir(parents=True)
        save(b/"episode.json", dict(common, task="pick_from_table", handover=dict(holding="held"),
             recording_start="pickup_start_settled", recording_end="handover_settled",
             source=dict(color=t["color"], placement=str(source or a))))
        save(b/"result.json", dict(outcome="success", recording="complete"))
        save(b/"capture.json", dict(complete=True))


def test_pair_requires_matching_fixture_sides(tmp_path):
    save_pair(tmp_path, "left", 1, side="left")
    save_pair(tmp_path, "mixed", 2, side="left")
    save_pair(tmp_path, "other", 3, side="unknown")
    manifest = tmp_path/"pick/mixed/episode.json"
    episode = cycle.pick.read_json(manifest)
    episode["parameters"]["side"] = "right"
    cycle.place.save(manifest, episode)
    progress = read_cycle_progress(tmp_path/"place", tmp_path/"pick", PLAN)
    assert progress[1].complete and progress[1].side == "left"
    assert not progress[2].complete and 3 not in progress


def test_scoped_recovery_requires_both_recordings_and_same_cycle(tmp_path):
    save_pair(tmp_path, "a", 1)
    save_pair(tmp_path, "b", 1, picked=False)
    save_pair(tmp_path, "c", 2, picked=False)
    save_pair(tmp_path, "d", 3, color="green")
    save_pair(tmp_path, "e", 4, source="a")
    save_pair(tmp_path, "f", 5)
    (tmp_path/"pick/f/capture.json").write_text('{"complete":false}')
    save_pair(tmp_path, "g", 6)
    (tmp_path/"place/g/placement_mark/bbox.json").unlink()
    save_pair(tmp_path, "h", 7)
    cycle.place.save(tmp_path/"place/h/episode.json",
                     dict(collection_trial=PLAN["trials"][6], parameters=dict(side="right")))
    save_pair(tmp_path, "i", 8)
    (tmp_path/"pick/i/result.json").write_text('{')
    save_pair(tmp_path, "j", 9)
    manifest = tmp_path/"pick/j/episode.json"
    episode = cycle.pick.read_json(manifest)
    episode["handover"]["holding"] = "unknown"
    cycle.place.save(manifest, episode)
    progress = read_cycle_progress(tmp_path/"place", tmp_path/"pick", PLAN)
    assert [i for i, a in progress.items() if a.complete] == [1]
    assert 7 not in progress and progress[1].mass_g == 123
    assert "取盒" in progress[2].status and "颜色" in progress[3].status
    assert "放盒" in progress[6].status
    assert not progress[9].complete
    # Clean separation from the older placement-only progress scanner.
    assert set(panel.read_progress(tmp_path/"place")) == {7}


@pytest.mark.parametrize("options", [["--trial", "51"], ["--trial", "1", "--seed", "2"],
                                     ["--panel", "--side", "invalid"], ["--trial", "4", "--pick-only", "foo"]])
def test_invalid_numbered_flags(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["cycle", "--execute", *options])
    monkeypatch.setattr(cycle, "bind_box_station", lambda *a: pytest.fail("connected"))
    with pytest.raises(SystemExit) as err:
        cycle.main()
    assert err.value.code == 2


def test_numbered_pair_persists_identity_and_rechecks_under_lease(monkeypatch, tmp_path):
    for name in ("config","data"):
        (tmp_path/name).symlink_to(PROJECT/name, target_is_directory=True)
    monkeypatch.setattr(cycle, "PROJECT", tmp_path)
    task = cycle.load_task("place_on_table")
    task["output_dir"] = str(tmp_path/"place")
    monkeypatch.setattr(cycle, "load_task", lambda name:task)
    monkeypatch.setattr(cycle.place, "load_task", lambda name:dict(task))
    def bind(task):
        task["can_transport"] = {"serial": "B"}
        return lambda t: None
    monkeypatch.setattr(cycle, "bind_box_station", bind)
    # An empty gripper can have the same width as a loaded one at startup.
    arm = SimpleNamespace(wait_for_feedback=lambda port:None, gripper_width_mm=lambda:57.10,
                          check_cancelled=lambda:None, joints=SimpleNamespace(msg=[0.]*6),
                          arm_status=SimpleNamespace(teach_status=0), joints_still=lambda:True,
                          controller_fault=lambda:"", motion_block=lambda:"", check_motion=lambda:None,
                          observed=lambda:SimpleNamespace(xyz_m=(.2,.0,.1), quat_xyzw=(0.,0.,0.,1.)))
    monkeypatch.setattr(cycle,"piper_session",lambda channel:nullcontext(arm))
    monkeypatch.setattr(cycle.pick,"run_with_stop_button",lambda *a:pytest.fail("nested GUI"))
    t = PLAN["trials"][43]
    def execute(robot, directory, task, fixture, rows, vision, notify):
        assert robot.joints.msg == [0.]*6
        via_zero = task["cycle_start"]["via_zero"]
        assert via_zero == (t["trial"] == 2)
        assert any(("零位停稳" if via_zero else "跳过回零") in m for m in messages)
        assert task["cycle_sample"] == t and task["mass_g"] == 223
        assert "collection_trial" not in task
        assert task["cycle_trial"]["x_m"] == t["x_mm"]/1000 and task["push_mm"] == t["push_mm"]
        cycle.place.save(directory/"capture.json",dict(complete=True))
        return 0, 3, t["color"], [1,2,3,4], {}
    monkeypatch.setattr(cycle.place,"execute",execute)
    def mark(directory, *args, **kwargs):
        (directory/"placement_mark").mkdir()
        cycle.place.save(directory/"placement_mark/bbox.json",dict(camera="global_d455",frame_index=3))
    monkeypatch.setattr(cycle.place,"mark",mark)
    monkeypatch.setattr(cycle.pick,"placement_context",lambda d:(None,dict(placement=str(d),color=t["color"]),None,None))
    def capture(robot, directory, task, profile, fixture, paths, result, moves, **kwargs):
        assert task["cycle_sample"] == t and kwargs["notify"]
        cycle.place.save(directory/"episode.json",dict(task,handover=dict(holding="unknown")))
        cycle.place.save(directory/"capture.json",dict(complete=True))
        result.update(recording="complete")
    monkeypatch.setattr(cycle.pick,"capture_to_p5",capture)
    sessions=[]
    monkeypatch.setattr(panel, "open_session", lambda *args, **kw:sessions.append((args, kw)))
    monkeypatch.setattr(sys, "argv", ["cycle", "--execute"])
    cycle.main()
    defaults, flags = sessions.pop()
    assert defaults[2] is None and not flags["preview"] and flags["startup"] is cycle.prepare_panel_can
    monkeypatch.setattr(sys, "argv", ["cycle", "--panel", "--trial", "44"])
    cycle.main()
    preview, flags = sessions.pop()
    assert preview[2] == 44 and flags["preview"] and flags["release"] is flags["startup"] is None
    monkeypatch.setattr(sys, "argv", ["cycle", "--trial", "44", "--execute"])
    cycle.main()
    (args, kw),=sessions
    assert args[2]==44 and not kw["preview"] and not kw["cycle_progress"]()
    assert not (tmp_path/"place").exists()
    messages=[]
    handover = args[6](t, "right", 223, ExpertStop(), messages.append)
    assert handover.target[0] == "handover" and handover.transport == {"serial": "B"}
    assert handover.jaw["holding_check"] == "operator" and "held_width_range_mm" not in handover.jaw
    assert handover.jaw["open_width_mm"] == 90 and callable(kw["release"])
    assert kw["cycle_progress"]()[44].complete
    assert any("放盒已完成" in m for m in messages)
    with pytest.raises(ValueError,match="已有完整配对"):
        args[6](t, "right", 223, ExpertStop(), messages.append)
    assert len(list((tmp_path/"place").iterdir())) == 1

    # After switching sides, both plans still share the same physical P5.
    assert kw["release"] is cycle.release_at_p5
    arm.joints.msg = list(handover.target[9:15])
    arm.observed = lambda:SimpleNamespace(xyz_m=handover.target[2:5], quat_xyzw=handover.target[5:9])
    checked = []
    def home(robot, channel, outside_y_m, table_z_m):
        checked.append("home")
        assert robot.stop_control is not None and table_z_m == pytest.approx(.078)
        robot.joints.msg = [0.]*6
    monkeypatch.setattr(cycle.P5Handover, "check_pose", lambda *_: pytest.fail("unexpected P5 gate"))
    monkeypatch.setattr(cycle.place, "home_parked_arm", home)
    messages.clear()
    t = PLAN["trials"][1]
    args[6](t, "left", 223, ExpertStop(), messages.append)
    assert kw["cycle_progress"]()[2].side == "left"
    assert checked == ["home"]
    assert kw["cycle_progress"]()[2].complete


@pytest.mark.parametrize("case", ["zero", "parked", "p5", "blocked", "incomplete", "stopped", "teaching", "playback"])
def test_start_before_fixture_view(monkeypatch, case):
    from unittest.mock import Mock
    arm = Mock()
    arm.controller_fault.return_value = arm.motion_block.return_value = ""
    arm.joints_still.return_value = True
    arm.arm_status.teach_status = {"teaching": 1, "playback": 3}.get(case, 0)
    arm.joints.msg = [0.]*6 if case == "zero" else [.25]*6
    p5 = cycle.Point("P5", (.51,-.019,.217), (0.,0.,0.,1.))
    fixture = SimpleNamespace(handover=p5, overhead_joints_rad=[.3]*6)
    via = case in ("p5", "incomplete", "stopped")
    arm.observed.return_value = p5 if via else cycle.Point("parked", (.2,0.,.1), p5.quat_xyzw)
    home, sweep, notify = Mock(), Mock(), Mock()
    def to_zero(*_):
        arm.joints.msg = [0.]*6
    if case == "p5":
        home.side_effect = to_zero
    if case == "blocked":
        sweep.side_effect = ValueError("桌面净空")
    if case == "stopped":
        home.side_effect = panel.ExpertStopped("停止")
    monkeypatch.setattr(cycle.place, "home_parked_arm", home)
    monkeypatch.setattr(cycle.place, "check_joint_sweep", sweep)
    args = (arm, "can0", fixture, .205, .078, notify)
    if case in ("zero", "parked", "p5"):
        start = cycle.prepare_cycle_start(*args)
        assert start["via_zero"] is via
        assert start["p0_start_rad"] == ([.25]*6 if case == "parked" else [0.]*6)
        sweep.assert_called_once_with(start["p0_start_rad"], fixture.overhead_joints_rad,
                                      .090, .205, .078, stay_outside=True, label="前往 P0")
    else:
        with pytest.raises((ValueError, panel.ExpertStopped)):
            cycle.prepare_cycle_start(*args)
        if case != "blocked":
            sweep.assert_not_called()
    assert home.call_count == int(via)
    arm.ensure_can_control.assert_not_called()
    arm.send_joints.assert_not_called()


@pytest.mark.parametrize("startup_failed", [False, True])
def test_pair_panel_select_resume_stop_and_wait(tmp_path, startup_failed):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    calls=[]
    releases=[]
    starts=[]
    def startup(control):
        starts.append(control)
        if startup_failed:
            raise ValueError("仍在示教")
        return "CAN 已就绪"
    def release(handover, control):
        releases.append(handover)
        if len(releases) == 1:
            raise ValueError("夹爪反馈过期")
    def collect(row,side,grams,control,notify):
        calls.append((row,side,grams))
        if len(calls)==1:
            save_pair(tmp_path,"01",row["trial"],side=side)
            return "P5 #44"
        assert control.requested.wait(3)
        control.check()
    def progress():
        return read_cycle_progress(tmp_path/"place",tmp_path/"pick",PLAN)
    def wait():
        limit=time.monotonic()+3
        while ui.worker is not None and time.monotonic()<limit:
            root.update()
            time.sleep(.01)
        assert not ui.worker
    try:
        ui=panel.PlacementPanel(root,PLAN["trials"],tmp_path,2,"right",None,
            ((138,412),(70,223)),collect,None,cycle_progress=progress,release=release,startup=startup)
        assert ui.start_button.instate(["disabled"])
        wait()
        assert len(starts)==1 and ui.start_button.instate(["!disabled"])
        assert ("仍在示教" if startup_failed else "CAN 已就绪") in ui.status.get()
        assert ui.selected==2 and not calls and not ui.home_button.winfo_manager()
        ui.start_release()
        assert not releases and ui.release_button.instate(["disabled"])
        ui.number.set("44")
        ui.number.event_generate("<<ComboboxSelected>>")
        root.update()
        assert ui.selected==44 and "绿盒" in ui.title.get() and "中载" in ui.title.get()
        assert ui.tree.set("44","格号")=="X5D1" and float(ui.x.get())==306.739
        assert all(entry.instate(["readonly"]) for entry in ui.inputs[:3])
        ui.inputs[0].set("左侧")
        ui.inputs[0].event_generate("<<ComboboxSelected>>")
        root.update()
        assert "左侧盒座" in ui.title.get()
        ui.mass.set("123")
        ui.start_button.invoke()
        wait()
        assert calls==[(PLAN["trials"][43],"left",123.)]
        assert ui.side.get() == "左侧" and progress()[44].side == "left"
        assert ui.selected==1 and ui.number.get()=="01" and ui.bar["value"]==1 and "1 / 50" in ui.summary.get()
        assert "停在 P5" in ui.status.get() and "Enter" in ui.status.get()
        assert not releases and ui.start_button.instate(["disabled"])
        ui.tree.selection_set("44")
        root.update()
        assert ui.start_button.instate(["disabled"]) and ui.mass.get()=="123"
        ui.tree.selection_set("3")
        root.update()
        ui.mass.set("128")
        ui.start()
        assert len(calls)==1 and ui.start_button.instate(["disabled"])
        ui.release_button.invoke()
        ui.start_release()
        wait()
        assert releases==["P5 #44"] and "夹爪反馈过期" in ui.status.get()
        assert ui.start_button.instate(["disabled"]) and ui.bar["value"]==1
        ui.release_button.invoke()
        wait()
        assert releases==["P5 #44"]*2 and "已松爪" in ui.status.get()
        assert ui.selected==3 and ui.mass.get()=="128" and len(calls)==1
        ui.start_release()
        assert not ui.worker and ui.release_button.instate(["disabled"])
        ui.start_button.invoke()
        ui.stop()
        wait()
        assert ui.selected==3 and ui.bar["value"]==1 and len(calls)==2
    finally:
        root.destroy()


def test_final_pair_can_release_without_a_next_selection(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    row = PLAN["trials"][-1]
    progress, releases = {}, []

    def collect(*args):
        progress[50] = panel.Attempt(row, True, "已配对", None, "right")
        return "last P5"

    def wait():
        end = time.monotonic() + 3
        while ui.worker is not None and time.monotonic() < end:
            root.update()
            time.sleep(.01)
        assert ui.worker is None

    try:
        ui = panel.PlacementPanel(root, [row], tmp_path, 50, "right", None, ((138,412),(70,223)),
                                  collect, None, cycle_progress=lambda: progress,
                                  release=lambda p5, control: releases.append(p5))
        focus = []
        monkeypatch.setattr(ui.release_button, "focus_set", lambda: focus.append("release"))
        root.update()
        ui.start_button.invoke()
        wait()
        assert ui.selected is None and ui.start_button.instate(["disabled"])
        assert ui.release_button.instate(["!disabled"]) and not releases
        # The hidden window can't take desktop focus. Invoke its Tk key callbacks directly.
        button = ui.release_button
        assert focus == ["release"]
        for key in ("<Return>", "<KP_Enter>"):
            binding = button.bind(key)
            assert binding
            command = binding.split("[", 1)[1].split()[0]
            assert root.tk.call(command) == "break"
        wait()
        assert releases == ["last P5"] and "全部配对已保存" in ui.status.get()
        assert ui.release_button.instate(["disabled"]) and ui.start_button.instate(["disabled"])
    finally:
        root.destroy()
