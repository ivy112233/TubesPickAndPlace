"""PPO operator UI and the local confirmation boundary, without devices."""

import io
import json
import os
import subprocess
import tkinter as tk
from tkinter import simpledialog
from types import SimpleNamespace

import pytest

from . import deploy, slots
from .test_live import bench
from .test_startup import ag7_stop, virtual_station
from tube_sorting.visual_servo.interface import gui
from . import gui as ppo_gui


@pytest.mark.parametrize("flags, backend", [
    ([], "simulation"), (["--physical"], "physical"), (["--grid02"], "simulation"),
    (["--grid02", "--physical"], "physical"),
])
def test_gui_entry_uses_ppo(monkeypatch, flags, backend):
    calls = []
    monkeypatch.setattr(ppo_gui, "launch", lambda config, **kw: calls.append(kw))
    assert gui.main(flags) == 0
    assert calls == [{"backend": backend}]


def test_rack_mask_matches_stream_validation():
    for rack in "AB":
        assert len(ppo_gui.available_slots(rack)) == 64
        for row in "ABCDEFGHJK":
            for col in range(1, 11):
                slot = f"{row}{col}"
                pair = ("A" + slot, "BE4") if rack == "A" else ("AG4", "B" + slot)
                if slot in ppo_gui.available_slots(rack):
                    assert slots.select(*pair) == pair
                else:
                    with pytest.raises(ValueError):
                        slots.select(*pair)


@pytest.mark.parametrize("mode", ["check", "single", "pick"])
def test_selected_slots_pass_to_runner_without_operator_input(monkeypatch, tmp_path, mode):
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: calls.append((args, kw)))
    ppo_gui.start_process(tmp_path, mode, ("AF5", "BF3"))
    (args, kw), = calls
    assert args[2:9] == ["-m", "ppo", mode, "--source", "AF5", "--dest", "BF3"]
    flags = [] if mode == "check" else ["--gui-parent", str(os.getpid())]
    assert args[9:] == flags + (["--press"] if mode == "single" else [])
    assert kw["cwd"] == tmp_path and kw["stdin"] == subprocess.DEVNULL
    if mode == "single":
        assert kw["env"]["PPO_GUI_SINGLE"] == "AF5 BF3 PRESS"
    with pytest.raises(ValueError):
        ppo_gui.start_process(tmp_path, mode, ("AF5", "BD10"))
    assert len(calls) == 1


def test_after_press_worker_gets_previous_slots(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: args)
    args = ppo_gui.start_process(tmp_path, "after_press", ("AG4", "BD4"))
    assert args[-3:] == ["--after-press", "AG4", "BD4"]
    assert "--after-press" not in ppo_gui.start_process(tmp_path, "prepare", ("A", "B"))


def test_stop_and_close_wait_for_worker(monkeypatch, tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    calls = []
    process = SimpleNamespace(terminate=lambda: calls.append("stop"))
    monkeypatch.setattr(ppo_gui, "start_process", lambda *args: process)
    monkeypatch.setattr(ppo_gui, "read_output", lambda *args: None)
    try:
        app = ppo_gui.PpoApplication(root, tmp_path)
        assert app.process is None and app.mode == "check"
        app.choose("A", "F5")
        app.choose("B", "D5")
        assert app.pair == ("AG4", "BE4")
        app.run_button.invoke()
        app.choose("A", "G4")
        assert app.pair == ("AG4", "BE4") and not app.grids["A"].enabled
        app.stop_button.invoke()
        app.close()
        assert calls == ["stop"] and app.process is process and root.winfo_exists()
    finally:
        root.destroy()


def test_grid02_prepares_before_allowing_one_explicit_selection(monkeypatch, tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    calls = []
    pipe = io.StringIO()
    monkeypatch.setattr(ppo_gui, "start_process", lambda *args: calls.append(args) or SimpleNamespace(stdin=pipe))
    monkeypatch.setattr(ppo_gui, "read_output", lambda *args: None)
    try:
        app = ppo_gui.PpoApplication(root, tmp_path, physical=True)
        assert calls == [(tmp_path, "prepare", ("A", "B"))]
        app.choose("A", "F5")
        app.run_button.invoke()
        assert app.pair == ("A", "B") and not pipe.getvalue()
        run = tmp_path / "output/ppo/20261225_inventory"
        run.mkdir(parents=True)
        inventory = {rack: dict.fromkeys(ppo_gui.SLOTS, None) for rack in "AB"}
        inventory["A"].update(F5=True, F6=False, A1=True)
        inventory["B"].update(F3=False, F4=True)
        (run / "inventory.json").write_text(json.dumps(inventory))
        app.events.put(str(run))
        app.poll()
        assert app.run_button.instate(["disabled"]) and not app.ready
        app.events.put("GRID02_READY " + run.name)
        app.poll()
        assert app.ready and app.grids["A"].enabled
        app.choose("A", "A1")
        app.choose("A", "F6")
        app.choose("B", "F4")
        assert app.pair == ("A", "B")
        app.choose("A", "F5")
        assert app.run_button.instate(["disabled"])
        app.choose("B", "F3")
        assert not pipe.getvalue() and "无二次确认" in app.note.get()
        app.run_button.invoke()
        app.run_button.invoke()
        assert len(calls) == 1 and pipe.getvalue() == run.name + " single AF5 BF3\n"
        assert not app.ready and not app.grids["B"].enabled
        assert "自动开始" in app.status.get()
        assert "按压" in app.run_button.cget("text")
        app.events.put("试管臂 fake，检查通过后自动执行。")
        app.poll()
        assert "自动执行" in app.status.get()
        assert not app.stop_button.instate(["disabled"])
        app.finish(1)
        assert "本次库存未更新" in app.status.get()
    finally:
        root.destroy()


def test_three_manual_selections_refresh_after_each_success(monkeypatch, tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    workers = []

    def launch(project, mode, pair):
        i = len(workers)
        assert mode == ("after_press" if i else "prepare")
        assert pair == ((f"AF{4+i}", f"BF{2+i}") if i else ("A", "B"))
        worker = SimpleNamespace(stdin=io.StringIO())
        workers.append(worker)
        return worker

    monkeypatch.setattr(ppo_gui, "start_process", launch)
    monkeypatch.setattr(ppo_gui, "read_output", lambda *_: None)
    try:
        app = ppo_gui.PpoApplication(root, tmp_path, physical=True)
        inventory = {rack: dict.fromkeys(ppo_gui.SLOTS, False) for rack in "AB"}
        inventory["A"].update(F5=True, F6=True, F7=True)
        for index in range(4):
            assert len(workers) == index + 1 and not app.ready
            assert app.pair == ("A", "B") and app.run_button.instate(["disabled"])
            survey = tmp_path / f"output/ppo/{index}_inventory"
            survey.mkdir(parents=True)
            (survey / "inventory.json").write_text(json.dumps(inventory))
            app.events.put(str(survey))
            if index == 1:
                stale = json.loads(json.dumps(inventory))
                stale["A"]["F5"], stale["B"]["F3"] = True, None
                (survey / "inventory.json").write_text(json.dumps(stale))
                app.events.put(f"GRID02_RESULT_REVIEW {survey.name} r1 AF5（有管） BF3（待确认） 30")
                app.poll()
                assert not app.ready and app.grids["A"].occupancy["F5"] is True
                app.review_dialog.grid_slaves(row=2, column=1)[0].invoke()
                assert workers[-1].stdin.getvalue() == f"{survey.name} confirm_result r1\n"
                workers[-1].stdin.truncate(0)
                workers[-1].stdin.seek(0)
                (survey / "confirmed_inventory.json").write_text(json.dumps(inventory))
            app.events.put("GRID02_READY " + survey.name)
            app.poll()
            assert app.ready and app.run_button.instate(["disabled"])
            assert not workers[-1].stdin.getvalue()
            assert all(grid.occupancy == inventory[rack] for rack, grid in app.grids.items())
            if index == 3:
                break
            src, dst = f"F{5+index}", f"F{3+index}"
            app.choose("A", src)
            app.choose("B", dst)
            app.run_button.invoke()
            assert workers[-1].stdin.getvalue() == f"{survey.name} single A{src} B{dst}\n"
            run = survey.parent / f"{index}_single"
            run.mkdir()
            result = dict(status="single_completed", pair=[f"A{src}", f"B{dst}"], press_executed=True)
            if index == 1:
                result.update(press_executed=False, operator_confirmed_seated=True, press_retracted=True)
            (run / "complete.json").write_text(json.dumps(result))
            app.events.put(str(run))
            app.events.put(0)
            app.poll()
            inventory["A"][src], inventory["B"][dst] = False, True
    finally:
        root.destroy()


@pytest.mark.parametrize("case", ["pick", "failed", "cancelled", "missing_press", "closing"])
def test_no_auto_return_after_hold_or_incomplete_run(tmp_path, case):
    mode = "pick" if case == "pick" else "single"
    result = dict(status=mode + "_completed", pair=["AG4", "BD4"], press_executed=case != "missing_press")
    (tmp_path / "complete.json").write_text(json.dumps(result))
    widget = SimpleNamespace(configure=lambda **kw: None, get=lambda: "", set=lambda _: None)
    app = SimpleNamespace(dismiss_review=lambda: None, set_busy=lambda _: None, auto_prepare=True,
                          combo=widget, inventory_key=(tmp_path, True), run_button=widget, grids={},
                          out=tmp_path, mode=mode, pair=tuple(result["pair"]), status=widget,
                          selection=widget, station_error="", write=lambda _: None,
                          stopping=case == "cancelled", closing=case == "closing",
                          prepare=lambda: pytest.fail("unexpected automatic return"))
    ppo_gui.PpoApplication.finish(app, int(case == "failed"))


def test_partial_png_and_lazy_decode_error_retry(tmp_path, monkeypatch):
    path = tmp_path / "frame_wrist.png"
    ppo_gui.Image.new("RGB", (80, 60)).save(path)
    data = path.read_bytes()
    path.write_bytes(data[:-12])
    assert ppo_gui._preview_image(path, (40, 30)) is None
    path.write_bytes(data)

    def broken_chunk(*args, **kwargs):
        raise SyntaxError("broken PNG file (chunk)")

    with monkeypatch.context() as patch:
        patch.setattr(ppo_gui.Image.Image, "thumbnail", broken_chunk)
        assert ppo_gui._preview_image(path, (40, 30)) is None
    assert ppo_gui._preview_image(path, (40, 30)).size == (40, 30)


def test_incomplete_preview_does_not_block_review_or_next_poll(monkeypatch, tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    process = SimpleNamespace(stdin=io.StringIO())
    monkeypatch.setattr(ppo_gui, "start_process", lambda *_: process)
    monkeypatch.setattr(ppo_gui, "read_output", lambda *_: None)
    pending = []
    monkeypatch.setattr(root, "after", lambda ms, fn, *args: pending.append((fn, args)))

    def tick():
        callbacks, pending[:] = pending[:], []
        for fn, args in callbacks:
            fn(*args)

    try:
        app = ppo_gui.PpoApplication(root, tmp_path, physical=True)
        for view in app.previews.values():
            monkeypatch.setattr(view, "winfo_width", lambda: 160)
            monkeypatch.setattr(view, "winfo_height", lambda: 120)
        out = tmp_path / "output/ppo/current"
        out.mkdir(parents=True)
        before = out / "before_lift_side.png"
        ppo_gui.Image.new("RGB", (640, 480)).save(before)
        app.events.put(str(out))
        tick()
        previous = app.photos[1]
        lift = out / "lift_side.png"
        data = before.read_bytes()
        lift.write_bytes(data[:50])
        os.utime(lift, ns=(before.stat().st_mtime_ns + 1,) * 2)
        (out / "lift_wrist.png").write_bytes(data)
        app.events.put("GRID02_LIFT_REVIEW current abc 155 222 30")
        tick()
        assert app.photos[1] is previous and 0 in app.photos
        dialog = app.review_dialog
        after = dialog.grid_slaves(row=1, column=1)[0]
        assert not after.cget("image")
        with lift.open("ab") as stream:
            stream.write(data[50:])
        tick()
        assert app.photos[1][0][0] == lift and after.cget("image")
        assert not process.stdin.getvalue()
        dialog.grid_slaves(row=2, column=1)[0].invoke()
        assert process.stdin.getvalue() == "current confirm_lift abc\n"
    finally:
        root.destroy()


@pytest.mark.parametrize("decision", ["confirm", "stop", "worker_exit"])
@pytest.mark.parametrize("phase,values", [("lift", "155 222"), ("press", "0.236 0.237025"),
                                          ("reset", ".010 -.12"), ("result", "AF5（有管） BF3（空槽）")])
def test_review_only_responds_to_active_run(monkeypatch, tmp_path, decision, phase, values):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    pipe, stops = io.StringIO(), []
    process = SimpleNamespace(stdin=pipe, terminate=lambda: stops.append(True))
    monkeypatch.setattr(ppo_gui, "start_process", lambda *_: process)
    monkeypatch.setattr(ppo_gui, "read_output", lambda *_: None)
    try:
        app = ppo_gui.PpoApplication(root, tmp_path, physical=True)
        out = tmp_path / "output/ppo/current"
        out.mkdir(parents=True)
        for name in ("before_lift", "lift"):
            ppo_gui.Image.new("RGB", (640, 480)).save(out / f"{name}_side.png")
        app.events.put(str(out))
        app.events.put(f"GRID02_{phase.upper()}_REVIEW old abc {values} 30")
        app.poll()
        assert app.review_dialog is None
        app.events.put(f"GRID02_{phase.upper()}_REVIEW current abc {values} 30")
        app.poll()
        dialog = app.review_dialog
        assert dialog is not None and not pipe.getvalue()
        if decision == "worker_exit":
            app.finish(1)
        else:
            dialog.grid_slaves(row=2, column=int(decision == "confirm"))[0].invoke()
        assert app.review_dialog is None
        assert pipe.getvalue() == (f"current confirm_{phase} abc\n" if decision == "confirm" else "")
        assert bool(stops) == (decision == "stop")
    finally:
        root.destroy()


@pytest.mark.parametrize("mode", ["inventory", "pick"])
@pytest.mark.parametrize("answer", [None, "RUN STREAM PICK AG4"])
def test_gui_cancel_or_wrong_pair_never_opens_session(monkeypatch, tmp_path, mode, answer):
    root = SimpleNamespace(withdraw=lambda: None, destroy=lambda: None)
    monkeypatch.setattr(tk, "Tk", lambda: root)
    monkeypatch.setattr(simpledialog, "askstring", lambda *a, **kw: answer)
    rig = SimpleNamespace(is_set=lambda: False, session=lambda: pytest.fail("opened devices"))
    monkeypatch.setattr(deploy, "Rig", lambda *a: rig)
    monkeypatch.setattr(deploy, "binding", lambda: dict(channel="fake", serial="test"))
    setup = SimpleNamespace(pair=("AF5", "BF3") if mode == "pick" else deploy.PAIR, cfg=None)
    with pytest.raises(ValueError, match="未确认"):
        deploy.manual(mode, tmp_path, setup, gui_parent=os.getppid())
    assert not (tmp_path / "operator.json").exists()


@pytest.mark.parametrize("clicked", [None, "AG4 BE4 PRESS", "AF5 BF3"])
def test_gui_single_requires_click_for_requested_pair(monkeypatch, tmp_path, clicked):
    monkeypatch.delenv("PPO_GUI_SINGLE", raising=False)
    if clicked:
        monkeypatch.setenv("PPO_GUI_SINGLE", clicked)
    monkeypatch.setattr(deploy, "binding", lambda: pytest.fail("checked hardware"))
    with pytest.raises(ValueError, match="GUI 抓放请求"):
        deploy.manual("single", tmp_path, SimpleNamespace(pair=("AF5", "BF3")),
                      press=True, gui_parent=os.getppid())


def test_gui_parent_loss_latches_stop(tmp_path):
    rig = deploy.Rig({}, tmp_path)
    rig.gui_parent = -1
    assert rig.is_set()
    rig.gui_parent = os.getppid()
    assert rig.is_set()


def test_gui_single_with_virtual_arm(bench, tmp_path, monkeypatch):
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, fault="already")
    plant.enable_at_rest = lambda *args: calls.append("enable")
    monkeypatch.setattr(deploy, "gui_confirm", lambda *_: pytest.fail("unexpected dialog"))
    monkeypatch.setenv("PPO_GUI_SINGLE", "AG4 BE4 PRESS")
    deploy.manual("single", tmp_path, bench[0], press=True, gui_parent=os.getppid())
    assert calls == ["read", "register", "enable"]
    assert plant.survey.allow_center_refit
    assert "PPO_GUI_SINGLE" not in os.environ
    assert plant.released and plant.hold_requests == 1
    assert json.loads((tmp_path / "operator.json").read_text())["confirmation"] == "gui_click"
    assert plant.jaws == [.010, .0051, .012, 0., .010]
    assert len(plant.vertical_moves) == 2 and plant.vertical_moves[0] == .236
    assert "按压一次" in ppo_gui.result_text(tmp_path, "single", ("AG4", "BE4"))
    with pytest.raises(ValueError):
        ppo_gui.result_text(tmp_path, "single", ("AF5", "BF3"))


def test_gui_restart_from_ag7_reaches_new_survey(bench, tmp_path, monkeypatch):
    setup = deploy.offline(tmp_path, pair=("AG7", "BE7"), include_high=False, check_press=True)
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, fault="camera", initial=ag7_stop())
    monkeypatch.setenv("PPO_GUI_SINGLE", "AG7 BE7 PRESS")
    # End at the first request for fresh rack images, before the next grasp.
    with pytest.raises(RuntimeError, match="No new image"):
        deploy.manual("single", tmp_path, setup, press=True, gui_parent=os.getppid())
    assert calls == ["read", "enable", "move", "register"]
    assert not plant.jaws and not plant.poses and plant.hold_requests == 1


def test_missing_press_never_reports_completion(tmp_path):
    record = dict(status="single_completed", pair=["AG4", "BE4"], press_executed=False)
    (tmp_path / "complete.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="按压"):
        ppo_gui.result_text(tmp_path, "single", ("AG4", "BE4"))
    record["operator_confirmed_seated"] = True
    (tmp_path / "complete.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="按压"):
        ppo_gui.result_text(tmp_path, "single", ("AG4", "BE4"))


def test_inventory_covers_restricted_slots_and_never_uses_offline_data(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    try:
        run = tmp_path / "output/ppo/20261219_single"
        run.mkdir(parents=True)
        data = {r: dict.fromkeys(ppo_gui.SLOTS, None) for r in "AB"}
        data["A"].update(A1=True, G4=True, K10=False)
        data["B"].update(D5=False, E4=False)
        (run / "inventory.json").write_text(json.dumps(data))
        offline = run.parent / "20261220_check"
        offline.mkdir()
        (offline / "inventory.json").write_text(json.dumps({"A": data["B"], "B": data["A"]}))
        app = ppo_gui.PpoApplication(root, tmp_path)
        assert not app.grids["A"].occupancy
        app.refresh_inventory(run)
        app.out = offline
        app.refresh_images()
        for rack, grid in app.grids.items():
            assert grid.occupancy == data[rack]
            assert sum(grid.type(i) == "oval" for i in grid.find_all()) == 100
        grid = app.grids["A"]
        assert grid.itemcget("A1", "fill") == grid.itemcget("G4", "fill") != grid.itemcget("K10", "fill")
        assert grid.itemcget("A2", "fill") != grid.itemcget("K10", "fill")
        app.mode = "single"
        app.out = run.parent / "20261221_single"
        app.refresh_images()
        app.finish(1)
        assert "本次库存未更新" in app.status.get()
        assert grid.occupancy == data["A"]
        app.out.mkdir()
        data["A"]["A1"] = False
        (app.out / "inventory.json").write_text(json.dumps(data))
        app.refresh_images()
        app.finish(1)
        assert "本次库存未更新" not in app.status.get()
        assert grid.occupancy["A1"] is False
        (run / "operator.json").write_text(json.dumps(dict(mode="single", pair=app.pair)))
        (run / "live.jsonl").touch()
        app.refresh_inventory(run)
        assert grid.occupancy["G4"] is None and app.grids["B"].occupancy["E4"] is None
        assert grid.occupancy["A1"] is True
    finally:
        root.destroy()


@pytest.mark.parametrize("fault", ["already", ""])
def test_inventory_only_observes_at_obs3(bench, tmp_path, monkeypatch, fault):
    plant, calls = virtual_station(bench, tmp_path, monkeypatch, fault=fault)
    monkeypatch.setattr(deploy, "gui_confirm", lambda messages, phrase: calls.append(phrase))
    deploy.manual("inventory", tmp_path, bench[0], gui_parent=os.getppid())
    assert calls[0] == "RUN INVENTORY" and calls[-1] == "register"
    assert plant.survey.inventory_only and not plant.poses and not plant.jaws
    assert plant.survey.allow_center_refit
    assert calls.count("move") == (0 if fault else 1)
    assert json.loads((tmp_path / "complete.json").read_text())["status"] == "inventory_completed"


def test_inventory_launch_has_no_slot_arguments(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: args)
    args = ppo_gui.start_process(tmp_path, "inventory", ("AF5", "BF3"))
    assert args[4:] == ["inventory", "--gui-parent", str(os.getpid())]


def test_default_gui_only_checks_model(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    calls = []
    monkeypatch.setattr(ppo_gui, "start_process", lambda *a: calls.append(a) or object())
    monkeypatch.setattr(ppo_gui, "read_output", lambda *a: None)
    try:
        app = ppo_gui.PpoApplication(root, tmp_path)
        assert app.model_only and tuple(app.modes) == ("check",)
        app.choose("A", "F5")
        app.run_button.invoke()
        assert calls == [(tmp_path, "model", ("AG4", "BE4"))]
    finally:
        root.destroy()
