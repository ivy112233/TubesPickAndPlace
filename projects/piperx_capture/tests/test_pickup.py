"""Isolated bridge tests. No device access and no live worker process."""
from contextlib import contextmanager, nullcontext
import json
from types import SimpleNamespace

import h5py
import pytest
from PyQt5.QtCore import QProcess
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QDialog

from piperx_capture import desktop, live, p5, p5_ui, pickup, pickup_worker
from piperx_capture.demo import simulate, synthetic_split
from piperx_capture.episode import export_session
from piperx_capture.pickup_ui import PickupDialog
from piperx_capture.signals import SERIALS, TOP, WRIST, ADAPTER


@pytest.fixture
def report(tmp_path, monkeypatch):
    runs = tmp_path/"runs"
    folder = runs/"run"
    folder.mkdir(parents=True)
    monkeypatch.setattr(pickup, "RUNS", runs)
    def build(request="request", **updates):
        config = dict(capture_request=request, capture_trial=1, policy="v8c", run_id="run")
        report = dict(policy="v8c", task="pick_from_table", outcome="p5_reached", color="red",
                      can_port="can1", can_transport=dict(channel="can1", serial=ADAPTER, bitrate=1000000,
                                                          operstate="UP", state="ERROR-ACTIVE"),
                      cameras={k:dict(serial=SERIALS[k]) for k in (TOP, WRIST)},
                      p5_at_trigger=dict(position_error_mm=5.8), p5_position_radius_mm=6,
                      events=dict(held=60, p5=100),
                      hold=dict(sent=True, confirmed=True, feedback_rad=[0.]*6))
        report.update(updates)
        (folder/"config_snapshot.json").write_text(json.dumps(config))
        (folder/"result.json").write_text(json.dumps(report))
        return folder
    return build


@pytest.mark.parametrize("changes", [
    dict(request="old"), dict(color="yellow"), dict(policy="roll-jepa-e3-c"),
    dict(outcome="operator_stop"), dict(outcome="hold_unconfirmed"),
    dict(hold=dict(confirmed=False)), dict(error="camera disconnected"), dict(events={"p5":3}),
    dict(can_port="can0"), dict(can_transport={"channel":"can1","serial":"A"}),
    dict(p5_at_trigger=dict(position_error_mm=6.1)), dict(p5_at_trigger=None),
    dict(cameras={TOP:dict(serial="invalid")})])
def test_requires_own_run_and_confirmed_hold(report, changes):
    with pytest.raises(ValueError):
        pickup.handover(report(**changes), "request", 1, "v8c")


def test_color_gate_and_native_authorization():
    vp = pickup_worker.load_backend()
    panel = pickup_worker.planned_panel(vp, "v8c", "red")
    blue = ("green", (1,2,3,4))
    red = ("red", (1,2,3,4))
    assert not panel.eligible(None, blue)
    assert panel.eligible(None, red)
    assert not panel.publish(red, dict(latency_ms=9))
    assert not panel.claim(red)
    panel.displayed = panel.preview
    panel.authorize()
    assert not panel.eligible(None, blue) and not panel.claim(red)
    assert panel.eligible(None, red)
    panel.publish(red, dict(latency_ms=9))
    panel.displayed = panel.preview
    panel.authorize()
    assert panel.claim(red)


def test_selection_is_offline_and_resets_are_separate(tmp_path, qt_app):
    ledger = p5_ui.Ledger(tmp_path)
    for row, i in enumerate((*range(19, 55), *range(1, 19))):
        ledger.table.setCurrentCell(row, 0)
        assert ledger.current_trial() == i
        assert ledger.table.item(row, 0).text().strip() == f"{i:02d}"
        assert ("自主取盒" in ledger.start.text()) == (i <= 18)
        assert pickup.automatic(i) == (i <= 18)
    with pytest.raises(ValueError):
        pickup.expected(19, "v8c")
    with pytest.raises(ValueError):
        p5_ui.P5Recording(None, {}, tmp_path, 1)
    with pytest.raises(ValueError, match="交接"):
        p5_ui.P5Recording(None, {}, tmp_path/"record", 19)


def wait_for(check):
    for _ in range(200):
        if check():
            return
        QTest.qWait(10)
    assert check()


@pytest.mark.parametrize("action", ("success", "cancel", "nonzero", "stale"))
def test_two_confirmations_and_qprocess(tmp_path, report, qt_app, monkeypatch, action):
    ui = PickupDialog(1, tmp_path)
    folder = report(ui.request if action != "stale" else "old")
    # A separate, harmless Python child speaks the same pipe protocol.
    code = """
import sys, json
def send(kind):
    print('@@P5_PICK@@' + json.dumps(dict(state=kind,folder=sys.argv[1])), flush=True)
send('ready')
if sys.stdin.readline().strip() != 'GO ' + sys.argv[2]:
    sys.exit(2)
send('starting')
send('released')
sys.exit(int(sys.argv[3]))
"""
    native = ui.proc.start
    def fake_start(program, args):
        assert args[2] == "piperx_capture.pickup_worker"
        native(program, ["-u","-c",code,str(folder),ui.request,str(int(action == "nonzero"))])
    monkeypatch.setattr(ui.proc, "start", fake_start)
    ui.show()
    assert not ui.go.isEnabled() and not ui.enter.isEnabled()
    ui.precheck.click()
    wait_for(lambda:ui.phase == "ready")
    ui.launch()
    assert not ui.sent
    if action == "cancel":
        ui.reject()
    else:
        ui.clear.setChecked(True)
        ui.go.click()
        assert ui.sent
    wait_for(lambda:ui.phase in ("failed", "handover"))
    assert ui.proc.state() == QProcess.NotRunning and not ui.enter.isEnabled()
    if action == "success":
        assert ui.evidence["policy"] == "v8c"
        ui.manual.setChecked(True)
        ui.enter.click()
        assert ui.result() == QDialog.Accepted
    else:
        assert ui.phase == "failed" and not ui.manual.isEnabled() and ui.evidence is None
        ui.reject()


def test_reconnect_does_not_repeat_motion(tmp_path, report, qt_app, monkeypatch):
    sequence = []
    evidence = pickup.handover(report(), "request", 1, "v8c")
    def dialog(self):
        if self.phase == "idle":
            sequence.append("pick")
            self.evidence = evidence
            self.phase = "handover"
        sequence.append("manual")
        self.manual.setChecked(True)
        return QDialog.Accepted
    @contextmanager
    def devices(config):
        sequence.append("passive")
        if sequence.count("passive") == 1:
            raise ValueError("camera busy")
        yield object()
    def recording(self):
        assert self.handover == evidence and self.which.count() == 1
        sequence.append("record")
        self.writer.shutdown()
    monkeypatch.setattr(PickupDialog, "exec_", dialog)
    monkeypatch.setattr(desktop, "open_rig", devices)
    monkeypatch.setattr(p5_ui.P5Recording, "run", recording)
    desktop.session("record", None, tmp_path, lambda _:dict(synthetic_split(),sim=False), p5_trial=1)
    assert sequence == ["pick", "manual", "passive", "manual", "passive", "record"]


def test_one_handover_one_take_and_training_metadata(tmp_path, report, qt_app, monkeypatch):
    evidence = pickup.handover(report(), "request", 1, "v8c")
    config = dict(synthetic_split(), sim=False)
    rig = live.Rig()
    rig.mask = object()
    rig._ready = lambda: None
    session = tmp_path/"record_1"
    ui = p5_ui.P5Recording(rig, config, session, 1, handover=evidence)
    ui.act("r")
    simulate(rig.take, 35)
    ui.act("r")
    ui.job.result(timeout=4)
    def accept(dlg):
        assert dlg.fields["pickup_version"].isReadOnly()
        dlg.saved = p5.review(dlg.path, dict(result="合格", actual_grasp="居中", mass_g=123,
                                           pickup_version="other", sync_review="通过"), [])
    monkeypatch.setattr(p5_ui.Result, "exec_", accept)
    ui.register()
    ui.job.result(timeout=4)
    ui.writer.shutdown()
    assert ui.which.count() == 0
    with pytest.raises(ValueError):
        ui.make_take()
    [(raw, item)] = p5.history(tmp_path)
    assert item["pickup_handover"] == evidence and item["pickup_version"] == "v8c"
    assert not list(export_session(session))
    with h5py.File(session/"training/episode_0.hdf5") as f:
        assert json.loads(f.attrs["collection_trial"])["pickup_handover"] == evidence


@pytest.mark.parametrize("command", (b"", b"STOP\n", b"GO old\n", b"GO token\n"))
def test_worker_no_move_without_exact_authorization(tmp_path, report, monkeypatch, command):
    vp = pickup_worker.load_backend()
    from tube_box_transfer.hardware import piper_can
    calls = []
    path = report(request="token")
    (path/"config_snapshot.json").unlink()
    path.rename(tmp_path/"fixture")
    monkeypatch.setattr(live, "lease", lambda **kw:nullcontext())
    monkeypatch.setattr(piper_can, "driver_lease", nullcontext)
    monkeypatch.setattr(pickup_worker, "bind", lambda *a:lambda task:calls.append("identity"))
    monkeypatch.setattr(pickup_worker, "check_cancel", lambda:None)
    monkeypatch.setattr(pickup_worker.os, "read", lambda fd,n:command)
    monkeypatch.setattr(vp, "check_start_feedback", lambda setup:calls.append("feedback"))
    monkeypatch.setattr(vp, "model_info", lambda *a:{})
    monkeypatch.setattr(vp, "run_path", lambda *a:path)
    def fake_run(*args):
        calls.append("move")
        assert args[-1] == path
        report(request="token")
    monkeypatch.setattr(vp, "_execute", fake_run)
    setup = SimpleNamespace(task={})
    link = SimpleNamespace(action_horizon=50, pick_ensemble_steps=50)
    args = (vp,setup,link,1,"v8c","token","red")
    if command == b"GO token\n":
        assert pickup_worker.run(*args) == path
        assert calls == ["feedback", "identity", "move"]
    else:
        with pytest.raises(RuntimeError, match="未启动运动"):
            pickup_worker.run(*args)
        assert not calls


def test_stop_request_and_loss_of_parent_abort_before_drawing(monkeypatch):
    vp = pickup_worker.load_backend()
    panel = pickup_worker.planned_panel(vp, "v8c", "red")
    monkeypatch.setattr(pickup_worker.select, "select", lambda *a:([0], [], []))
    with pytest.raises(RuntimeError, match="停止"):
        panel.show(None, None)


def test_cancelled_before_pick_does_not_open_cameras(monkeypatch, tmp_path, qt_app):
    monkeypatch.setattr(PickupDialog, "exec_", lambda self:QDialog.Rejected)
    monkeypatch.setattr(desktop, "open_rig", lambda *_:pytest.fail("opened cameras"))
    desktop.session("record", None, tmp_path, lambda _:dict(synthetic_split(),sim=False), p5_trial=18)


def test_box_binding_uses_station_channel_and_all_serials(monkeypatch):
    vp = pickup_worker.load_backend()
    import record_real as station
    setup = vp.Setup(vp.verify_files("v8c"))
    binding = dict(channel="can1", serial=ADAPTER, operstate="UP", state="ERROR-ACTIVE",
                   bitrate=1000000, ifindex=11)
    monkeypatch.setattr(live, "resolve", lambda:binding)
    monkeypatch.setattr(station, "transport", lambda arm:binding)
    checked = []
    monkeypatch.setattr(station, "verify_cameras", lambda specs:checked.append(set(specs)))
    monkeypatch.setattr(vp, "check_start_feedback", lambda setup:None)
    pickup_worker.bind(vp, setup)
    assert setup.task["can_port"] == "can1" and setup.task["arm"] == "B"
    assert "side_d415" in checked[-1]
    binding["channel"] = "can0"
    with pytest.raises(ValueError, match="can1"):
        pickup_worker.bind(vp, setup)
