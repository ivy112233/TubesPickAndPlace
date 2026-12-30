"""P5 plan, review and retry tests. No physical devices or production files."""
import csv
import json
from collections import Counter

import h5py
import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from piperx_capture import live, p5, p5_ui, desktop
from piperx_capture.__main__ import load_config
from piperx_capture.demo import synthetic_split, simulate
from piperx_capture.episode import Take, next_path, export, export_session
from piperx_capture.signals import CAMERAS, GRIP, Sample, TOP

PASS = dict(result="合格", mass_g="324.5", actual_grasp="居中", sync_review="通过", push_count="1",
            regrasp_count="0", first_landing="半入座", balance="偏左", box_id="R1", pickup_version="v2")
PUSH = ["左", "边中", "1", "3", "偏航为主", "改善", "已入座", "3.4", "-2", "1", "-1", "人工分档", "已退清"]


def make(root, index=1, *, interrupted=False, gap=False):
    session = root/"record_1"
    take = Take(next_path(session, "raw"), dict(synthetic_split(), sim=False), p5_trial=index)
    if gap:
        send = take.frame
        def skip_one(camera, stamp, number, rgb, stencil=None, **kwargs):
            send(camera, stamp, number+int(camera == TOP and number >= 3), rgb, stencil, **kwargs)
        take.frame = skip_one
    simulate(take, 35)
    return take.finish("interrupted" if interrupted else "pending_review")


def test_matches_plan():
    rows = list(p5.TRIALS.values())
    assert [t["trial"] for t in rows] == list(range(1, 55))
    assert Counter(t["side"] for t in rows) == {"左":27, "右":27}
    assert all(t["pickup"] == "是" and t["planned_grasp"] == "自然夹持" and
               all(t[k] is None for k in p5.KEYS[6:11]) for t in rows[:18])
    assert Counter(t["p5_setting"] for t in rows[18:]) == dict.fromkeys(
        ["标准 P5", "仅平移", "仅旋转", "平移＋旋转"], 9)
    assert p5.PLAN["rows"][18] == [19,"否","绿","重","左","仅旋转",0,0,0,"Z",1.5,"夹持偏深"]
    assert p5.PLAN["rows"][-1] == [54,"否","红","轻","右","平移＋旋转",2,3,1,"X",.5,"夹持偏浅"]


def test_review_retry_and_csv(tmp_path):
    raw = make(tmp_path)
    with pytest.raises(ValueError, match="仅导出"):
        export(raw, tmp_path/"invalid.hdf5")
    for problem in ({"mass_g":""}, {"actual_grasp":""}, {"sync_review":"待查"},
                    {"push_count":"-1"}, {"push_count":"0"}, {"push_count":"1.5"}):
        with pytest.raises(ValueError):
            p5.review(raw, dict(PASS, **problem), [PUSH])
    with pytest.raises(ValueError, match="帧号"):
        p5.review(raw, PASS, [[*PUSH[:2], "5", "4", *PUSH[4:]]])
    p5.review(raw, dict(PASS, result="需补采", notes="抓姿偏差"), [PUSH])
    completed_resets = {i: (None, {"result": "合格"}) for i in range(19, 55)}
    assert p5.suggested({**completed_resets, **p5.progress(p5.history(tmp_path))}) == 1
    retry = make(tmp_path)
    assert retry != raw
    t = p5.review(retry, PASS, [PUSH])
    assert t["trial"] == 1 and t["dx_mm"] is None and t["measured_gap_mm"] == pytest.approx(31)
    assert t["record_id"] == retry.parent.name
    assert t["pushes"][0][0:2] == [t["record_id"], 1]
    with pytest.raises(ValueError):
        p5.review(retry, PASS, [])
    make(tmp_path, 2)
    make(tmp_path, 3, interrupted=True)
    records = p5.history(tmp_path)
    current = p5.progress(records)
    assert p5.suggested({**completed_resets, **current}) == 3
    assert [current[i][1]["result"] for i in range(1, 4)] == ["合格","待复核","需补采"]
    folder = p5.save_tables(tmp_path, records)
    def read(name):
        with (folder/name).open(encoding="utf-8-sig") as f:
            return list(csv.reader(f))
    sheet = read("采集清单.csv")
    assert len(sheet) == 55 and sheet[0] == p5.PLAN["columns"]
    assert [int(row[0]) for row in sheet[1:]] == list(range(1, 55))
    assert sheet[1][12:17] == ["合格","324.5","偏左","居中",retry.parent.name]
    assert sheet[1][6:11] == [""]*5 and sheet[19][6:11] == ["0","0","0","Z","1.5"]
    assert len(read("全部尝试.csv")) == 5 and len(read("逐推记录.csv")) == 3
    files = list(export_session(tmp_path/"record_1"))
    assert len(files) == 1
    with h5py.File(files[0], "r") as f:
        assert json.loads(f.attrs["collection_trial"]) == t
        assert set(f["observations/images"]) == set(CAMERAS)


def test_gaps_cannot_be_accepted(tmp_path):
    path = make(tmp_path, 19, gap=True)
    with h5py.File(path, "r") as f:
        trial = p5.read_attempt(f)
        assert trial["sync_review"] == "缺帧" and trial["frame_gaps"][TOP] == 1
    with pytest.raises(ValueError, match="跳帧"):
        p5.review(path, PASS, [])


def test_capture_order_and_resume():
    current = {}
    for trial in (*range(19, 55), *range(1, 19)):
        assert p5.suggested(current) == trial
        current[trial] = (None, {"result": "合格" if trial % 2 else "待复核"})
    assert p5.suggested(current) is None
    current[1] = current[54] = (None, {"result": "需补采"})
    assert p5.suggested(current) == 54
    current[54] = (None, {"result": "合格"})
    assert p5.suggested(current) == 1


@pytest.mark.parametrize("row,trial", [(0, 19), (35, 54), (36, 1), (53, 18)])
def test_ledger_selection_keeps_trial_number(tmp_path, qt_app, row, trial):
    ui = p5_ui.Ledger(tmp_path)
    assert ui.current_trial() == 19
    ui.table.setCurrentCell(row, 0)
    ui.choose()
    assert ui.selected == trial


def test_ledger_offline(tmp_path, qt_app, monkeypatch):
    raw = make(tmp_path, 19)
    ui = p5_ui.Ledger(tmp_path)
    ui.show()
    assert ui.current_trial() == 20
    ui.table.setCurrentCell(0, 0)
    seen = []
    monkeypatch.setattr(p5_ui, "play", lambda parent, path: seen.append(path))
    ui.show_raw()
    assert seen == [raw]
    assert ui.check.isEnabled() and not ui.start.isEnabled()
    assert "夹持偏深" in ui.detail.text()
    dlg = p5_ui.Result(raw)
    dlg.show()
    dlg.fields["result"].setCurrentText("合格")
    dlg.save()
    assert dlg.isVisible() and "确认" in dlg.info.text()
    dlg.fields["mass_g"].setText("210")
    dlg.fields["sync_review"].setCurrentText("通过")
    dlg.fields["actual_grasp"].setCurrentText("夹持偏深")
    dlg.confirm.setChecked(True)
    dlg.save()
    assert dlg.saved["result"] == "合格"
    ui.reload(19)
    assert not ui.start.isEnabled() and not ui.check.isEnabled()
    assert ui.current_trial() == 19
    ui.table.setCurrentCell(1, 0)
    assert ui.start.isEnabled() and "平移＋旋转" in ui.detail.text()
    ui.choose()
    assert ui.selected == 20


def test_p5_recording_persists_before_decision(tmp_path, qt_app, click, monkeypatch):
    config = dict(synthetic_split(), sim=False)
    rig = live.Rig()
    rig._ready = lambda: None
    rgb = np.full((480, 640, 3), 100, np.uint8)
    rig.frames = {k: live.Frame(1, 1, rgb, (0.,)*6, None) for k in CAMERAS}
    rig.mask = object()
    rig.latest = {GRIP:Sample(0, (.031, 0, 0, -.123))}
    from PyQt5.QtWidgets import QLabel
    from piperx_capture import reset, pickup_worker
    planner = reset.Planner(pickup_worker.load_backend())
    decisions = ["需补采","合格",None]
    def register(dlg):
        assert dlg.item["result"] == "待复核" and dlg.path.is_file()
        if "arrival" in dlg.item["reset_handover"]:
            assert any("空爪到位 1.139 mm" in w.text() and "持盒交接" in w.text()
                       for w in dlg.findChildren(QLabel))
        decision = decisions.pop(0)
        if decision:
            dlg.saved = p5.review(dlg.path, dict(PASS, result=decision), [])
        return int(bool(decision))
    monkeypatch.setattr(p5_ui.Result, "exec_", register)
    for j, expected in enumerate((19, 19, 20)):
        evidence = dict(kind="reset", trial=expected, request=f"test{j}", plan_id=p5.PLAN_ID,
                        can_port="can1", loaded=True, hold_confirmed=True, gap_mm=56.7,
                        loading_width_mm=90, grasp_command_mm=55, grasp_force_threshold_n=.18,
                        held_joints_rad=planner.solve(reset.goal(expected)).tolist())
        if j == 1:
            q = np.radians([-3.830, 95.855, -44.125, -46.569, -5.235, -89.914])
            delta, mm, deg = reset.goal(expected).measure(q)
            evidence.update(arrival=dict(joints_rad=q.tolist(), delta_xyz_mm=delta.tolist(),
                                         error_mm=mm, error_deg=deg),
                            error_mm=0., error_deg=0., position_tolerance_mm=1.5, orientation_tolerance_deg=.3)
        ui = p5_ui.P5Recording(rig, config, tmp_path/"record_fake", expected, handover=evidence)
        ui.show()
        ui.refresh()
        qt_app.processEvents()
        assert ui.which.currentData() == expected and ui.which.count() == 1
        assert "实测 ΔXYZ" in ui.live_delta.text()
        click(ui, "r")
        assert not ui.which.isEnabled()
        simulate(rig.take, 35)
        if expected == 20:
            ui.tail.click()
            assert ui.next_stop.isActive()
            ui.stop_after_settle()
        else:
            click(ui, "r")
        while ui.job is not None:
            ui.job.result(timeout=5)
            ui.refresh()
        assert ui.error is None
        assert ui.which.count() == 0 and not ui.start.isEnabled()
        ui.reject()
        ui.writer.shutdown()
    files = list(tmp_path.glob("record_fake/training/*.hdf5"))
    assert len(files) == 1
    with h5py.File(files[0]) as f:
        handover = json.loads(f.attrs["collection_trial"])["reset_handover"]
        assert handover["request"] == "test1"
        assert handover["grasp_command_mm"] == 55 and handover["gap_mm"] == 56.7
        assert handover["grasp_force_threshold_n"] == .18
        assert handover["arrival"]["error_mm"] == pytest.approx(1.13929986, abs=1e-6)
        assert handover["arrival"]["error_deg"] == pytest.approx(.19919015, abs=1e-6)
        assert handover["arrival"]["delta_xyz_mm"] == pytest.approx([-.17937,.20223,-1.10677],abs=1e-5)
        assert handover["error_mm"] == 0. and handover["error_deg"] == 0.
    records = p5.history(tmp_path)
    assert len(records) == 3
    accepted = next(item for _,item in records if item["result"] == "合格")
    assert accepted["reset_handover"] == handover


def test_launcher_p5_passes_selection(tmp_path, qt_app, monkeypatch):
    (tmp_path/"calibration.json").write_text(json.dumps(dict(synthetic_split(), sim=False)))
    launcher = desktop.Launcher(tmp_path, load_config)
    calls = []
    monkeypatch.setattr(desktop, "session", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(p5_ui.Ledger, "exec_", lambda self: 0)
    launcher.buttons["p5"].click()
    assert not calls
    def choose(self):
        self.table.setCurrentCell(35, 0)
        self.choose()
        return 1
    monkeypatch.setattr(p5_ui.Ledger, "exec_", choose)
    launcher.buttons["p5"].click()
    assert calls[0][0][0] == "record" and calls[0][1] == {"p5_trial":54}


def test_reopen_pushes_and_view_frames(qt_app, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QLabel, QSlider, QPushButton, QTableWidget
    from piperx_capture.widgets import ImagePane
    path = make(tmp_path)
    p5.review(path, dict(PASS, result="待复核"), [PUSH])
    ui = p5_ui.Result(path)
    assert ui.pushes[0][:4] == ["左", "边中", 1, 3]
    checked = []
    def visit(dialog):
        if dialog.findChild(QSlider):
            checked.append("play")
            slider = dialog.findChild(QSlider)
            assert slider.value() == 1
            next(b for b in dialog.findChildren(QPushButton) if b.text() == "下帧").click()
            assert slider.value() == 2
            assert any(w.text().startswith("帧 2 /") for w in dialog.findChildren(QLabel))
            assert not dialog.findChild(ImagePane).image.isNull()
            return 1
        table = dialog.findChild(QTableWidget)
        assert table.rowCount() == 1 and table.cellWidget(0, 0).currentText() == "左"
        assert table.item(0, 2).text() == "1"
        checked.append("push")
        return 1
    monkeypatch.setattr(QDialog, "exec_", visit)
    ui.edit_pushes()
    ui.edit_pushes()
    ui.preview()
    assert checked == ["push", "push", "play"]
    ui.save()
    assert ui.saved["pushes"][0][2:6] == ["左", "边中", 1, 3]


def test_launcher_preselects_config(qt_app, tmp_path):
    from piperx_capture.__main__ import parser
    config = tmp_path/"calibration_split_demo.json"
    config.write_text(json.dumps(dict(synthetic_split(), sim=False)))
    args = parser().parse_args(["gui", "--config", str(config)])
    launcher = desktop.Launcher(tmp_path, load_config, initial_config=args.config)
    assert launcher.path.text() == str(config)
    assert "三位置分段" in launcher.state.text()


def test_base_axis_and_duration(monkeypatch):
    from scipy.spatial.transform import Rotation
    pose = np.eye(4)
    pose[:3, :3] = (Rotation.from_euler("z", 1.5, degrees=True)*p5.P5_ROT).as_matrix()
    pose[:3, 3] = (p5.P5_XYZ_MM + [1, -2, 3] - pose[:3, 2]*p5.TCP_Z_MM)/1000
    monkeypatch.setattr(p5, "base_flange", lambda _:pose)
    xyz, rot = p5.deviation(None)
    np.testing.assert_allclose(xyz, [1, -2, 3])
    np.testing.assert_allclose(rot, [0, 0, 1.5], atol=1e-8)
    assert p5.measure(None, .0525)["measured_angle_deg"] == 1.5
    with pytest.raises(ValueError, match="不足"):
        p5.assessed(dict(p5.new_attempt(1, "demo"), recorded_s=.5, frame_gaps={}), PASS, [])
