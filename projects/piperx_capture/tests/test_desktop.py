"""Mouse-only workflows on synthetic frames with real Qt event delivery."""
import json

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, Qt, QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QPushButton

from piperx_capture import desktop, live
from piperx_capture.__main__ import load_config, parser
from piperx_capture.demo import synthetic_config
from piperx_capture.signals import TOP, HEIGHT, WIDTH


def test_launcher_opens_without_hardware_and_reuses_saved_path(tmp_path, monkeypatch, qt_app):
    calls = []

    def fake(mode, config, folder, loader):
        calls.append((mode, config, folder))
        if mode == "calibrate":
            path = tmp_path/"new.json"
            path.write_text("{}")
            return path

    monkeypatch.setattr(desktop, "session", fake)
    assert parser().parse_args(["gui"]).command == "gui"
    launcher = desktop.Launcher(tmp_path, load_config)
    launcher.show()
    qt_app.processEvents()
    assert not calls
    QTest.mouseClick(launcher.findChild(QPushButton, "tune-mask"), Qt.LeftButton)
    assert not calls and "选择文件" in launcher.state.text()
    for mode in ("calibrate", "record"):
        QTest.mouseClick(launcher.findChild(QPushButton, mode), Qt.LeftButton)
    assert calls == [("calibrate", tmp_path/"calibration.json", tmp_path/"sessions"),
                     ("record", tmp_path/"new.json", tmp_path/"sessions")]
    launcher.reject()


def fake_top():
    config = dict(synthetic_config(), sim=False)
    rig = live.Rig((TOP,))
    rig.optics = {TOP: config["camera"]}
    rig.frames = {TOP: live.Frame(1, 1, np.full((HEIGHT, WIDTH, 3), 145, np.uint8),
                                  (0., .7, -.7, 0., 0., 0.), None)}
    rig._ready = lambda: None
    return rig, config


@pytest.mark.parametrize("size", [(1120, 590), (940, 820)])
def test_mask_clicks_use_displayed_rectangle_and_exclusive_save(tmp_path, qt_app, click, size, set_wrist):
    rig, config = fake_top()
    path = tmp_path/"mask.json"
    ui = desktop.Calibration(rig, path, config)
    ui.resize(*size)
    ui.show()
    set_wrist(ui, .4)
    click(ui, "f")
    qt_app.processEvents()
    pane = ui.panes[0]
    rect = pane.viewport()
    editor = ui.editor
    uv = editor.uv.copy()
    start = rect.topLeft() + QPoint(round((uv[0, 0]+.5)*rect.width()/WIDTH-.5),
                                    round((uv[0, 1]+.5)*rect.height()/HEIGHT-.5))
    QTest.mousePress(pane, Qt.LeftButton, pos=start)
    assert editor.selected == 1 and not ui.actions["s"].isEnabled()
    QTest.mouseRelease(pane, Qt.LeftButton, pos=start + QPoint(-9, 9))
    assert ui.actions["a"].isEnabled() and not ui.actions["s"].isEnabled()
    np.testing.assert_allclose(editor.uv[0]-uv[0], [-9*WIDTH/rect.width(), 9*HEIGHT/rect.height()],
                               atol=.01)
    np.testing.assert_allclose(editor.uv[1:], uv[1:])
    click(ui, "u")
    np.testing.assert_allclose(editor.uv, uv)
    QTest.keyClick(ui, Qt.Key_R)
    assert not np.allclose(editor.uv, uv)
    click(ui, "a")
    for key, j1 in zip("gh", (0., -.4)):
        set_wrist(ui, j1)
        click(ui, key)
        click(ui, "a")
    path.write_text("existing")
    click(ui, "s")
    assert path.read_text() == "existing" and ui.isVisible()
    assert "未覆盖" in ui.info.text()
    path.unlink()
    click(ui, "s")
    assert json.loads(path.read_text())["arm_samples"] == editor.result()["arm_samples"]


def test_modal_window_no_save_on_exit(tmp_path, qt_app):
    rig, config = fake_top()
    path = tmp_path/"unused.json"
    ui = desktop.Calibration(rig, path, config)
    QTimer.singleShot(50, ui.exit.click)
    assert not ui.run()
    assert not path.exists() and not ui.timer.isActive()


def test_lost_feedback_blocks_save_between_display_and_click(tmp_path, click, three_positions, monkeypatch):
    rig, config = fake_top()
    path = tmp_path/"unused.json"
    ui = desktop.Calibration(rig, path, config)
    ui.show()
    ui.refresh()
    three_positions(ui)
    rig.snapshot = lambda: (rig.frames, {}, "等待反馈")
    click(ui, "s")
    assert not path.exists() and not ui.actions["s"].isEnabled()
    assert "等待反馈" in ui.info.text()
    monkeypatch.setattr(ui, "confirm_exit", lambda detail: True)
    ui.reject()
