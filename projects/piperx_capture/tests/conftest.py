"""Exercise real Qt widgets with the in-memory platform, never the operator desktop."""
import os
from dataclasses import replace

import pytest
from piperx_capture.signals import TOP
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest


@pytest.fixture(scope="session")
def qt_app():
    from piperx_capture.widgets import application
    old = os.environ.get("QT_QPA_PLATFORM")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    try:
        yield application()
    finally:
        if old is None:
            del os.environ["QT_QPA_PLATFORM"]
        else:
            os.environ["QT_QPA_PLATFORM"] = old


@pytest.fixture
def click(qt_app):
    def invoke(dialog, key):
        item = dialog.actions[key]
        assert item.isVisible() and item.isEnabled(), (key, dialog.info.text())
        QTest.mouseClick(item, Qt.LeftButton)
        qt_app.processEvents()
        assert dialog.error is None, dialog.error
    return invoke


@pytest.fixture
def set_wrist():
    def position(ui, j1):
        q = (j1, .7, -.7, 0., 0., 0.)
        frame = ui.rig.frames[TOP]
        ui.rig.frames[TOP] = replace(frame, number=frame.number+1, joints=q)
        ui.refresh()
        assert ui.error is None
    return position


@pytest.fixture
def three_positions(click, set_wrist):
    def capture(ui):
        for k, j1 in zip("fgh", (.4, 0., -.4)):
            set_wrist(ui, j1)
            click(ui, k)
            click(ui, "a")
        assert ui.editor.ready
    return capture
