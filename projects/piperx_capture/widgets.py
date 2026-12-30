"""Common Qt controls for the operator windows. No hardware is opened on import."""
import os

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer, QRect, QSize, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter
from PyQt5.QtWidgets import (QApplication, QDialog, QFrame, QGridLayout, QHBoxLayout,
                             QLabel, QMessageBox, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from .signals import FPS

STYLE = """
QDialog { background: #eff3f6; }
QWidget { color: #152d40; font: 14px "Noto Sans CJK SC"; }
QLabel#brand { font-size: 16px; font-weight: 700; color: white; background: #11695f;
    border-radius: 7px; padding: 6px 12px; }
QLabel#heading { font-size: 21px; font-weight: 700; }
QLabel#caption { font-size: 15px; font-weight: 600; }
QLabel#muted { color: #52687b; font-size: 13px; }
QLabel#status { font-weight: 600; padding: 5px 12px; border-radius: 14px; }
QLabel#info { font-size: 14px; font-weight: 500; padding: 7px 12px; border-radius: 6px; }
QLabel[tone="ok"] { color: #006751; background: #d4f0e7; }
QLabel[tone="wait"] { color: #8c4c0a; background: #fff1d4; }
QLabel[tone="bad"] { color: #9f2f22; background: #ffe4db; }
QLabel[tone="neutral"] { color: #314f66; background: #dfeaf3; }
QFrame#card { border: 1px solid #d3dfe7; border-radius: 10px; background: #ffffff; }
QPushButton { font-size: 14px; font-weight: 600; color: #234159; background: #fff;
    border: 1px solid #b9ccd6; border-radius: 7px; padding: 6px 12px; min-height: 22px; }
QPushButton:hover { background: #e6f4f1; border-color: #088475; color: #075b51; }
QPushButton:pressed { background: #cfebe6; }
QPushButton[accent="yes"] { background: #08776a; color: #fff; border-color: #08776a; }
QPushButton[accent="yes"]:hover { background: #056358; }
QPushButton[accent="stop"] { background: #bc432d; color: white; border-color: #bc432d; }
QPushButton:disabled { background: #f2f5f7; border: 1px solid #e1e8ed; color: #879aa9; }
QProgressBar { background: #dee8ed; border: 0; border-radius: 4px; max-height: 8px; }
QProgressBar::chunk { background: #159a85; border-radius: 4px; }
QLineEdit { background: white; border: 1px solid #b9ccd6; border-radius: 6px; padding: 7px; }
"""


def application():
    if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
            or os.getenv("QT_QPA_PLATFORM") == "offscreen"):
        raise RuntimeError("请在工位图形桌面运行此命令")
    app = QApplication.instance()
    if app is None:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
        app = QApplication(["PiPER-X"])
        app.setStyle("Fusion")
    return app


def label(text="", name=""):
    item = QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(name)
    return item


def prop(widget, name, value):
    if widget.property(name) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()


def button(text, callback):
    item = QPushButton(text)
    item.setCursor(Qt.PointingHandCursor)
    item.setAutoDefault(False)
    item.setFocusPolicy(Qt.NoFocus)
    item.clicked.connect(callback)
    return item


def row(*items):
    layout = QHBoxLayout()
    layout.setSpacing(9)
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def card():
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 10, 14, 12)
    layout.setSpacing(8)
    return frame, layout


class ImagePane(QWidget):
    """Map pointer positions through the same letterboxed rectangle used for painting."""
    pointer = pyqtSignal(int, float, float)

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(180, 110)
        self.image = QImage()

    def show_frame(self, array, *, bgr=False):
        fmt = QImage.Format_BGR888 if bgr else QImage.Format_RGB888
        h, w = array.shape[:2]
        self.image = QImage(array.data, w, h, array.strides[0], fmt).copy()
        self.update()

    def viewport(self):
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        area = QRect(self.rect().topLeft(), size)
        area.moveCenter(self.rect().center())
        return area

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#13232f"))
        if self.image.isNull():
            painter.setPen(QColor("#c5d4dd"))
            painter.drawText(self.rect(), Qt.AlignCenter, "正在等待相机画面…")
        else:
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(self.viewport(), self.image)

    def point(self, event, kind):
        if self.image.isNull():
            return
        area = self.viewport()
        pos = event.pos() - area.topLeft()
        self.pointer.emit(kind, (pos.x()+.5)/area.width(), (pos.y()+.5)/area.height())

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.point(event, cv2.EVENT_LBUTTONDOWN)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.point(event, cv2.EVENT_MOUSEMOVE)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.point(event, cv2.EVENT_LBUTTONUP)


class Console(QDialog):
    def __init__(self, rig, title, names):
        super().__init__()
        self.rig = rig
        self.setWindowTitle("PiPER-X  ·  " + title)
        self.setStyleSheet(STYLE)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.resize(QSize(1180, 820).boundedTo(QApplication.primaryScreen().availableSize()
                                               - QSize(36, 80)))
        self.error = None
        self.waiting = "正在等待设备反馈"
        self.frames = {}
        self.actions = {}
        self.timer = QTimer(self, interval=round(1000/FPS))
        self.timer.timeout.connect(self.refresh)
        self.finished.connect(self.timer.stop)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 13, 18, 14)
        self.body.setSpacing(10)
        self.heading = label(title, "heading")
        self.status = label("", "status")
        self.exit = button("退出", self.reject)
        self.body.addLayout(row(label("PiPER-X", "brand"), self.heading,
                                label("B 臂  /  can1  ·  只读", "muted"), None, self.status, self.exit))
        self.panes, self.titles, self.detail = [], [], []
        grid = QGridLayout()
        grid.setSpacing(12)
        for i, name in enumerate(names):
            tile, content = card()
            pane = ImagePane()
            title_item, detail = label(name, "caption"), label("", "muted")
            content.addLayout(row(title_item, None, detail))
            content.addWidget(pane, 1)
            grid.addWidget(tile, i//2, i%2)
            grid.setColumnStretch(i%2, 1)
            self.panes.append(pane)
            self.titles.append(title_item)
            self.detail.append(detail)
        self.body.addLayout(grid, 1)
        self.info = label("", "info")
        self.info.setWordWrap(True)
        self.body.addWidget(self.info)
        self.note = ""
        self.tone = "neutral"
        self.controls, self.tools = card()
        self.body.addWidget(self.controls)

    def bind(self, key, text, *, mapping=None):
        item = button(text, lambda: self.dispatch(key))
        item.setObjectName("action_" + key)
        (self.actions if mapping is None else mapping)[key] = item
        return item

    def message(self, text, tone="ok"):
        self.note, self.tone = text, tone
        print(text, flush=True)

    def status_text(self, text, tone):
        self.status.setText("●  " + text)
        prop(self.status, "tone", tone)

    def feedback(self, hint, problem=""):
        problem = self.waiting or problem
        self.info.setText(problem or self.note or hint)
        prop(self.info, "tone", "wait" if problem else self.tone if self.note else "neutral")
        self.status_text("等待反馈" if self.waiting else "设备就绪", "wait" if self.waiting else "ok")

    def keyPressEvent(self, event):
        if event.isAutoRepeat() or event.modifiers() & (Qt.AltModifier | Qt.ControlModifier):
            return
        if event.key() in (Qt.Key_Q, Qt.Key_Escape):
            self.reject()
            return
        key = {"=": "+", "_": "-"}.get(event.text(), event.text().lower())
        item = self.actions.get(key)
        if item is not None and item.isEnabled():
            item.click()

    def dispatch(self, key):
        try:
            self.act(key)
        except (ValueError, cv2.error, np.linalg.LinAlgError, ArithmeticError, OSError) as exc:
            self.message(str(exc), "bad")
        except Exception as exc:
            self.fail(exc)
            return
        if self.isVisible():
            self.refresh()

    def refresh(self):
        try:
            self.update_view()
        except Exception as exc:
            self.fail(exc)

    def fail(self, exc):
        self.error = exc
        self.done(QDialog.Rejected)

    def run(self):
        self.refresh()
        if self.error is not None:
            raise self.error
        self.timer.start()
        self.exec_()
        if self.error is not None:
            raise self.error
        return self.result() == QDialog.Accepted

    def confirm_exit(self, detail):
        box = QMessageBox(QMessageBox.Question, "退出当前操作", detail, parent=self)
        stay = box.addButton("继续操作", QMessageBox.RejectRole)
        leave = box.addButton("确认退出", QMessageBox.AcceptRole)
        box.setDefaultButton(stay)
        box.exec_()
        return box.clickedButton() == leave
