"""Rack selection, synchronized stills and operator-visible history."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .maps import Camera, Rack
from .visual import CORAL, INK, MUTED, PALE, SLATE, TEAL, TUBE, button, icon, label, panel


def line():
    bar = panel("divider")
    bar.setFixedHeight(1)
    return bar


def title_row(title):
    box = QHBoxLayout()
    box.setSpacing(8)
    box.addWidget(label(title, 18, INK, True))
    box.addStretch()
    return box


def single(text="", size=13, color=SLATE, bold=False):
    w = label(text, size, color, bold)
    w.setMinimumWidth(1)
    w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return w


class Racks(QFrame):
    changed = pyqtSignal()
    message = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.yaw = {}
        body = QVBoxLayout(self)
        body.setContentsMargins(20, 14, 20, 17)
        body.setSpacing(8)
        head = title_row("试管架")
        head.addWidget(label("●  有管", 13, TUBE, True))
        head.addSpacing(6)
        head.addWidget(label("○  空孔", 13, SLATE, True))
        head.addSpacing(8)
        head.addWidget(label("虚线内 8 × 8 可选", 13, MUTED))
        head.addStretch()
        self.clear = button("清空选择", "clear", "flat", "clear", 32)
        self.clear.clicked.connect(self.reset)
        head.addWidget(self.clear)
        body.addLayout(head)
        body.addWidget(line())
        maps = QHBoxLayout()
        maps.setSpacing(16)
        self.grids = []
        self.totals = []
        for key, role, tint, bg in [("A", "抓取试管", TUBE, CORAL), ("B", "放置空孔", TEAL, PALE)]:
            col = QVBoxLayout()
            col.setSpacing(0)
            header = QHBoxLayout()
            header.setContentsMargins(0, 5, 0, 1)
            header.setSpacing(8)
            letter = label(key, 16, tint, True, f"background:{bg};border-radius:7px;")
            letter.setFixedSize(29, 29)
            letter.setAlignment(Qt.AlignCenter)
            header.addWidget(letter)
            header.addWidget(label(role, 15, INK, True))
            header.addStretch()
            n = label("等待取景", 13, MUTED)
            self.totals.append(n)
            header.addWidget(n)
            col.addLayout(header)
            grid = Rack(key)
            grid.chosen.connect(self.choose)
            grid.message.connect(self.message)
            self.grids.append(grid)
            col.addWidget(grid, 1)
            maps.addLayout(col, 1)
        body.addLayout(maps, 1)
        bar = panel("banner")
        card = QVBoxLayout(bar)
        card.setContentsMargins(15, 10, 15, 10)
        card.setSpacing(5)
        route = QHBoxLayout()
        route.setSpacing(10)
        self.codes = []
        self.angles = []
        for key, tint in [("源孔", TUBE), ("目标孔", TEAL)]:
            if self.codes:
                route.addStretch()
                arrow = label()
                arrow.setPixmap(icon("arrow", SLATE, 24).pixmap(24, 24))
                route.addWidget(arrow)
                route.addStretch()
            route.addWidget(label(key, 13, SLATE, True))
            code = label("待选", 23, tint, True)
            self.codes.append(code)
            route.addWidget(code)
            angle = label("", 13, SLATE)
            self.angles.append(angle)
            route.addWidget(angle)
        card.addLayout(route)
        self.details = single()
        card.addWidget(self.details)
        body.addWidget(bar)
        self.update_choice()

    def inventory(self, obs, *, preserve=False):
        self.yaw = obs["yaw"]
        for grid, n in zip(self.grids, self.totals):
            grid.stock = obs["inventory"]
            grid.after = preserve
            count = sum(v is (grid.key == "A") for v in grid.stock[grid.key].values())
            unit = "管" if grid.key == "A" else "空孔"
            n.setText(f"全架 {count} {unit}")
            if not preserve:
                grid.selected = ""
            grid.update()
        self.update_choice()

    def choose(self, name):
        grid = self.grids[0 if name[0] == "A" else 1]
        grid.selected = name
        grid.update()
        self.update_choice()
        self.changed.emit()

    def reset(self):
        for grid in self.grids:
            grid.selected = ""
            grid.update()
        self.update_choice()
        self.changed.emit()

    def set_editable(self, editable):
        for grid in self.grids:
            grid.set_editable(editable)
        self.clear.setEnabled(editable and any(self.pair()))

    def pair(self):
        return [grid.selected for grid in self.grids]

    def update_choice(self, plan=None):
        for code, angle, name in zip(self.codes, self.angles, self.pair()):
            code.setText(name or "待选")
            angle.setText(f"转腕 {self.yaw[name]}°" if name else "")
        self.clear.setEnabled(self.grids[0].editable and any(self.pair()))
        a, b = self.pair()
        if plan:
            summary = (
                f"名义法兰高度 (mm)    抓取 {plan['grip']:g}     对准 {plan['align']:g}"
                f"     松爪 {plan['release']:g}     按压 {plan['press']:g}"
            )
        elif not self.yaw:
            summary = "获取双相机图像后，按孔位选择本次任务。"
        elif a and b:
            summary = "请在照片中核对两个标记，再检查路径。"
        else:
            summary = "请在 A 架选择一支试管。" if not a else "请在 B 架选择一个空孔。"
        self.details.setText(summary)
        self.details.setToolTip(summary)


class Gallery(QDialog):
    """Side-by-side stills, including both high stops after the return to OBS3."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("双相机快照  ·  V10.2")
        self.setMinimumSize(780, 445)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1310, screen.width() - 56), min(656, screen.height() - 94))
        box = QVBoxLayout(self)
        box.setContentsMargins(18, 15, 18, 15)
        head = title_row("双相机快照")
        self.combo = QComboBox()
        self.combo.setMinimumWidth(286)
        self.combo.setMinimumHeight(35)
        head.addWidget(self.combo)
        self.stop = button("停止任务", "stopGallery", "stop", "stop")
        head.addWidget(self.stop)
        close = button("返回", "closeGallery")
        close.clicked.connect(self.close)
        head.addWidget(close)
        box.addLayout(head)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.views = []
        self.columns = []
        for name in ["腕部相机", "侧面相机  ·  D415"]:
            column = QWidget()
            self.columns.append(column)
            stack = QVBoxLayout(column)
            stack.setContentsMargins(0, 0, 0, 0)
            stack.addWidget(label(name, 14, INK, True))
            view = Camera()
            view.setToolTip("单击放大，再次单击恢复双图")
            view.enlarge.connect(self.zoom)
            self.views.append(view)
            stack.addWidget(view, 1)
            row.addWidget(column, 1)
        box.addLayout(row, 1)
        foot = QHBoxLayout()
        self.info = single()
        foot.addWidget(self.info, 1)
        self.marks = QCheckBox("显示孔位")
        self.marks.setChecked(True)
        self.marks.toggled.connect(self.redraw)
        foot.addWidget(self.marks)
        box.addLayout(foot)
        self.combo.currentIndexChanged.connect(self.view_frame)

    def redraw(self):
        self.view_frame(self.combo.currentIndex())

    def zoom(self):
        index = self.views.index(self.sender())
        other = self.columns[1 - index]
        other.setVisible(other.isHidden())

    def showEvent(self, event):
        for column in self.columns:
            column.show()
        super().showEvent(event)

    def add(self, shot):
        self.combo.addItem(shot["title"], shot)
        self.combo.setCurrentIndex(self.combo.count() - 1)

    def update_current(self, shot):
        index = self.combo.count() - 1
        if index >= 0:
            self.combo.setItemData(index, shot)
            if index == self.combo.currentIndex():
                self.view_frame(index)

    def view_frame(self, index):
        shot = self.combo.itemData(index)
        self.marks.setVisible(bool(shot["uv"]))
        for i, key in enumerate(["wrist", "side"]):
            self.views[i].display(shot[key], shot["dots"][i] if self.marks.isChecked() else [])
        msg = "单击图片放大或还原。圈选位置由模型估计，请与原图核对。" if shot["uv"] else shot["detail"]
        self.info.setText(msg)
        self.info.setToolTip(shot["detail"])


class Photos(QFrame):
    def __init__(self, parent):
        super().__init__()
        self.setObjectName("card")
        self.shot = None
        self.gallery = Gallery(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(15, 12, 15, 10)
        col.setSpacing(7)
        row = title_row("相机快照")
        self.tabs = QButtonGroup(self)
        self.tabs.setExclusive(True)
        for index, name in enumerate(("腕部", "侧面")):
            tab = button(name, "camera" + str(index), "tab", height=31)
            tab.setCheckable(True)
            tab.setChecked(index == 0)
            self.tabs.addButton(tab, index)
            row.addWidget(tab)
        self.tabs.idClicked.connect(self.show_frame)
        self.expand = button("双图", "expand", "flat", "expand", 31)
        self.expand.setToolTip("放大两路照片，也可查看本次会话的历史快照")
        self.expand.setEnabled(False)
        self.expand.clicked.connect(self.open_gallery)
        row.addWidget(self.expand)
        col.addLayout(row)
        self.camera = Camera()
        self.camera.enlarge.connect(self.open_gallery)
        col.addWidget(self.camera, 1)
        self.caption = single("未连接相机", 13)
        col.addWidget(self.caption)

    def open_gallery(self):
        self.gallery.show()
        self.gallery.raise_()
        self.gallery.activateWindow()

    def new(self, data, title, detail, pair=()):
        self.shot = {
            "title": title,
            "detail": detail,
            "wrist": data["wrist"],
            "side": data["side"],
            "uv": data.get("uv"),
            "dots": [[], []],
        }
        self.gallery.add(self.shot)
        self.expand.setEnabled(True)
        self.annotate(pair)

    def annotate(self, pair):
        if self.shot:
            uv = self.shot["uv"]
            if uv:
                self.shot["dots"] = [[(n, view[n]) for n in pair if n] for view in uv]
                self.gallery.update_current(self.shot)
            self.show_frame()

    def show_frame(self):
        if self.shot:
            index = self.tabs.checkedId()
            self.camera.display(self.shot[("wrist", "side")[index]], self.shot["dots"][index])
            self.caption.setText(self.shot["title"])
            self.caption.setToolTip(self.shot["detail"])
