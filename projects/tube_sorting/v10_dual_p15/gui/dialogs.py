"""Local confirmations and a read-only, copyable event log."""

from __future__ import annotations

from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QVBoxLayout,
)

from .panels import title_row
from .visual import INK, SLATE, TUBE, button, icon, label


def consent_text(action, plan):
    if action == "observe":
        return (
            "前往观察位 3",
            "确认空爪，前往观察位",
            [
                "请确认使用老版竖直夹爪，爪内无管、两架均已开盖。",
                "启动后会检查工位和起点，将空爪调到 10 mm 控制开度，按原路径到观察位 3，随后拍摄双架。",
                "确认整个行程净空、线缆有余量，人员已离开运动范围，现场急停可用。此步不抓管。",
            ],
        )
    a, b = plan["pair"]
    route = f"{a}  →  {b}     转腕 {plan['yaw'][0]}° / {plan['yaw'][1]}°"
    if action == "empty":
        return (
            "空爪高位核对",
            "确认空爪，开始核对",
            [
                route,
                f"法兰名义转运高度 {plan['carry']:g} mm。依次经过源孔上方、观察位、目标孔上方，再回观察位取景。",
                "会真实移动机械臂，不下探抓放，不发夹爪动作。请确认空爪、转腕与相邻试管净空。",
            ],
        )
    return (
        "抓取并持管回程",
        "确认抓取 " + a,
        [
            route,
            f"请当面核实 {a} 有管、{b} 为空，且架体未移动。检查双图、转腕和相邻管净空。",
            f"法兰 Z 名义下降目标 {plan['descent_z']:.3f} mm，闭爪参考 {plan['grip']:.3f} mm。历史标定待现场核实。",
            "开始真实运动。停稳复拍期间可能自动闭爪、提离。新增复核要求两组双指匹配同一 D415 持管样本，高度、模型 Z 和联锁全通过。请远离工作区，保持急停可用。",
        ],
    )


class Consent(QDialog):
    """Default to cancellation. Never display this modal during motion or a loaded wait."""

    def __init__(self, parent, action, plan):
        super().__init__(parent)
        title, ok, lines = consent_text(action, plan)
        self.setWindowTitle("实机操作确认")
        self.setFixedWidth(510)
        col = QVBoxLayout(self)
        col.setContentsMargins(26, 22, 26, 23)
        col.setSpacing(12)
        head = QHBoxLayout()
        glyph = label()
        glyph.setPixmap(icon("alert", TUBE, 24).pixmap(24, 24))
        head.addWidget(glyph)
        head.addWidget(label(title, 20, INK, True))
        head.addStretch()
        head.addWidget(label("实机动作", 14, TUBE, True))
        col.addLayout(head)
        for i, txt in enumerate(lines):
            w = label(txt, 15, INK if i == 0 else SLATE, i == 0)
            w.setWordWrap(True)
            col.addWidget(w)
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 8, 0, 0)
        footer.addStretch()
        self.cancel = button("取消", "cancel", height=40)
        self.cancel.clicked.connect(self.reject)
        footer.addWidget(self.cancel)
        self.confirm = button(ok, "confirm", "primary", height=40)
        self.confirm.clicked.connect(self.accept)
        footer.addWidget(self.confirm)
        col.addLayout(footer)
        self.ensurePolished()
        self.setMinimumHeight(col.totalHeightForWidth(self.width()))
        self.cancel.setDefault(True)
        self.cancel.setFocus()


class Journal(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("本次记录  ·  V10.2")
        self.resize(846, 528)
        col = QVBoxLayout(self)
        col.setContentsMargins(18, 16, 18, 16)
        col.setSpacing(12)
        head = title_row("运行记录")
        self.stop = button("停止任务", "stopJournal", "stop", "stop")
        head.addWidget(self.stop)
        close = button("返回", "closeLog")
        close.clicked.connect(self.close)
        head.addWidget(close)
        col.addLayout(head)
        bar = QHBoxLayout()
        self.path = QLineEdit()
        self.path.setReadOnly(True)
        self.path.setPlaceholderText("尚未创建会话")
        bar.addWidget(self.path, 1)
        self.copy = button("复制目录", "copyLog", "", "copy")
        self.copy.setEnabled(False)
        self.copy.clicked.connect(self.copy_path)
        bar.addWidget(self.copy)
        col.addLayout(bar)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        col.addWidget(self.log, 1)

    def location(self, path):
        self.path.setText(path)
        self.copy.setEnabled(True)
        self.copy.setText("复制目录")
        self.write(path)

    def copy_path(self):
        QApplication.clipboard().setText(self.path.text())
        self.copy.setText("已复制")

    def write(self, line):
        self.log.appendPlainText(f"{datetime.now():%H:%M:%S}   {line}")
