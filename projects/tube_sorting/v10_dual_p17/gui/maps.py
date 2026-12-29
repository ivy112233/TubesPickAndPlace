"""Interactive rack maps and image overlays. All coordinates are from the current observation."""

from __future__ import annotations

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QSizePolicy, QToolTip, QWidget

from .protocol import INTERIOR, ROWS, selectable
from .visual import EDGE, INK, MUTED, PALE, SLATE, TEAL, TUBE, font


def hint(stock: dict, name: str) -> str:
    if not stock:
        return "请先获取观察位图像"
    rack, slot = name[0], name[1:]
    value = stock[rack][slot]
    state = {True: "有管", False: "空孔", None: "未知"}[value]
    if slot not in INTERIOR:
        return f"{name} · {state}，外围孔仅查看"
    if value is None:
        return name + " · 状态未知，无法选择"
    if not selectable(stock, name):
        return f"{name} · " + ("源孔没有试管" if rack == "A" else "目标孔已有试管")
    return f"{name} · {state}，选择为" + ("抓取源孔" if rack == "A" else "放置目标")


class Rack(QWidget):
    chosen = pyqtSignal(str)
    message = pyqtSignal(str)

    def __init__(self, key: str):
        super().__init__()
        self.key = key
        self.setObjectName("rack" + key)
        self.setAccessibleName("抓取源架 A" if key == "A" else "放置目标架 B")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(210, 210)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.stock = {}
        self.after = False
        self.selected = ""
        self.hover = ""
        self.cursor_cell = (1, 1)
        self.editable = False

    def geometry_values(self) -> tuple:
        d = min(self.width() / 11.4, self.height() / 11.4)
        return d, (self.width() - 9.95 * d) / 2 + 0.94 * d, (self.height() - 9.95 * d) / 2 + 0.94 * d

    def center(self, name: str) -> QPointF:
        d, x, y = self.geometry_values()
        return QPointF(x + (int(name[2:]) - 1) * d, y + ROWS.index(name[1]) * d)

    def cell_at(self, pos: QPointF) -> str:
        d, x, y = self.geometry_values()
        j, i = round((pos.x() - x) / d), round((pos.y() - y) / d)
        if 0 <= i < 10 and 0 <= j < 10:
            return f"{self.key}{ROWS[i]}{j + 1}"
        return ""

    def set_editable(self, value: bool) -> None:
        self.editable = value
        if not value:
            self.unsetCursor()
        self.update()

    def activate(self, name: str) -> None:
        if name and self.editable:
            self.cursor_cell = (ROWS.index(name[1]), int(name[2:]) - 1)
            if selectable(self.stock, name):
                self.chosen.emit(name)
            else:
                self.message.emit(hint(self.stock, name))
            self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.activate(self.cell_at(event.localPos()))

    def mouseMoveEvent(self, event) -> None:
        hit = self.cell_at(event.localPos())
        if hit == self.hover:
            return
        self.hover = hit
        if hit and self.stock:
            msg = hint(self.stock, hit) if self.editable else hit + " · 选择已锁定"
            QToolTip.showText(event.globalPos(), msg, self)
            self.setCursor(
                Qt.PointingHandCursor
                if self.editable and selectable(self.stock, hit)
                else Qt.ArrowCursor
            )
        else:
            QToolTip.hideText()
            self.unsetCursor()
        self.update()

    def leaveEvent(self, _event) -> None:
        self.hover = ""
        QToolTip.hideText()
        self.update()

    def keyPressEvent(self, event) -> None:
        if not self.editable:
            return super().keyPressEvent(event)
        i, j = self.cursor_cell
        directions = {
            Qt.Key_Left: (0, -1),
            Qt.Key_Right: (0, 1),
            Qt.Key_Up: (-1, 0),
            Qt.Key_Down: (1, 0),
        }
        if event.key() in directions:
            dy, dx = directions[event.key()]
            self.cursor_cell = (max(0, min(9, i + dy)), max(0, min(9, j + dx)))
            self.update()
        elif event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.activate(f"{self.key}{ROWS[i]}{j + 1}")
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        d, x, y = self.geometry_values()
        edge = TUBE if self.key == "A" else TEAL
        selected = self.selected

        def rect(cx, cy, w):
            return QRectF(cx - w / 2, cy - w / 2, w, w)

        p.setBrush(QColor("#f6f8fa"))
        p.setPen(QPen(QColor(EDGE), 1))
        p.drawRoundedRect(QRectF(x - 0.54 * d, y - 0.54 * d, 10.08 * d, 10.08 * d), 10, 10)
        p.setBrush(QColor("#ffffff"))
        p.setPen(QPen(QColor("#b5ccd0"), 1.2, Qt.DashLine))
        p.drawRoundedRect(QRectF(x + 0.50 * d, y + 0.50 * d, 8 * d, 8 * d), 5, 5)
        for i in range(10):
            for v, cx, cy, active in [
                (str(i + 1), x + i * d, y - 1.00 * d, selected and int(selected[2:]) == i + 1),
                (ROWS[i], x - 1.00 * d, y + i * d, selected and selected[1] == ROWS[i]),
            ]:
                p.setPen(QColor(edge if active else SLATE))
                p.setFont(font(max(11, min(15, round(d * 0.43))), True))
                p.drawText(rect(cx, cy, d), Qt.AlignCenter, v)
        for i, row in enumerate(ROWS):
            for j in range(10):
                slot = f"{row}{j + 1}"
                name = self.key + slot
                center = QPointF(x + j * d, y + i * d)
                inside = slot in INTERIOR
                chosen = selected == name
                present = self.stock[self.key][slot] if self.stock else None
                radius = d * (0.329 if inside else 0.278)
                if self.editable and (
                    name == self.hover or (self.hasFocus() and (i, j) == self.cursor_cell)
                ):
                    p.setBrush(QColor("#e3f3f0"))
                    p.setPen(QPen(QColor("#8ab7b9"), 1))
                    p.drawRoundedRect(rect(center.x(), center.y(), 0.955 * d), 4, 4)
                if present is True:
                    fill = TUBE if inside else "#df9d93"
                    p.setBrush(QColor(fill))
                    p.setPen(Qt.NoPen)
                    p.drawEllipse(center, radius, radius)
                    p.setBrush(QColor("#b53931" if inside else "#d18a81"))
                    p.setPen(QPen(QColor("#f38f7e" if inside else "#f2c8c1"), 1.15))
                    p.drawEllipse(center, radius * 0.60, radius * 0.60)
                else:
                    p.setBrush(QColor("#ffffff" if present is False else "#e9eef2"))
                    p.setPen(QPen(QColor("#a2b8c5" if inside and self.stock else "#cfdbe2"), 1.3))
                    p.drawEllipse(center, radius, radius)
                    if present is None:
                        p.setPen(QPen(QColor("#b3c2cd"), 1.2))
                        p.drawLine(center - QPointF(0.10 * d, 0), center + QPointF(0.10 * d, 0))
                if chosen and self.after:
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor(INK), 2.2))
                    p.drawEllipse(center, 0.442 * d, 0.442 * d)
                elif chosen:
                    p.setBrush(QColor(edge))
                    p.setPen(QPen(QColor("white"), 1.6))
                    p.drawEllipse(center, 0.392 * d, 0.392 * d)
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor(INK), 2.2))
                    p.drawEllipse(center, 0.442 * d, 0.442 * d)
                    p.setPen(QPen(QColor("white"), max(2, d * 0.082), Qt.SolidLine, Qt.RoundCap))
                    mid = center + QPointF(-0.055 * d, 0.13 * d)
                    p.drawLine(center + QPointF(-0.19 * d, -0.015 * d), mid)
                    p.drawLine(mid, center + QPointF(0.19 * d, -0.13 * d))
        p.end()


class Camera(QWidget):
    enlarge = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(164, 138)
        self.pix = QPixmap()
        self.markers = []
        self.empty = "等待观察位取景"

    def display(self, path: str, markers: list, empty: str = "等待观察位取景") -> None:
        self.pix = QPixmap(path) if path else QPixmap()
        self.markers = markers
        self.empty = empty if not path else "未找到该帧图像"
        self.setCursor(Qt.PointingHandCursor if not self.pix.isNull() else Qt.ArrowCursor)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and not self.pix.isNull():
            self.enlarge.emit()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.setBrush(QColor("#152d3e"))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(self.rect()), 9, 9)
        if self.pix.isNull():
            cx, cy = self.width() / 2, self.height() / 2 - 16
            p.setPen(QPen(QColor("#7592a5"), 2))
            for i, j in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
                q = QPointF(cx + i * 28, cy + j * 19)
                p.drawLine(q, q + QPointF(-i * 10, 0))
                p.drawLine(q, q + QPointF(0, -j * 10))
            p.drawEllipse(QPointF(cx, cy), 9, 9)
            p.setPen(QColor("#bfd1db"))
            p.setFont(font(13))
            p.drawText(QRectF(0, cy + 27, self.width(), 30), Qt.AlignCenter, self.empty)
        else:
            factor = min(self.width() / self.pix.width(), self.height() / self.pix.height())
            w = self.pix.width() * factor
            h = self.pix.height() * factor
            x = (self.width() - w) * 0.5
            y = (self.height() - h) * 0.5
            p.drawPixmap(QRectF(x, y, w, h), self.pix, QRectF(self.pix.rect()))
            for name, uv in self.markers:
                target = QPointF(x + uv[0] * factor, y + uv[1] * factor)
                rad = max(6.2, 10 * factor)
                color = QColor("#ffda64" if name.startswith("A") else "#4cffe0")
                p.setBrush(Qt.NoBrush)
                for stroke, lw in [(QColor("#0d2335"), 4.2), (color, 2.4)]:
                    p.setPen(QPen(stroke, lw))
                    p.drawEllipse(target, rad, rad)
                target_x = max(
                    24.0, min(self.width() - 24.0, target.x() + (-31 if name[0] == "A" else 31))
                )
                badge = QRectF(target_x - 22, target.y() - rad - 33, 44, 22)
                p.setPen(QPen(color, 1.7))
                p.drawLine(target + QPointF(0, -rad), QPointF(badge.center().x(), badge.bottom()))
                p.setBrush(QColor("#0d2335"))
                p.drawRoundedRect(badge, 4, 4)
                p.setFont(font(12, True))
                p.setPen(color)
                p.drawText(badge, Qt.AlignCenter, name)
        p.end()


class Steps(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(50)
        self.current = 0
        self.failed = False

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        names = ["观察取景", "选孔预检", "抓取回程", "放置对准", "浅插按压"]
        span = (self.width() - 108) / 4
        y = self.height() / 2
        p.setFont(font(14, True))
        for i, title in enumerate(names):
            x = 14 + span * i
            if i > 0:
                p.setPen(QPen(QColor("#88c5bf" if i <= self.current else "#cfdce3"), 1.5))
                p.drawLine(QPointF(x - span + 98, y), QPointF(x - 25, y))
            active = i == self.current
            past = i < self.current
            tone = TUBE if active and self.failed else TEAL
            p.setBrush(QColor(tone if active else PALE if past else "#e3eaf0"))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(x, y), 12, 12)
            p.setPen(QColor("#ffffff" if active else TEAL if past else SLATE))
            p.setFont(font(13, True))
            p.drawText(QRectF(x - 12, y - 13, 24, 25), Qt.AlignCenter, "✓" if past else str(i + 1))
            p.setPen(QColor(tone if active else TEAL if past else MUTED))
            p.setFont(font(14, active or past))
            p.drawText(QRectF(x + 21, y - 14, 77, 28), Qt.AlignVCenter | Qt.AlignLeft, title)
        p.end()
