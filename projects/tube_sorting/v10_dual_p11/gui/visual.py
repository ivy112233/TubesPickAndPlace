"""Colors, typography and compact vector icons for the desktop console."""

from __future__ import annotations

from functools import lru_cache

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QFont, QIcon, QPainter, QPixmap
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import QFrame, QLabel, QPushButton

INK = "#172d41"
SLATE = "#506579"
MUTED = "#718497"
TEAL = "#006e67"
TUBE = "#cd473c"
PALE = "#e0f3ef"
CORAL = "#fff0eb"
EDGE = "#dbe3ea"
DARK = "#142b3d"
FONT = "Noto Sans CJK SC"

CSS = """
QWidget { font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif; font-size:14px;color:#172d41; }
QWidget#desk,QDialog {background:#f1f5f8;}
QFrame#header {background:#122a3c;}
QFrame#card {background:#ffffff;border:1px solid #dbe3ea;border-radius:13px;}
QFrame#divider {background:#e3eaef;}
QFrame#banner {background:#f3f7fa;border-radius:9px;}
QToolTip {background:#193348;color:white;border:0px;padding:5px;}
QPushButton {padding:0 13px; background:white;color:#264257;border:1px solid #ccd8e1;
 border-radius:7px;font-weight:500;}
QPushButton:hover {background:#f1f7fa;border-color:#94aebb;}
QPushButton:focus {border:2px solid #5285c8;}
QPushButton:pressed {background:#deebf0;}
QPushButton[skin=primary] {background:#00756b;color:white;border-color:#00756b;font-size:15px;font-weight:600;}
QPushButton[skin=primary]:hover {background:#005f59;}
QPushButton[skin=primary]:pressed {background:#004c48;}
QPushButton[skin=primary]:focus {border:2px solid #5cc9bc;}
QPushButton[skin=dark] {background:#203d50;color:white;border-color:#3b5667;}
QPushButton[skin=dark]:hover {background:#35566c;}
QPushButton[skin=stop] {background:#c63636;color:white;border-color:#ea6161;font-weight:600;}
QPushButton[skin=stop]:hover {background:#ac272a;}
QPushButton[skin=stop]:focus {border:2px solid #ffcccc;}
QPushButton[skin=stop]:disabled {background:#263e50;color:#adc0cf;border-color:#476072;}
QPushButton[skin=flat] {color:#445f73;background:transparent;border:1px solid transparent;
 padding:0px 7px;font-size:13px;}
QPushButton[skin=flat]:hover,QPushButton[skin=flat]:focus {background:#edf3f6;color:#007166;}
QPushButton[skin=tab] {border:0;background:#eef3f6;font-size:13px;padding:0 9px;color:#617589;}
QPushButton[skin=tab]:checked {background:#d8f0eb;color:#00685e;font-weight:600;}
QPushButton[skin=tab]:hover,QPushButton[skin=tab]:focus {border:1px solid #88b4ad;}
QPushButton:disabled,QPushButton[skin=primary]:disabled,QPushButton[skin=flat]:disabled {
 color:#8799a7;background:#ecf1f4;border-color:#e4ebef;}
QPlainTextEdit {background:#112938;color:#e2edf3;font-family:"DejaVu Sans Mono","Noto Sans CJK SC";
 font-size:13px;border:0;padding:12px;border-radius:8px;}
QComboBox {border:1px solid #cbd8df;background:white;padding:0 9px;border-radius:6px;}
QComboBox QAbstractItemView {background:white;color:#203d50;selection-background-color:#deefec;selection-color:#00665f;}
QLineEdit {border:1px solid #cbd8df;background:white;padding:6px;border-radius:6px;}
QScrollBar:vertical {width:10px;background:#e5ecef;}
QScrollBar::handle:vertical {background:#99adbc;min-height:36px;border-radius:4px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0px;}
"""

PATHS = {
    "mark": '<path d="M3 3h7M5 3v11a3 3 0 0 0 6 0V3M14 3h7M15 3v15a3 3 0 0 0 6 0V3M5 9h6m4 3h6" />',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor" stroke="none"/>',
    "reload": '<path d="M20 10a8 8 0 1 0-2 7m2-13v6h-6"/>',
    "eye": '<path d="M2 12c5-10 15-10 20 0-5 10-15 10-20 0Z"/><circle cx="12" cy="12" r="3"/>',
    "view": '<rect x="3" y="6" width="18" height="14" rx="3"/><circle cx="12" cy="13" r="4"/><path d="m7 6 2-3h6l2 3"/>',
    "expand": '<path d="M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6"/>',
    "log": '<rect x="5" y="3" width="14" height="18" rx="2"/><path d="M9 8h6m-6 4h6m-6 4h3"/>',
    "clear": '<path d="m5 5 14 14M5 19 19 5"/>',
    "arrow": '<path d="M3 12h17m-6-6 6 6-6 6"/>',
    "check": '<path d="m4 12 5 5L20 6"/>',
    "path": '<circle cx="5" cy="6" r="3"/><circle cx="19" cy="18" r="3"/><path d="M8 6h8a3 3 0 0 1 0 6H8a3 3 0 0 0 0 6h8"/>',
    "copy": '<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M5 15H3V3h12v2"/>',
    "alert": '<path d="M12 3 2 21h20L12 3ZM12 9v5m0 3h.1"/>',
    "point": '<circle cx="12" cy="12" r="7"/><path d="M2 12h5m10 0h5M12 2v5m0 10v5"/>',
}


def font(size: int, bold: bool = False) -> QFont:
    f = QFont(FONT)
    f.setPixelSize(size)
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


@lru_cache(maxsize=64)
def icon(name: str, color: str = SLATE, size: int = 18) -> QIcon:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{PATHS[name]}</svg>'
    )
    pix = QPixmap(size * 3, size * 3)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(svg.replace("currentColor", color).encode()).render(painter)
    painter.end()
    pix.setDevicePixelRatio(3)
    return QIcon(pix)


def label(
    text: str = "", size: int = 14, color: str = INK, bold: bool = False, style: str = ""
) -> QLabel:
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setStyleSheet(f"font-size:{size}px;color:{color};font-weight:{600 if bold else 400};" + style)
    return w


def button(text: str, name: str, skin: str = "", glyph: str = "", height: int = 36) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(name)
    b.setProperty("skin", skin)
    b.setFixedHeight(height)
    b.setCursor(Qt.PointingHandCursor)
    b.setAutoDefault(False)
    if glyph:
        b.setIcon(icon(glyph, "#ffffff" if skin in ("primary", "dark", "stop") else SLATE))
        b.setIconSize(QSize(18, 18))
    return b


def panel(name: str = "card") -> QFrame:
    box = QFrame()
    box.setObjectName(name)
    return box
