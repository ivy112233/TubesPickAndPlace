"""V10.2 operator desktop. No arguments opens an archived order."""

from __future__ import annotations

import argparse
from pathlib import Path

from .protocol import DEFAULT_ARCHIVE


def main():
    parser = argparse.ArgumentParser(
        description="V10.2 P12 分阶段工作台。默认回放历史 AF5 → BE4，不连接设备。", allow_abbrev=False
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--station",
        action="store_true",
        help="现场模式。开窗不连接设备，人工确认前往观察位后才启动工作站。",
    )
    modes.add_argument(
        "--record",
        type=Path,
        metavar="DIR",
        default=DEFAULT_ARCHIVE,
        help="从指定的原始记录目录读取双相机图像和反馈。",
    )
    args = parser.parse_args()
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    from .visual import CSS
    from .window import Window

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication(["V10.2"])
    app.setStyle("Fusion")
    app.setStyleSheet(CSS)
    window = Window(None if args.station else args.record.resolve())
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
