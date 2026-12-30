"""Optional launcher and the existing direct command entry points."""
from datetime import datetime
import json
from pathlib import Path

import cv2
from PyQt5.QtWidgets import QDialog, QFileDialog, QLineEdit, QMessageBox, QVBoxLayout

from .calibration_ui import Calibration
from .live import open_rig
from .mask import METHOD, SPLIT, Mask, initial_polygon
from .mask_video import Replay
from .mask_video_ui import ClipReview, ClipWindow
from .recording_ui import Recording
from .widgets import STYLE, application, button, card, label, prop, row


def session(command, path, output, load_config, *, p5_trial=None):
    """Validate the selected files before claiming devices. Release before showing results."""
    if command == "mask-video":
        config = load_config(path)
        Mask(config)
        with open_rig(None, top_only=True) as rig:
            window = ClipWindow(rig, config, output)
            window.run()
            return window.saved
    if command == "review-mask":
        if output.exists():
            raise FileExistsError(f"新标定文件已存在  {output}")
        replay = Replay(path)
        try:
            return output if ClipReview(replay, output).run() else None
        finally:
            replay.close()
    if command == "record":
        config = load_config(path)
        Mask(config)
        if p5_trial is not None:
            return guided_pickup(p5_trial, config, output)
        folder = output / datetime.now().strftime("record_%Y%m%d_%H%M%S_%f")
        with open_rig(config) as rig:
            Recording(rig, config, folder).run()
        return None

    tuning = command == "tune-mask"
    dest = output if tuning else path
    if not dest.parent.is_dir():
        raise FileNotFoundError(f"配置文件的父目录不存在 {dest.parent}")
    if dest.exists():
        raise FileExistsError(f"已有同名文件，请指定新文件  {dest}")
    config = None
    if tuning:
        config = load_config(path)
        if config.get("mask_method") not in (METHOD, SPLIT):
            if not all(k in config for k in ("palm_flange_m", "elbow_base_m", "radii_m")):
                raise ValueError("请提供本项目已标定的配置")
            config = initial_polygon(config)
        Mask(config)
    elif not hasattr(cv2, "aruco") or not hasattr(cv2, "calibrateRobotWorldHandEye"):
        raise RuntimeError("需要带 aruco 和 calibrateRobotWorldHandEye 的 OpenCV")
    with open_rig(None, top_only=tuning) as rig:
        saved = Calibration(rig, dest, config).run()
    return dest if saved else None


def guided_pickup(trial, config, output):
    from .pickup_ui import PickupDialog
    from .p5_ui import P5Recording

    from .pickup import automatic
    from .reset_ui import ResetDialog
    pickup = (PickupDialog if automatic(trial) else ResetDialog)(trial, output)
    while pickup.exec_() == QDialog.Accepted:
        if not pickup.evidence or not pickup.manual.isChecked() or pickup.phase != "handover":
            raise ValueError("尚未确认人工接管")
        folder = output / datetime.now().strftime("record_%Y%m%d_%H%M%S_%f")
        window = None
        try:
            with open_rig(config) as rig:
                window = P5Recording(rig, config, folder, trial, handover=pickup.evidence)
                window.run()
            return
        except Exception as exc:
            if window is not None and window.consumed:
                raise
            # Retry a failed passive connection without moving the robot a second time.
            pickup.manual.setChecked(False)
            pickup.message(f"示教连接失败。{exc}　核实持盒与示教状态后可重连，不会重复执行运动。", "bad")


class Launcher(QDialog):
    def __init__(self, root, load_config, *, initial_config=None):
        super().__init__()
        self.load_config = load_config
        self.setWindowTitle("PiPER-X  ·  示教工作台")
        self.setStyleSheet(STYLE)
        self.resize(830, 565)
        self.root = root
        self.last_clip = None
        body = QVBoxLayout(self)
        body.setContentsMargins(24, 22, 24, 18)
        body.setSpacing(14)
        body.addLayout(row(label("PiPER-X", "brand"), label("示教工作台", "heading"),
                           None, label("B 臂  /  can1", "muted")))
        sources, fields = card()
        body.addWidget(sources)
        self.path = QLineEdit(str(initial_config or root/"calibration.json"))
        self.folder = QLineEdit(str(root/"sessions"))
        self.path.setReadOnly(True)
        self.folder.setReadOnly(True)
        fields.addLayout(row(label("标定文件", "muted"), self.path, button("选择文件", self.pick_config)))
        fields.addLayout(row(label("录制目录", "muted"), self.folder, button("选择目录", self.pick_folder)))
        actions, items = card()
        body.addWidget(actions)
        self.buttons = {}
        for key, title, note in (
                ("mask-video", "录制遮罩视频", "仅录 D455 原画面和配对关节，供助手标注。无需手动拖点。"),
                ("review-mask", "视频标注复核", "离线回看录像，载入标注或修正遮罩，不连接设备。"),
                ("calibrate", "首次标定", "安装变化或没有外参时，先联合标定，再标定手掌与小臂。"),
                ("tune-mask", "三位置遮罩", "复用已有外参，只开 D455。依次定格左、中、右位并另存。"),
                ("record", "示教采集", "自由示教，预览三路相机和顶视遮罩。"),
                ("p5", "P5 回座清单", "先采 19–54 自动复位与装盒，再采 01–18 白桌自主取盒。打开清单不连接设备。")):
            action = button(title, lambda checked, mode=key: self.start(mode))
            action.setObjectName(key)
            action.setMinimumSize(145, 34)
            self.buttons[key] = action
            items.addLayout(row(action, label(note), None))
        self.state = label("尚未连接设备。确认工位已准备好后，点击相应操作连接相机并读取 can1。", "info")
        self.state.setWordWrap(True)
        prop(self.state, "tone", "neutral")
        body.addWidget(self.state)
        body.addLayout(row(label("取盒和复位会控制 B 臂及夹爪。录制阶段只读，关闭工作台不能替代急停。", "muted"), None,
                           button("关闭", self.reject)))
        self.describe_config()

    def describe_config(self):
        path = Path(self.path.text())
        next_action = "calibrate"
        if path.is_file():
            try:
                config = self.load_config(path)
                if config.get("mask_method") == SPLIT:
                    Mask(config)
                    next_action = "record"
                    self.state.setText("已选择三位置分段遮罩。可复核遮罩或进入示教采集。")
                else:
                    next_action = "mask-video"
                    self.state.setText("已有外参。点击「录制遮罩视频」留存示范，之后可在「视频标注复核」中检查。")
            except (ValueError, OSError, TypeError, KeyError) as exc:
                self.state.setText(f"请检查标定文件  {exc}")
        for key, item in self.buttons.items():
            prop(item, "accent", "yes" if key == next_action else "")

    def pick_config(self):
        file, _ = QFileDialog.getOpenFileName(self, "选择已有标定", self.path.text(), "标定文件 (*.json)")
        if file:
            self.path.setText(file)
            self.describe_config()
            prop(self.state, "tone", "neutral")

    def pick_folder(self):
        directory = QFileDialog.getExistingDirectory(self, "选择录制目录", self.folder.text())
        if directory:
            self.folder.setText(directory)
            self.last_clip = None

    def start(self, command):
        try:
            if command == "review-mask":
                self.review_video()
                return
            trial = None
            if command == "p5":
                from .p5_ui import Ledger
                ledger = Ledger(Path(self.folder.text()).expanduser(), self)
                if not ledger.exec_():
                    return
                command, trial = "record", ledger.selected
            path = Path(self.path.text().strip()).expanduser()
            if not self.path.text().strip() or path.is_dir():
                raise ValueError("请指定标定文件路径")
            if command != "calibrate" and not path.is_file():
                raise ValueError("请先完成首次标定，或点击「选择文件」打开已有的标定文件。")
            output = Path(self.folder.text().strip()).expanduser()
            if command in ("record", "mask-video") and (not self.folder.text().strip() or output.is_file()):
                raise ValueError("请选择有效的录制目录")
            if command == "tune-mask" or (command == "calibrate" and path.exists()):
                suggested = path.with_name("calibration_split_" + datetime.now().strftime("%Y%m%d_%H%M%S.json"))
                file, _ = QFileDialog.getSaveFileName(
                    self, "另存新标定文件", str(suggested), "标定文件 (*.json)",
                    options=QFileDialog.DontConfirmOverwrite)
                if not file:
                    return
                if command == "calibrate":
                    path = Path(file)
                else:
                    output = Path(file)
            self.state.setText("正在打开本条任务…" if trial else "正在连接设备，请稍候…")
            prop(self.state, "tone", "neutral")
            self.state.repaint()
            options = {} if trial is None else {"p5_trial": trial}
            saved = session(command, path, output, self.load_config, **options)
            if saved and command == "mask-video":
                self.last_clip = saved
                info = json.loads((saved/"manifest.json").read_text())
                summary = f"已保存 {info['frames']} 帧，跳过 {info['skipped_feedback']} 帧。"
                if not info["suggested_indices"]:
                    self.state.setText(f"{summary}未找到间距足够的三个位置，建议扩大左右活动范围后补录。\n{saved}")
                    prop(self.state, "tone", "wait")
                    return
                self.state.setText(f"{summary}请告诉助手「遮罩视频已录好」。\n{saved}")
                for key, item in self.buttons.items():
                    prop(item, "accent", "yes" if key == "review-mask" else "")
            elif saved:
                self.path.setText(str(saved))
                self.describe_config()
                self.state.setText(f"已保存并选用新标定  {saved.name}。设备已释放。")
            else:
                if trial is not None:
                    self.state.setText("请核实 B 臂及夹爪现状。需要继续时从 P5 回座清单选择下一条。")
                else:
                    self.state.setText("操作结束，设备已释放。")
            prop(self.state, "tone", "ok")
        except Exception as exc:
            self.state.setText(str(exc))
            prop(self.state, "tone", "bad")
            print(exc, flush=True)

    def review_video(self):
        root = Path(self.folder.text()).expanduser()
        latest = self.last_clip or max(root.glob("mask_video_*/manifest.json"), default=root)
        if latest.name == "manifest.json":
            latest = latest.parent
        file, _ = QFileDialog.getOpenFileName(self, "选择遮罩录像目录中的 d455.avi",
                                              str(latest/"d455.avi"), "遮罩录像 (d455.avi)")
        if not file:
            return
        self.last_clip = Path(file).parent
        dest = self.root / datetime.now().strftime("calibration_split_%Y%m%d_%H%M%S_%f.json")
        saved = session("review-mask", self.last_clip, dest, self.load_config)
        if saved:
            self.path.setText(str(saved))
            self.describe_config()
            self.state.setText(f"已另存并选用  {saved.name}。原标定文件未修改。")
            prop(self.state, "tone", "ok")


def run(args, root, load_config):
    app = application()
    if args.command == "gui":
        Launcher(root, load_config, initial_config=args.config).exec_()
        return
    try:
        saved = session(args.command, args.config, getattr(args, "output", None), load_config)
    except Exception as exc:
        QMessageBox.critical(None, "PiPER-X 操作未完成", str(exc))
        raise
    if saved:
        QMessageBox.information(None, "视频已保存" if args.command == "mask-video" else "标定已保存", str(saved))
