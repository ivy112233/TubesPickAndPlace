"""Click-through ChArUco calibration and live overhead mask editing."""
import json

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QMessageBox, QProgressBar, QStackedWidget, QVBoxLayout, QWidget

from .board import Target
from .calibration import board_pose, cross_view_error, solve, validation_error, wrist_sample
from .editor import ArmEditor
from .mask import EDGES, POSITIONS, MAX_MARGIN, optics
from .signals import HEIGHT, TOP, WIDTH, WRIST
from .widgets import Console, label, prop, row

CAMERAS = {TOP: "顶部  ·  D455", WRIST: "腕部  ·  D435i"}
MEASUREMENT_ERRORS = (ValueError, cv2.error, np.linalg.LinAlgError)


def usable(points):
    if points is None:
        return False
    try:
        points.require_plane()
    except ValueError:
        return False
    return True


def verify(pose, frames, hits):
    results = []
    complete = True
    for key, name in ((TOP, "顶视"), (WRIST, "腕部")):
        try:
            error = validation_error(pose, key, frames[key].joints, hits[key])
            results.append(f"{name} {error:.2f} px")
        except MEASUREMENT_ERRORS:
            complete = False
            results.append(name + "未验证")
    try:
        error = cross_view_error(pose, frames[WRIST].joints, hits[WRIST], hits[TOP])
        results.append(f"跨相机 {error:.2f} px")
    except MEASUREMENT_ERRORS as exc:
        complete = False
        results.append(f"跨相机未验证（{exc}）")
    return complete, "验证 RMS    " + "    /    ".join(results)


class Calibration(Console):
    def __init__(self, rig, output, config=None):
        super().__init__(rig, "双相机标定", CAMERAS.values())
        self.output = output
        self.setWindowTitle("PiPER-X  ·  " + ("双相机标定" if config is None else "调整顶视遮罩"))
        self.tuning = config is not None
        self.ref = self.pose = self.editor = self.saved_editor = None
        self.samples = []
        self.hits = {}
        self.verified = False
        self.stack = QStackedWidget()
        self.tools.addWidget(self.stack)
        self.panes[0].pointer.connect(self.drag_mask)
        self.cal_actions = self.actions
        self.edit_actions = {}
        if not self.tuning:
            self.target = Target()
            self.lenses = {k: optics(rig.optics[k], k) for k in CAMERAS}
            self.build_calibration()
        self.build_editor()
        if self.tuning:
            self.edit(config)
        self.controls.setToolTip(f"保存到 {output}")

    def page(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        self.stack.addWidget(widget)
        return layout

    def build_calibration(self):
        box = self.page()
        self.guide = label("", "caption")
        self.count = label("", "muted")
        self.progress = QProgressBar()
        self.progress.setRange(0, 15)
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(130)
        box.addLayout(row(self.guide, None, self.count, self.progress))
        buttons = row()
        for key, name in (("t", "锁定顶视参考"), (" ", "采集腕部姿态"), ("p", "求解外参"),
                          ("v", "验证外参"), ("m", "编辑遮罩"), ("u", "撤销上一步")):
            control = self.bind(key, name)
            control.setMinimumHeight(33)
            control.setToolTip("快捷键  " + ("空格" if key == " " else key.upper()))
            buttons.addWidget(control, 1)
        box.addLayout(buttons)

    def build_editor(self):
        def tool(key, name):
            item = self.bind(key, name, mapping=self.edit_actions)
            item.setToolTip("快捷键  " + key.upper())
            return item

        box = self.page()
        self.edge = QComboBox()
        self.edge.addItems(list(EDGES.values()))
        self.edge.setMinimumHeight(32)
        self.edge.currentIndexChanged.connect(self.set_edge)
        self.edge.setToolTip("选择小臂进入 D455 画面的边，三位共用")
        self.position_count = label("", "caption")
        slots = [tool(k, f"定格{p}位") for k,p in zip("fgh", POSITIONS)]
        box.addLayout(row(self.position_count, *slots, None, tool("a", "确认本位"),
                          tool("c", "取消定格"), tool("x", "重采三位")))
        self.margin = label("", "caption")
        self.step = label("", "muted")
        box.addLayout(row(label("小臂入画边", "muted"), self.edge, label("小臂余量", "muted"),
                          tool("<", "−2 px"), self.margin, tool(">", "+2 px"), None, self.step))
        objects = [tool(str(i), f"点 {i}" if i else "整体") for i in range(5)]
        arrows = [tool(key, name) for key, name in zip("ijkl", ("上移", "左移", "下移", "右移"))]
        box.addLayout(row(label("手掌", "muted"), *objects, None, *arrows))
        back = [] if self.tuning else [tool("b", "返回标定")]
        save = tool("s", "保存并退出")
        save.setToolTip(str(self.output))
        prop(save, "accent", "yes")
        box.addLayout(row(tool("-", "缩小"), tool("+", "放大"), tool("r", "旋转 90°"),
                          tool("[", "降低"), tool("]", "升高"), tool("u", "撤销"), tool("d", "还原"),
                          None, *back, save))

    def set_edge(self, index):
        e = self.editor
        if e is not None and not any(e.samples):
            e.edge = list(EDGES)[index]
            e.span = e.default_span()
            self.note = ""
            self.refresh()

    def edit(self, config):
        self.editor = self.saved_editor or ArmEditor(config, self.rig.optics[TOP])
        self.edge.blockSignals(True)
        self.edge.setCurrentIndex(list(EDGES).index(self.editor.edge))
        self.edge.blockSignals(False)
        self.actions = self.edit_actions
        self.stack.setCurrentIndex(self.stack.count()-1)
        self.heading.setText("手掌与小臂分段遮罩")
        self.titles[0].setText("D455  ·  手掌 / 小臂")
        self.titles[1].setText("D455  ·  遮罩预览")
        self.panes[0].setCursor(Qt.CrossCursor)
        self.note = ""

    def update_view(self):
        self.frames, _, self.waiting = self.rig.snapshot()
        if self.editor is not None:
            self.draw_editor()
        else:
            self.draw_calibration()

    def draw_calibration(self):
        self.hits = {}
        for i, key in enumerate(CAMERAS):
            frame = self.frames.get(key)
            hit = None
            if frame is not None:
                try:
                    hit = self.target.detect(frame.rgb, self.lenses[key])
                except cv2.error:
                    pass
                view = frame.rgb.copy()
                if hit is not None:
                    for x, y in np.rint(hit.uv).astype(int):
                        cv2.circle(view, (x, y), 4, (107, 234, 80), 1, cv2.LINE_AA)
                self.panes[i].show_frame(view)
            self.hits[key] = hit
            suffix = "   ·   参考已锁定" if key == TOP and self.ref is not None else ""
            self.detail[i].setText(f"实时角点  {0 if hit is None else len(hit.ids)} / 24{suffix}")

        n = len(self.samples)
        self.progress.setValue(min(n, 15))
        self.count.setText(f"腕部已采  {n}  组   ·   建议 15–20 组")
        locked, solved = self.ref is not None, self.pose is not None
        top, wrist = usable(self.hits[TOP]), usable(self.hits[WRIST])
        if not locked:
            next_key, hint = "t", "确认绿色圆圈贴合棋盘交点，再锁定顶视参考"
        elif not solved:
            next_key = "p" if n >= 15 else " "
            hint = "换高度和倾角，停稳后采集腕部姿态" if n < 15 else "样本已达建议数量，可求解外参或继续采集"
        else:
            next_key = "m" if self.verified else "v"
            hint = "查看验证误差，确认后编辑遮罩" if self.verified else "换一个新姿态，停稳后验证外参"
        self.guide.setText(hint)
        enabled = {"t": not n and top, " ": locked and wrist, "p": n >= 3,
                   "v": solved and (top or wrist), "m": solved, "u": locked}
        for key, item in self.actions.items():
            item.setEnabled(enabled[key] and (not self.waiting or key == "u"))
            prop(item, "accent", "yes" if key == next_key else "")
        self.actions["t"].setText("重新锁定顶视" if locked else "锁定顶视参考")
        self.actions["u"].setText("撤销上次采样" if n else "清除顶视参考")
        problem = ""
        if not locked and not top:
            problem = "顶部相机未看清标定板，请检查遮挡、反光和角点分布。"
        elif locked and not solved and not wrist:
            problem = "腕部相机未看清标定板，请调整视角，确保至少有 4 个不同且非共线的角点。"
        self.feedback("保持标定板固定，遮住板外同编号的方码。绿色圆圈表示实时检测到的角点。", problem)

    def draw_editor(self):
        e = self.editor
        if TOP in self.frames:
            for pane, image in zip(self.panes, e.panes(self.frames[TOP], bool(self.waiting))):
                pane.show_frame(image, bgr=True)
        else:
            e.can_save = False
            e.drag = e.entry_drag = None
        count = sum(s is not None for s in e.samples)
        frozen = e.slot is not None
        active = not self.waiting and not e.busy and TOP in self.frames
        self.edge.setEnabled(not count and not frozen)
        self.position_count.setText(f"三位置   {count} / 3")
        self.margin.setText(f"{e.margin} px")
        mode = f"{POSITIONS[e.slot]}位定格" if frozen else "实时插值" if count == 3 else "实时参考"
        if not frozen and e.profile is not None and e.x is not None:
            if e.x < e.profile.x[0]:
                mode = "沿用左位"
            elif e.x > e.profile.x[-1]:
                mode = "沿用右位"
        self.detail[0].setText(f"{mode}    腕部 X  {e.x:.0f} px" if e.x is not None else mode)
        self.detail[1].setText(f"覆盖  {e.coverage:.1f}%" if e.can_save else "暂无有效遮罩")
        self.step.setText(f"手掌高度偏移  {e.mask.corners[0, 2]*1000:+.0f} mm")
        self.actions["a"].setText(f"确认{POSITIONS[e.slot]}位" if frozen else "确认本位")
        for key, item in self.actions.items():
            item.setEnabled(active and frozen)
            if key.isdigit():
                prop(item, "accent", "yes" if frozen and int(key) == e.selected else "")
        for i, key in enumerate("fgh"):
            sample = e.samples[i]
            text = f"{POSITIONS[i]}位  {sample['wrist_x_px']:.0f} px" if sample else f"定格{POSITIONS[i]}位"
            self.actions[key].setText(text)
            self.actions[key].setEnabled(active and not frozen and e.x is not None)
            next_slot = not frozen and count < 3 and e.samples.index(None) == i
            prop(self.actions[key], "accent", "yes" if next_slot else "")
        self.actions["a"].setEnabled(active and frozen and e.can_save)
        prop(self.actions["a"], "accent", "yes" if frozen else "")
        self.actions["c"].setEnabled(frozen and not e.busy)
        self.actions["x"].setEnabled(active and not frozen and count > 0)
        self.actions["<"].setEnabled(active and e.margin > 0)
        self.actions[">"].setEnabled(active and e.margin < MAX_MARGIN)
        self.actions["s"].setEnabled(active and e.ready)
        self.actions["u"].setEnabled(active and frozen and bool(e.history))
        if not self.tuning:
            self.actions["b"].setEnabled(active and not frozen)
        if frozen:
            hint = "画面已定格。拖动 1–4 和内部框住手掌，沿边拖动橙色 A、B 夹住小臂入口，检查右图后确认。"
        elif count < 3:
            hint = "选择小臂入画边。按顶视画面从左到右变换腕部位置，每次停稳后点击绿色定格按钮。"
        else:
            hint = "实时插值中。复核左右移动、升降和转腕，保留夹指与目标。点击对应位置可重新定格。"
        self.feedback(hint, e.problem)

    def drag_mask(self, kind, x, y):
        if self.editor is None or self.waiting:
            return
        e = self.editor
        e.mouse(kind, x*WIDTH-.5, y*HEIGHT-.5)
        self.note = ""
        if e.notice:
            self.message(e.notice, "wait")
            e.notice = ""
        self.refresh()

    def act(self, key):
        # Recheck device readiness, but use the displayed frames and their paired joints.
        if (self.editor is not None and key != "c") or (self.editor is None and key != "u"):
            _, _, waiting = self.rig.snapshot()
            if waiting:
                return
        if self.editor is not None:
            self.act_editor(key)
            return
        if key == "t":
            if self.samples:
                raise ValueError("请先撤销腕部样本，再更换顶视参考")
            board_pose(self.hits[TOP], self.lenses[TOP])
            self.ref = self.hits[TOP]
            self.message(f"顶视参考已锁定，共 {len(self.ref.ids)} 个角点。保持标定板不动。")
        elif key == " ":
            sample = wrist_sample(self.frames[WRIST], self.hits[WRIST], self.lenses[WRIST])
            if any(s.frame_number == sample.frame_number or
                   np.allclose(s.flange_base, sample.flange_base) for s in self.samples):
                raise ValueError("重复帧或相同姿态，请更换腕部位置与倾角。")
            self.samples.append(sample)
            self.message(f"已采集第 {len(self.samples)} 组腕部姿态，共 {len(sample.points.ids)} 个角点。")
        elif key == "u":
            if self.samples:
                self.samples.pop()
                self.message(f"已撤销上次采样，剩余 {len(self.samples)} 组。")
            else:
                self.ref = None
                self.message("已清除参考，请重新锁定顶视。")
        elif key == "p":
            self.verified = False
            self.pose = None
            self.pose = solve(self.rig.optics, self.ref, self.samples)
            self.saved_editor = None
            self.message(f"求解完成    /    顶视 RMS  {self.pose['fit_rms_px']:.2f} px"
                         f"    /    腕部 RMS  {self.pose['wrist_rms_px']:.2f} px")
            print("腕部逐组 RMS (px)", np.round(self.pose["wrist_pose_rms_px"], 2))
            return
        elif key == "v":
            self.verified, result = verify(self.pose, self.frames, self.hits)
            self.message(result, "ok" if self.verified else "wait")
            return
        elif key == "m":
            self.edit(self.pose)
            return
        self.verified = False
        self.pose = None

    def act_editor(self, key):
        e = self.editor
        self.note = ""
        if key in "fgh":
            e.freeze("fgh".index(key), self.frames[TOP])
        elif key == "a":
            e.confirm()
        elif key == "c":
            e.cancel()
        elif key == "x":
            if QMessageBox.question(self, "重采三位", "清空当前窗口内的三个位置？已保存的文件不会改变。",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
                e.samples = [None]*3
                e.profile = None
                e.dirty = True
        elif key == "b" and not self.tuning and not e.busy and e.slot is None:
            self.saved_editor = e
            self.editor = None
            self.actions = self.cal_actions
            self.stack.setCurrentIndex(0)
            self.heading.setText("双相机标定")
            self.panes[0].unsetCursor()
            for title, name in zip(self.titles, CAMERAS.values()):
                title.setText(name)
            self.message("已保留三位置进度。重新求解外参会清空本次遮罩进度。")
        elif key == "s":
            text = json.dumps(e.result(), indent=2, allow_nan=False)
            try:
                with self.output.open("x") as f:
                    f.write(text + "\n")
            except FileExistsError as exc:
                raise ValueError(f"文件已存在，未覆盖。请指定新文件名。  {self.output}") from exc
            print("已保存外参与三位置分段遮罩", self.output, flush=True)
            self.accept()
        else:
            e.key(key)

    def reject(self):
        if self.ref is not None or (self.editor is not None and (self.editor.dirty or self.editor.slot is not None)):
            if not self.confirm_exit("退出将放弃本次未保存的标定和遮罩，确定退出吗？"):
                return
        super().reject()
