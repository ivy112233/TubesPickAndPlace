"""P5 return-to-fixture workflow. The plan provides visual cues only."""
from pathlib import Path

import h5py
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QGridLayout,
                             QHeaderView, QLineEdit, QShortcut, QSlider, QTableWidget,
                             QTableWidgetItem, QVBoxLayout)

from . import p5, pickup, reset
from .episode import aligned_views, export, next_path
from .panel import view
from .recorded_mask import RecordedMasks
from .recording_ui import Recording
from .signals import FPS, TOP
from .widgets import STYLE, ImagePane, button, label, prop, row

STYLE_P5 = STYLE + """
QComboBox { background: white; padding: 4px 8px; border: 1px solid #b9ccd6; border-radius: 5px; }
QTableWidget { background: white; alternate-background-color: #f3f7fa; border: 1px solid #cbd9e1;
               selection-background-color: #c6eee6; selection-color: #12374a; }
QHeaderView::section { background: #e3ebf1; padding: 6px; border: none; font-weight: 600; }
"""


def combo(values, value=None):
    widget = QComboBox()
    widget.addItems(values)
    if value is not None:
        widget.setCurrentText(str(value))
    return widget


def title(text):
    widget = label(text, "caption")
    widget.setWordWrap(True)
    return widget


def play(parent, path):
    """Inspect one-based aligned frames without opening a camera or a second hardware session."""
    with h5py.File(path, "r") as f:
        timeline = dict(aligned_views(f, f["time_ns"][:]))
        masks = RecordedMasks(f)
        dlg = QDialog(parent)
        dlg.setWindowTitle("P5 · 原片复核" + (" · D455 已重标" if masks.geometry is not None else ""))
        dlg.resize(960, 740)
        layout = QVBoxLayout(dlg)
        image = ImagePane()
        layout.addWidget(image, 1)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(1, len(f["time_ns"]))
        layout.addWidget(slider)
        counter = label("", "caption")
        timer = QTimer(dlg, interval=round(1000/FPS))
        toggle = button("播放", lambda: pause() if timer.isActive() else start())

        def pause():
            timer.stop()
            toggle.setText("播放")

        def start():
            if slider.value() == slider.maximum():
                slider.setValue(1)
            timer.start()
            toggle.setText("暂停")

        def show():
            try:
                i = slider.value()
                counter.setText(f"帧 {i} / {slider.maximum()}")
                image.show_frame(view(f, timeline, i-1, masks), bgr=True)
                if i == slider.maximum():
                    pause()
            except Exception as exc:
                pause()
                counter.setText(str(exc))

        def step(delta):
            pause()
            slider.setValue(slider.value()+delta)

        for key, action in (("Space", toggle.click), ("A", lambda: step(-1)),
                            ("D", lambda: step(1)), ("Q", dlg.accept)):
            QShortcut(QKeySequence(key), dlg).activated.connect(action)
        slider.sliderPressed.connect(pause)
        slider.valueChanged.connect(show)
        timer.timeout.connect(lambda: slider.setValue(slider.value()+1))
        layout.addLayout(row(toggle, button("上帧", lambda: step(-1)), button("下帧", lambda: step(1)),
                             counter, None, button("返回", dlg.accept)))
        show()
        dlg.exec_()
        timer.stop()


class Result(QDialog):
    """The operator decides acceptance after stopping, never while moving the arm."""
    def __init__(self, path, parent=None, *, immediate=False):
        super().__init__(parent)
        self.path = Path(path)
        with h5py.File(path, "r") as f:
            self.item = t = p5.read_attempt(f)
        self.saved = None
        self.setWindowTitle("P5 回座 · 登记与复核")
        self.setStyleSheet(STYLE_P5)
        self.resize(950, 570)
        layout = QVBoxLayout(self)
        heading = row(label("P5 回座", "brand"), title(p5.describe(t)), button("查看原片", self.preview))
        heading.setStretch(1, 1)
        layout.addLayout(heading)
        layout.addWidget(label(f"记录 ID　{t['record_id']}　·　{t['frames']} 拍　·　全段 {t['recorded_s']:.2f} s", "muted"))
        measured = "，".join(f"{t[k]:+.2f}" for k in p5.KEYS[23:26])
        gaps = sum(t["frame_gaps"].values())
        handover = t.get("reset_handover") or {}
        if "arrival" in handover:
            a = handover["arrival"]
            xyz = ", ".join(f"{v:+.2f}" for v in a["delta_xyz_mm"])
            summary = (f"相对本条目标　空爪到位 {a['error_mm']:.3f} mm · {a['error_deg']:.3f}°　"
                       f"ΔXYZ ({xyz}) mm")
            if handover.get("trim_history"):
                layout.addWidget(title(summary))
                last = handover["trim_history"][-1]
                if "offset_xyz_mm" in last:
                    layout.addWidget(title("微调目标 · 相对标准 P5　" + reset.position_text(last["offset_xyz_mm"])))
                summary = (f"附加转角　{reset.trim_text(last['trim_deg'])}　"
                           f"微调后误差 {last['error_mm']:.3f} mm · {last['error_deg']:.3f}°")
            if "error_mm" in handover and "error_deg" in handover:
                summary += f"　持盒交接 {handover['error_mm']:.3f} mm · {handover['error_deg']:.3f}°"
            layout.addWidget(title(summary))
        layout.addWidget(title(f"录制起点相对标准 P5　ΔXYZ ({measured}) mm　角差 {t['measured_angle_deg']:.2f}°　"
                               f"开度 {t['measured_gap_mm']:.2f} mm　相机跳帧 {gaps}"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        self.fields = {}
        order = ("result", "sync_review", "mass_g", "balance", "actual_grasp", "first_landing",
                 "push_count", "regrasp_count", "return_s", "box_id", "pickup_version", "notes")
        for i, k in enumerate(order):
            value = t.get(k)
            if k in p5.CHOICES:
                choices = p5.CHOICES[k]
                w = combo(choices if k in ("result", "sync_review") else ("", *choices), value)
            else:
                w = QLineEdit("" if value is None else str(value))
                w.setMaxLength(240)
            self.fields[k] = w
            grid.addWidget(label(p5.PLAN["columns"][p5.KEYS.index(k)], "muted"), i//2, 2*(i%2))
            grid.addWidget(w, i//2, 2*(i%2)+1)
        self.fields["mass_g"].setPlaceholderText("盒体与内容物合计")
        self.fields["return_s"].setPlaceholderText("可按录像填写实际回座时长")
        self.fields["push_count"].setPlaceholderText("已就位可填 0")
        self.fields["balance"].setPlaceholderText("均匀、偏左、偏前等")
        if t.get("pickup_handover"):
            version = self.fields["pickup_version"]
            version.setReadOnly(True)
            version.setToolTip(t["pickup_handover"]["report"])
        if t.get("reset_handover"):
            data = t["reset_handover"]
            self.fields["pickup_version"].setReadOnly(True)
            self.fields["pickup_version"].setPlaceholderText(
                f"空爪复位 · 装盒 {data['loading_width_mm']} mm · 持盒 {data['gap_mm']:.1f} mm")
        elif t["pickup"] == "否":
            self.fields["pickup_version"].setPlaceholderText("快速复位，不适用可留空")
        layout.addLayout(grid)
        self.pushes = [p[2:] for p in t["pushes"]]
        self.push_button = button("", self.edit_pushes)
        self.show_count()
        layout.addLayout(row(self.push_button, label("逐推可选，帧号从 1 开始。推和重抓分别计数。", "muted"), None))
        self.confirm = QCheckBox("已确认抓姿符合计划、完全入座、松爪退清并静置 1 秒，录像、动作和反馈完整")
        layout.addWidget(self.confirm)
        self.info = label("合格后立即导出训练文件。" if immediate else "合格后可用 export-session 批量导出。", "info")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        save = button("保存登记", self.save)
        prop(save, "accent", "yes")
        layout.addLayout(row(label("未登记的原片会保留在待复核列表。", "muted"), None, button("稍后复核", self.reject), save))

    def show_count(self):
        self.push_button.setText(f"逐推记录 · {len(self.pushes)} 条")

    def preview(self):
        try:
            play(self, self.path)
        except Exception as exc:
            self.info.setText(str(exc))
            prop(self.info, "tone", "bad")

    def edit_pushes(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("逐推记录 · 可横向滚动，按发生顺序填写")
        dlg.resize(990, 400)
        body = QVBoxLayout(dlg)
        headers = p5.PLAN["push_columns"][2:]
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setDefaultSectionSize(132)
        table.setAlternatingRowColors(True)
        body.addWidget(table)

        def add(values):
            index = table.rowCount()
            table.insertRow(index)
            for j, value in enumerate(values):
                if j+2 in p5.PUSH_CHOICES:
                    table.setCellWidget(index, j, combo(("", *p5.PUSH_CHOICES[j+2]), value))
                else:
                    table.setItem(index, j, QTableWidgetItem("" if value is None else str(value)))
            table.setCurrentCell(index, 0)

        for push in self.pushes:
            add(push)
        body.addLayout(row(button("新增一推", lambda: add([None]*len(headers))),
                           button("删除选中行", lambda: table.removeRow(table.currentRow())),
                           None, button("取消", dlg.reject), button("确认", dlg.accept)))
        if dlg.exec_():
            self.pushes = [[table.cellWidget(i, j).currentText() if table.cellWidget(i, j)
                            else table.item(i, j).text().strip() for j in range(table.columnCount())]
                           for i in range(table.rowCount())]
            self.show_count()

    def save(self):
        fields = {k: w.currentText() if isinstance(w, QComboBox) else w.text().strip()
                  for k, w in self.fields.items()}
        try:
            if fields["result"] == "合格" and not self.confirm.isChecked():
                raise ValueError("请先核对回座、静置和数据完整性，再勾选验收确认。")
            self.saved = p5.review(self.path, fields, self.pushes)
        except Exception as exc:
            self.info.setText(str(exc))
            prop(self.info, "tone", "bad")
            return
        self.accept()


class Ledger(QDialog):
    """Offline browser and entry point. Merely opening the ledger never claims the station."""
    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root = Path(root)
        self.selected = None
        self.setWindowTitle("PiPER-X · P5 回座清单")
        self.setStyleSheet(STYLE_P5)
        self.resize(1060, 665)
        body = QVBoxLayout(self)
        self.stats = label("", "caption")
        body.addLayout(row(label("P5 回座", "brand"), self.stats, None, button("导出进度表", self.tables)))
        body.addWidget(title("先采 19–54　空爪自动复位，停稳后可微调位置和姿态，再调爪装盒　　　再采 01–18　白桌自主取盒至 P5"))
        body.addWidget(label("默认选中首条未录或需补采的任务，可手动选行。打开任务不会移动，预检后须另行确认运动。", "muted"))
        headers = ["序号", "起点", "盒色", "重量", "目标座", "P5 设置", "ΔXYZ mm", "基座轴", "计划抓姿", "进度"]
        self.table = QTableWidget(len(p5.CAPTURE_ORDER), len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(70)
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        for col in (1, 5, 6, 8, 9):
            header.setSectionResizeMode(col, QHeaderView.Stretch)
        body.addWidget(self.table, 1)
        self.detail = title("")
        body.addWidget(self.detail)
        self.note = label("", "muted")
        self.note.setWordWrap(True)
        body.addWidget(self.note)
        self.check = button("复核登记", self.inspect)
        self.preview = button("查看原片", self.show_raw)
        self.start = button("进入示教采集", self.choose)
        prop(self.start, "accent", "yes")
        body.addLayout(row(self.preview, self.check, None, button("返回", self.reject), self.start))
        self.table.currentCellChanged.connect(self.update_selection)
        self.reload()

    def reload(self, selected=None):
        self.records = p5.history(self.root)
        self.state = p5.progress(self.records)
        self.stats.setText(p5.counts(self.state))
        for row_index, i in enumerate(p5.CAPTURE_ORDER):
            t = p5.TRIALS[i]
            pickup = t["pickup"] == "是"
            status = self.state[i][1]["result"] if i in self.state else "未录"
            values = [f"{i:02d}", "白桌取盒" if pickup else "自动复位", t["color"], t["weight_class"],
                      t["side"], t["p5_setting"], "沿用实测" if pickup else
                      " / ".join(f"{t[k]:+g}" for k in p5.KEYS[6:9]),
                      "—" if pickup or t["axis"] == "无" else f"{t['axis']} {t['angle_deg']:+g}°",
                      t["planned_grasp"], status]
            for col, text in enumerate(values):
                cell = QTableWidgetItem("  " + text + "  ")
                cell.setTextAlignment(Qt.AlignCenter)
                if col == 2:
                    cell.setForeground(QColor({"红":"#b93232", "黄":"#8d6400", "绿":"#087554"}[text]))
                if col == 9 and status != "未录":
                    cell.setBackground(QColor({"合格":"#d6efe3", "待复核":"#fff0c4", "需补采":"#ffdad4"}[status]))
                self.table.setItem(row_index, col, cell)
        target = selected or p5.suggested(self.state) or p5.CAPTURE_ORDER[0]
        self.table.setCurrentCell(p5.CAPTURE_ORDER.index(target), 0)
        self.update_selection()

    def current_trial(self):
        index = self.table.currentRow()
        return p5.CAPTURE_ORDER[index] if index >= 0 else None

    def update_selection(self):
        i = self.current_trial()
        if i is None:
            for action in (self.start, self.check, self.preview):
                action.setEnabled(False)
            return
        path, item = self.state.get(i, (None, {}))
        self.detail.setText(p5.describe(p5.TRIALS[i]))
        self.note.setText(str(path or self.root))
        self.check.setEnabled(item.get("result") == "待复核")
        self.preview.setEnabled(bool(item.get("frames")))
        self.start.setText("自主取盒至 P5…" if pickup.automatic(i) else "自动复位与调爪…")
        self.start.setEnabled(item.get("result") not in ("合格", "待复核"))

    def choose(self):
        if not self.start.isEnabled():
            return
        self.selected = self.current_trial()
        self.accept()

    def inspect(self):
        i = self.current_trial()
        try:
            dlg = Result(self.state[i][0], self)
            if dlg.exec_():
                self.reload(i)
                if dlg.saved["result"] == "合格":
                    self.note.setText("已登记合格。使用 export-session 导出该次录制的训练文件。")
        except Exception as exc:
            self.note.setText(str(exc))

    def show_raw(self):
        try:
            play(self, self.state[self.current_trial()][0])
        except Exception as exc:
            self.note.setText(str(exc))

    def tables(self):
        try:
            self.note.setText(f"进度表已保存到　{p5.save_tables(self.root, self.records)}")
        except Exception as exc:
            self.note.setText(str(exc))


def publish(raw, session):
    path = export(raw, next_path(session, "training"))
    size = (path.stat().st_size + raw.stat().st_size) / 1e6
    return f"已登记合格，已导出 {path.name}，原片与训练文件共 {size:.1f} MB。"


class P5Recording(Recording):
    """Freeze the selected plan for a take. Close the writer before opening the review dialog."""
    def __init__(self, rig, config, session, selected, *, handover=None):
        if (not handover or handover["trial"] != selected or handover["hold_confirmed"] is not True
                or pickup.automatic(selected) == (handover.get("kind") == "reset")):
            raise ValueError("请先完成对应条目的取盒或复位交接")
        if not pickup.automatic(selected):
            reset.validate_handover(handover, selected, handover["request"])
        self.handover = handover
        self.consumed = False
        super().__init__(rig, config, session)
        self.setWindowTitle("PiPER-X · P5 回座示教")
        self.heading.setText("P5 回座示教")
        self.setStyleSheet(STYLE_P5)
        self.saving_raw = False
        self.which = QComboBox()
        self.which.setEnabled(False)
        self.heading.setText(f"P5 回座示教 · {handover.get('policy', '自动复位')} 已交接")
        self.stats = label("", "muted")
        self.live_delta = label("", "muted")
        self.live_delta.setWordWrap(True)
        self.live_delta.setToolTip("按与 D455 帧配对的实测关节计算，旋转向量各分量沿基座 X、Y、Z 轴。")
        self.plan = title("")
        self.body.insertWidget(1, self.plan)
        self.which.currentIndexChanged.connect(self.describe)
        self.next_stop = QTimer(self, interval=1000, singleShot=True)
        self.next_stop.setTimerType(Qt.PreciseTimer)
        self.next_stop.timeout.connect(self.stop_after_settle)
        self.tail = button("已退清 · 续录 1 秒", self.settle)
        for k in "sfi":
            self.actions[k].hide()
        actions = self.tools.itemAt(self.tools.count()-1).layout()
        actions.insertWidget(1, self.live_delta, 1)
        actions.addWidget(self.tail)
        self.tools.insertLayout(0, row(label("清单", "caption"), self.which, None, self.stats))
        self.reload()

    def reload(self):
        current = p5.progress(p5.history(self.session.parent))
        self.stats.setText(p5.counts(current))
        self.which.blockSignals(True)
        self.which.clear()
        i = self.handover["trial"]
        t = p5.TRIALS[i]
        status = current[i][1]["result"] if i in current else "未录"
        if not self.consumed and status in ("未录", "需补采"):
            self.which.addItem(f"{i:02d}　{t['color']}盒 {t['weight_class']}载 · {t['side']}座　{status}", i)
        self.which.blockSignals(False)
        self.describe()

    def describe(self):
        i = self.which.currentData()
        if self.handover and self.consumed:
            self.plan.setText("本次交接已录制。退出后从 P5 回座清单选择下一条或补采，每次重新完成交接。")
        else:
            text = p5.describe(p5.TRIALS[i]) if i else "没有可录条目，请返回清单查看复核进度。"
            if self.handover and "trim_deg" in self.handover:
                if "offset_xyz_mm" in self.handover:
                    text += "　·　微调目标 " + reset.position_text(self.handover["offset_xyz_mm"])
                text += "　·　附加转角 " + reset.trim_text(self.handover["trim_deg"])
            self.plan.setText(text)

    def make_take(self):
        trial = self.which.currentData()
        current = p5.progress(p5.history(self.session.parent))
        if not trial or (trial in current and current[trial][1]["result"] != "需补采"):
            self.reload()
            raise ValueError("本条已保存，请查看清单。")
        if self.consumed or trial != self.handover["trial"]:
            raise ValueError("请从清单重新发起本条交接")
        return super().make_take(p5_trial=trial, handover=self.handover)

    def settle(self):
        if self.rig.take and not self.next_stop.isActive():
            self.next_stop.start()
            self.tail.setEnabled(False)
            self.message("保持静置，1 秒后自动结束录制。")

    def stop_after_settle(self):
        if self.rig.take and self.isVisible():
            self.dispatch("r")

    def act(self, key):
        if key != "r" or self.job is not None:
            return
        if self.rig.take is None:
            super().act(key)
            self.consumed = True
            self.message("入座、松爪并退清后，点击「已退清 · 续录 1 秒」。已静置或需提前停录可点「结束录制」。")
            return
        self.next_stop.stop()
        take = self.rig.detach()
        self.saving_raw = True
        self.job = self.writer.submit(take.finish, "interrupted" if self.rig.error else "pending_review")
        self.start.setEnabled(False)
        self.tail.setEnabled(False)
        self.exit.setEnabled(False)
        self.status_text("正在保存", "neutral")
        self.info.setText("正在保存原片，随后可登记结果。")

    def register(self):
        job, self.job = self.job, None
        self.saving_raw = False
        raw = job.result()
        if self.rig.error:
            raise self.rig.error
        immediate = self.immediate.isChecked()
        dialog = Result(raw, self, immediate=immediate)
        dialog.exec_()
        item = dialog.saved or dialog.item
        self.reload()
        if item["result"] == "合格" and immediate:
            self.job = self.writer.submit(publish, raw, self.session)
            self.info.setText("原片已保存，正在导出训练文件。")
            return
        self.exit.setEnabled(True)
        self.message(f"第 {item['trial']:02d} 条 · {item['result']}　原片 {raw.stat().st_size/1e6:.1f} MB　"
                     f"{item['record_id']}")

    def update_view(self):
        if self.saving_raw:
            if not self.job.done():
                return
            active = self.timer.isActive()
            self.timer.stop()
            try:
                self.register()
            finally:
                if active and self.isVisible():
                    self.timer.start()
        super().update_view()
        if self.job is not None:
            return
        idle = self.rig.take is None
        self.live_delta.clear()
        if idle and not self.waiting and self.which.count():
            xyz, rot = p5.deviation(self.frames[TOP].joints)
            mm = ", ".join(f"{v:+.1f}" for v in xyz)
            deg = ", ".join(f"{v:+.1f}" for v in rot)
            self.live_delta.setText(f"实测 ΔXYZ ({mm}) mm　基座旋转向量 ({deg}) °")
        self.tail.setEnabled(not idle and not self.next_stop.isActive())
        if self.which.count() == 0:
            self.start.setEnabled(False)
        if idle and not self.waiting and not self.note:
            self.info.setText("请核对实测抓姿、三路画面和遮罩，在 P5 持盒停稳后开始录制。")
