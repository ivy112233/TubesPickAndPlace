"""Operator controls for one autonomous empty-arm reset and one supported load."""
import json
import sys
from uuid import uuid4

from PyQt5.QtCore import QProcess, Qt
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFrame,
                             QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from . import p5, pickup, reset
from .p5_ui import STYLE_P5, title
from .widgets import button, card, label, prop, row


class ResetDialog(QDialog):
    def __init__(self, trial, root):
        super().__init__()
        self.trial, self.root = trial, root
        target = reset.goal(trial)
        self.request = uuid4().hex
        self.phase = "idle"
        self.evidence = self.receipt = self.reason = self.applied = None
        self.width_ok = False
        self.sent = False
        self.setWindowTitle("PiPER-X · 空爪复位与装盒")
        self.setStyleSheet(STYLE_P5)
        self.planned_position = reset.planned_position(trial)
        self.position_values = self.applied_position = self.planned_position
        self.trim_values = self.applied_trim = reset.NO_TRIM
        self.trim_seq = 0
        screen = self.screen().availableGeometry()
        self.resize(min(962, screen.width()-36), min(864, screen.height()-70))
        body = QVBoxLayout(self)
        body.setContentsMargins(18, 15, 18, 14)
        body.setSpacing(10)
        heading = row(label("P5 回座", "brand"), title(p5.describe(p5.TRIALS[trial])), label("B 臂 · can1", "muted"))
        heading.setStretch(1, 1)
        body.addLayout(heading)
        self.status = label("先预检，再确认移动。自动复位时保持空爪，请勿装盒。", "info")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        prop(self.status, "tone", "neutral")
        body.addWidget(self.status)
        # Keep the status and stop control visible on smaller remote displays.
        outer = body
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea, QWidget#stages { background: #eff3f6; }")
        stages = QWidget()
        stages.setObjectName("stages")
        scroll.setWidget(stages)
        outer.addWidget(scroll, 1)
        body = QVBoxLayout(stages)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        self.clear = QCheckBox("已退出示教和回放，空爪退清停稳，人员撤离，路径净空，急停可用")
        self.precheck = button("复位预检", self.prepare)
        self.go = button("确认空爪移动", self.launch)
        panel, form = card()
        body.addWidget(panel)
        xyz = ", ".join(f"{v:.2f}" for v in target.xyz)
        self.tolerance = label(reset.tolerance_text(), "muted")
        form.addLayout(row(title("1　空爪到达目标 P5"), label(f"清单 TCP　({xyz}) mm", "muted"),
                           None, self.tolerance, self.precheck))
        form.addLayout(row(self.clear, None, self.go))
        self.build_trim(body)
        panel, form = card()
        body.addWidget(panel)
        self.gap = title("实测开度　— mm")
        self.error_text = label("等待复位", "muted")
        form.addLayout(row(title("3　空爪调宽"), None, self.error_text, self.gap))
        self.width = QSpinBox()
        self.width.setRange(reset.OPEN_MIN, reset.OPEN_MAX)
        self.width.setSuffix(" mm")
        self.width.setValue(90)
        self.width.setMinimumWidth(94)
        self.settings = [self.width]
        controls = row(label("目标", "muted"), self.width)
        for n in (-5,-1,1,5):
            b = button(f"{n:+d}", lambda checked=False,d=n:self.width.setValue(self.width.value()+d))
            controls.addWidget(b)
            self.settings.append(b)
        for n in (60,75,90):
            b = button(f"{n} mm", lambda checked=False,w=n:self.width.setValue(w))
            self.settings.append(b)
            controls.addWidget(b)
        controls.addStretch()
        form.addLayout(controls)
        self.jaw_clear = QCheckBox("夹爪空载，人员和工具已退出夹指运动区域")
        self.apply = button("执行调宽", self.adjust)
        self.lock = button("锁定调节，准备装盒", self.lock_width)
        form.addLayout(row(self.jaw_clear, None, self.apply, self.lock))
        form.addWidget(label("范围 50–90 mm。加减和预设只改目标，点击执行才调爪。装盒前实测开度须达到 60 mm。", "muted"))
        panel, form = card()
        body.addWidget(panel)
        self.grip_force = title("力反馈　— N")
        self.grip_limit = label(f"要求 < −{reset.GRASP_FORCE_THRESHOLD_N:g} N，持续 ≥ 0.2 秒", "muted")
        form.addLayout(row(title("4　支承装盒并夹持"), None, self.grip_force, self.grip_limit,
                           None, title("手内计划　"+p5.TRIALS[trial]["planned_grasp"])))
        form.addWidget(label("等待锁定提示。用独立支承和上料工具定位，手指不得进入夹口。界面锁定不等同于安全隔离。", "muted"))
        self.loaded = QCheckBox("盒子已独立支承，手和工具已撤离夹口，现场允许夹持")
        self.grasp = button(f"确认夹持至 {reset.GRASP} mm", self.clamp)
        form.addLayout(row(self.loaded, None, self.grasp))
        self.manual = QCheckBox("已核实持盒稳定，按规程完成人工接管并进入原厂拖动示教记录状态")
        body.addWidget(title("5　停稳并释放控制后接管"))
        body.addWidget(self.manual)
        body.addStretch()
        self.stop = button("请求停止", self.cancel)
        prop(self.stop, "accent", "stop")
        self.back = button("返回", self.reject)
        self.enter = button("进入拖动示教", self.finish)
        outer.addLayout(row(self.stop, label("软件停止不能替代实体急停。", "muted"), None, self.back, self.enter))
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(pickup.PROJECT))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.drain)
        self.proc.finished.connect(self.completed)
        self.proc.errorOccurred.connect(self.process_error)
        self.width.valueChanged.connect(self.edited)
        for box in (self.clear, self.trim_clear, self.jaw_clear, self.loaded, self.manual):
            box.toggled.connect(self.refresh)
        self.refresh()

    def build_trim(self, body):
        panel, form = card()
        body.addWidget(panel)
        self.trim_current = label("", "muted")
        form.addLayout(row(title("2　基座位置与姿态微调（可选）"), None, self.trim_current))
        self.restore_position = button("还原位置", lambda: self.edit_trim(self.trim_values, self.planned_position))
        self.zero_trim = button("转角清零", lambda: self.edit_trim(reset.NO_TRIM, self.position_values))
        self.restore_position.setToolTip("恢复本条清单的 ΔXYZ，保留角度设置。点击执行微调才会移动。")
        self.zero_trim.setToolTip("恢复本条清单的姿态，保留位置设置。点击执行微调才会移动。")
        self.position_step, self.position_labels, self.position_buttons = self.axis_controls(
            form, "位置 ΔXYZ", "mm", reset.XYZ_STEPS_MM, self.shift_position, self.restore_position)
        self.trim_step, self.trim_labels, self.trim_buttons = self.axis_controls(
            form, "附加转角", "°", [reset.TRIM_STEP*n for n in (1,2,3)], self.shift_trim, self.zero_trim)
        self.trim_hint = label("", "muted")
        self.trim_hint.setWordWrap(True)
        form.addWidget(self.trim_hint)
        self.measured_xyz = label("", "muted")
        self.measured_xyz.setToolTip("空爪停稳时的实测 TCP 相对标准 P5 的位置偏差，按基座 X、Y、Z 排列。")
        self.trim_clear = QCheckBox("已确认空爪、人员撤离、微调路径净空")
        self.undo_trim = button("撤销编辑", lambda: self.edit_trim(self.applied_trim, self.applied_position))
        self.trim_apply = button("执行微调", self.apply_trim)
        form.addLayout(row(self.trim_clear, None, self.measured_xyz, None, self.undo_trim, self.trim_apply))

    def axis_controls(self, form, name, unit, steps, shift, restore):
        step = QComboBox()
        step.setAccessibleName(name + "步长")
        step.setToolTip("选择每次点击 − / + 的调整步长")
        for value in steps:
            step.addItem(f"步长 {value:g} {unit}", value)
        step.setFixedWidth(120)
        caption = label(name, "caption")
        caption.setFixedWidth(78)
        controls = row(caption, step)
        controls.setSpacing(7)
        labels, buttons = [], {}
        for i, axis in enumerate("XYZ"):
            controls.addStretch()
            controls.addWidget(label(axis, "caption"))
            value = label("", "caption")
            value.setFixedWidth(49)
            value.setAlignment(Qt.AlignCenter)
            labels.append(value)
            for sign, text in ((-1, "−"), (1, "+")):
                b = button(text, lambda checked=False, a=i, d=sign: shift(a, d))
                b.setAccessibleName(f"{name} 基座 {axis} 轴" + ("增加" if sign > 0 else "减少"))
                b.setFixedWidth(40)
                controls.addWidget(b)
                buttons[i, sign] = b
                if sign < 0:
                    controls.addWidget(value)
        controls.addStretch()
        controls.addWidget(restore)
        form.addLayout(controls)
        step.currentIndexChanged.connect(self.refresh)
        return step, labels, buttons

    @property
    def trim_pending(self):
        return self.position_values != self.applied_position or self.trim_values != self.applied_trim

    def refresh_trim(self, active):
        pending = self.trim_pending
        for values, applied, steps, labels, buttons, limits, unit in (
                (self.position_values, self.applied_position, self.position_step, self.position_labels,
                 self.position_buttons, reset.XYZ_LIMIT_MM, "mm"),
                (self.trim_values, self.applied_trim, self.trim_step, self.trim_labels,
                 self.trim_buttons, (reset.TRIM_MAX,)*3, "°")):
            steps.setEnabled(active)
            step = steps.currentData()
            for i, value in enumerate(values):
                labels[i].setText(f"{value:+.1f}" + ("°" if unit == "°" else ""))
                prop(labels[i], "tone", "wait" if value != applied[i] else "")
                for sign in (-1, 1):
                    b = buttons[i, sign]
                    valid = abs(value + sign * step) <= limits[i]
                    b.setEnabled(active and valid)
                    b.setToolTip(f"基座 {'XYZ'[i]} 轴 {sign*step:+.1f} {unit}，仅更改目标" if valid
                                 else f"超出 ±{limits[i]:g} {unit}，请减小步长或反向调整")
        self.undo_trim.setEnabled(active and pending)
        self.restore_position.setEnabled(active and self.position_values != self.planned_position)
        self.zero_trim.setEnabled(active and self.trim_values != reset.NO_TRIM)
        self.trim_clear.setEnabled(active and pending)
        self.trim_apply.setEnabled(active and pending and self.trim_clear.isChecked())
        if self.phase in ("adjust", "adjusting", "trimming", "locking", "locked", "grasping", "handover"):
            self.trim_current.setText(f"当前目标　{reset.position_text(self.applied_position)}　"
                                      f"附加角　{reset.trim_text(self.applied_trim)}")
        else:
            self.trim_current.clear()
        if pending and (active or self.phase == "trimming"):
            target = reset.trimmed_goal(self.trial, self.trim_values, self.position_values)
            vector = (target.rotation * p5.P5_ROT.inv()).as_rotvec(degrees=True)
            axes = "  ".join(f"{a} {v if abs(v) >= .005 else 0.:+.2f}°" for a, v in zip("XYZ", vector))
            state = "等待到位" if self.phase == "trimming" else "待执行"
            hint = f"{state} · 相对标准 P5　{reset.position_text(self.position_values)}　旋转向量　{axes}"
        else:
            hint = "位置相对标准 P5，X / Y 各 ±4 mm，Z ±3 mm。转角相对本条清单，每轴 ±1.5°。点击执行微调才会移动。"
        self.trim_hint.setText(hint)

    def shift_position(self, axis, sign):
        if self.position_buttons[axis, sign].isEnabled():
            values = list(self.position_values)
            values[axis] += sign * self.position_step.currentData()
            self.edit_trim(self.trim_values, values)

    def shift_trim(self, axis, sign):
        if self.trim_buttons[axis, sign].isEnabled():
            values = list(self.trim_values)
            values[axis] += sign * self.trim_step.currentData()
            self.edit_trim(values, self.position_values)

    def edit_trim(self, values, position):
        if self.phase == "adjust":
            self.trim_values = reset.trim_angles(values)
            self.position_values = reset.position_mm(position)
            self.trim_clear.setChecked(False)
            self.jaw_clear.setChecked(False)
            self.refresh()

    def apply_trim(self):
        if self.trim_apply.isEnabled() and self.available():
            self.trim_clear.setChecked(False)
            position = self.position_values
            if position == self.applied_position == self.planned_position:
                position = None  # Preserve the angle-only command when XYZ has not changed.
            command = reset.trim_command(self.trim_seq + 1, self.trim_values, position)
            self.send(command, "trimming", "正在检查路径并微调位置和姿态，请保持净空，等待停稳确认。")

    def message(self, text, tone="neutral"):
        self.status.setText(text)
        prop(self.status, "tone", tone)

    def refresh(self):
        phase = self.phase
        self.precheck.setEnabled(phase == "idle")
        self.clear.setEnabled(phase == "ready")
        self.go.setEnabled(phase == "ready" and self.clear.isChecked())
        self.refresh_trim(phase == "adjust")
        can_load = phase == "adjust" and not self.trim_pending
        for item in self.settings + [self.jaw_clear]:
            item.setEnabled(can_load)
        self.apply.setEnabled(can_load and self.jaw_clear.isChecked())
        self.lock.setEnabled(can_load and self.applied == self.width.value() and self.width_ok)
        self.loaded.setEnabled(phase == "locked")
        self.grasp.setEnabled(phase == "locked" and self.loaded.isChecked())
        self.manual.setEnabled(phase == "handover")
        self.enter.setEnabled(phase == "handover" and self.manual.isChecked())
        self.back.setEnabled(phase in ("idle", "failed", "handover"))
        self.stop.setEnabled(not self.back.isEnabled() and phase != "stopping")
        self.stop.setText("请求停止" if self.sent else "取消预检")
        for b in (self.precheck, self.go, self.trim_apply, self.apply, self.lock, self.grasp, self.enter):
            prop(b, "accent", "yes" if b.isEnabled() else "")

    def edited(self):
        self.jaw_clear.setChecked(False)
        self.refresh()

    def available(self):
        try:
            entry = p5.progress(p5.history(self.root)).get(self.trial)
            if entry and entry[1]["result"] != "需补采":
                raise ValueError("该条已登记或待复核，请返回清单。")
            return True
        except Exception as exc:
            self.message(str(exc), "bad")
            return False

    def prepare(self):
        if self.phase != "idle" or not self.available():
            return
        self.phase = "checking"
        self.refresh()
        self.message("正在检查 B 臂反馈、三相机身份、逆解和路径，不发送运动指令。")
        self.proc.start(sys.executable, ["-u", "-m", "piperx_capture.reset_worker",
                        "--trial", str(self.trial), "--grasp-mm", str(reset.GRASP),
                        "--request", self.request])

    def send(self, command, phase, note):
        self.phase = phase
        self.refresh()
        self.message(note, "wait")
        if self.proc.write(f"{command} {self.request}\n".encode()) < 0:
            self.cancel()

    def launch(self):
        if self.go.isEnabled() and self.available():
            self.sent = True
            self.send("GO", "moving", "已放行空爪移动，请远离并监看。等待目标位姿和停稳反馈。")

    def adjust(self):
        if self.apply.isEnabled():
            self.jaw_clear.setChecked(False)
            self.send(f"WIDTH {self.width.value()}", "adjusting", "空爪开度调整中，请保持净空。")

    def lock_width(self):
        if self.lock.isEnabled():
            self.send("LOCK", "locking", "正在锁定调节，请等待反馈。")

    def clamp(self):
        if self.grasp.isEnabled():
            self.gap.setText("实测开度　— mm")
            self.send("GRASP", "grasping", f"正在夹持至 {reset.GRASP} mm。保持独立支承，等待持盒、停稳和控制释放确认。")

    def cancel(self):
        if not self.stop.isEnabled():
            return
        self.phase = "stopping"
        self.refresh()
        self.proc.write(b"STOP\n")
        self.proc.closeWriteChannel()
        self.message("已请求停止。已发出的夹爪目标可能继续执行，请保持净空和支承，核实现场。", "wait")

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.phase = "failed"
            self.refresh()
            self.message(self.proc.errorString(), "bad")

    def drain(self):
        while self.proc.canReadLine():
            line = bytes(self.proc.readLine()).decode("utf-8", "replace").strip()
            if not line.startswith(pickup.PREFIX):
                if line:
                    print(line, flush=True)
                continue
            try:
                self.receive(json.loads(line[len(pickup.PREFIX):]))
            except Exception as exc:
                self.reason = str(exc)
                self.cancel()

    def receive(self, event):
        state = event["state"]
        if state == "error":
            self.reason = event["reason"]
            return
        if self.phase == "stopping":
            return
        if "gap" in event:
            self.gap.setText(f"实测开度　{event['gap']:.1f} mm")
        if state == "sample":
            if "force_n" in event:
                self.grip_force.setText(f"力反馈　{event['force_n']:+.3f} N")
            return
        if state == "ready" and self.phase == "checking":
            self.phase = "ready"
            self.message(f"预检通过，参考时长 {event['seconds']:.1f} 秒。请人工核对全程净空，确认后将接管并移动。", "wait")
        elif ((state == "arrived" and self.phase == "moving") or
              (state == "trimmed" and self.phase == "trimming")):
            if not reset.within_tolerance(event["mm"], event["deg"]):
                raise ValueError("到位误差超过允许范围")
            if state == "trimmed":
                if (event["sequence"] != self.trim_seq + 1 or
                        reset.trim_angles(event["trim_deg"]) != self.trim_values or
                        ("offset_xyz_mm" not in event and self.applied_position != self.planned_position) or
                        reset.position_mm(event.get("offset_xyz_mm", self.planned_position)) != self.position_values):
                    raise ValueError("微调回执与本次执行目标不符")
                self.trim_seq += 1
                self.applied_trim = self.trim_values
                self.applied_position = self.position_values
                self.width_ok = self.applied is not None and min(self.applied, event["gap"]) >= reset.LOAD_MIN
            self.phase = "adjust"
            text = f"空爪到位误差 {event['mm']:.3f} mm · {event['deg']:.3f}°"
            self.measured_xyz.clear()
            if "delta_xyz_mm" in event:
                xyz = ", ".join(f"{v:+.2f}" for v in event["delta_xyz_mm"])
                text += f"　XYZ 残差 ({xyz}) mm"
                actual = ", ".join(f"{v+d:+.2f}" for v, d in zip(self.applied_position, event["delta_xyz_mm"]))
                self.measured_xyz.setText(f"到位实测 ΔXYZ ({actual}) mm")
            self.error_text.setText(text)
            self.error_text.setToolTip("空爪停稳时，实测 TCP 相对当前生效目标的偏差，沿基座坐标轴表示。")
            note = "微调已到位并停稳。" if self.trim_seq else "P5 已停稳，可微调基座系位置和姿态。"
            self.message(note + "核对空爪开度，等待锁定调节后再装盒。", "ok")
        elif state == "adjusted" and self.phase == "adjusting" and event["width"] == self.width.value():
            self.phase = "adjust"
            self.applied = event["width"]
            self.width_ok = min(event["width"], event["gap"]) >= reset.LOAD_MIN
            self.message("调宽已完成。点击锁定后等待提示，再用支承工装定位盒子。" if self.width_ok
                         else "装盒开度不足，请增大目标并重新执行调宽。")
        elif state == "locked" and self.phase == "locking":
            self.phase = "locked"
            self.message("调节已锁定。按工位规程用独立支承和上料工具定位，手指不得进入夹口。", "wait")
        elif state == "released" and self.phase == "grasping":
            self.receipt = event["evidence"]
        else:
            raise ValueError("复位进程反馈顺序异常")
        self.refresh()

    def completed(self, code, status):
        self.drain()
        try:
            if (code or status != QProcess.NormalExit or self.phase != "grasping"
                    or not self.sent or not self.receipt or self.reason):
                raise ValueError(self.reason or "任务取消或未收到完整的交接反馈")
            if len(self.receipt.get("trim_history", [])) != self.trim_seq:
                raise ValueError("交接记录与微调次数不一致")
            self.evidence = reset.validate_handover(self.receipt, self.trial, self.request,
                                                    expected_trim=self.applied_trim,
                                                    expected_position=self.applied_position)
        except Exception as exc:
            self.phase = "failed"
            note = "请保持净空和支承，检查实物与控制器，勿直接重启。" if self.sent else "未启动复位。"
            self.message(f"{exc}　{note}", "bad")
        else:
            self.phase = "handover"
            target = reset.trimmed_goal(self.trial, self.applied_trim, self.applied_position)
            mm, deg = target.error(self.evidence["held_joints_rad"])
            self.message(f"持盒交接误差 {mm:.3f} mm · {deg:.3f}°。夹持和停稳已确认，控制进程已退出。"
                         "核实实物后按工位规程人工接管。", "ok")
            QApplication.alert(self)
        self.refresh()

    def finish(self):
        if self.enter.isEnabled() and self.evidence:
            self.accept()

    def reject(self):
        if self.back.isEnabled():
            super().reject()
        else:
            self.cancel()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.stop.isEnabled():
            self.cancel()
        else:
            super().keyPressEvent(event)
