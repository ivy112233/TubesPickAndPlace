"""Operator-gated autonomous pickup. No passive recording device is open here."""
import json
from pathlib import Path
import sys
from uuid import uuid4

from PyQt5.QtCore import QProcess, Qt, QTimer
from PyQt5.QtWidgets import QApplication, QCheckBox, QDialog, QPlainTextEdit, QVBoxLayout

from . import p5, pickup
from .p5_ui import STYLE_P5, combo, title
from .widgets import button, card, label, prop, row


class PickupDialog(QDialog):
    def __init__(self, trial, root):
        super().__init__()
        self.trial, self.root = trial, root
        self.request = uuid4().hex
        self.phase = "idle"
        self.sent = self.cancelled = False
        self.detail = self.folder = self.released = self.evidence = None
        self.setWindowTitle("PiPER-X · 白桌自主取盒与交接")
        self.setStyleSheet(STYLE_P5)
        self.resize(890, 600)
        body = QVBoxLayout(self)
        body.setContentsMargins(20, 18, 20, 16)
        body.setSpacing(12)
        heading = row(label("P5 回座", "brand"), title(p5.describe(p5.TRIALS[trial])),
                      label("B 臂 · can1", "muted"))
        heading.setStretch(1, 1)
        body.addLayout(heading)
        panel, form = card()
        body.addWidget(panel)
        self.policy = combo(list(pickup.POLICIES.values()))
        self.precheck = button("取盒预检", self.prepare)
        prop(self.precheck, "accent", "yes")
        form.addLayout(row(title("1　预检"), label("取盒策略", "muted"), self.policy,
                           None, self.precheck))
        form.addWidget(label("检查模型、相机身份、B 臂反馈和起步路径。预检不发送运动指令。", "muted"))
        form.addWidget(title("2　自主取盒至 P5"))
        self.clear = QCheckBox("已结束示教和回放，空爪停稳，人员撤离，路径净空，急停可用")
        self.clear.setEnabled(False)
        self.go = button("确认启动并移至取盒起点", self.launch)
        self.go.setEnabled(False)
        self.clear.toggled.connect(lambda yes: self.go.setEnabled(yes and self.phase == "ready"))
        form.addLayout(row(self.clear, None, self.go))
        form.addWidget(title("启动会调爪并移动。起点停稳后，在 PICK 窗口核对盒色和绿框，确认净空后按 Enter 取盒。"))
        form.addWidget(label("在 PICK 窗口按空格、Esc 或 Q 请求停止。软件停止不能替代实体急停。", "muted"))
        self.status = label("请先预检。取盒和三相机录制分时使用设备。", "info")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        prop(self.status, "tone", "neutral")
        body.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(120)
        self.log.setPlaceholderText("此处显示本次取盒的进度和报告路径")
        self.log.setStyleSheet("background: white; border: 1px solid #cbd9e1; padding: 6px;")
        body.addWidget(self.log, 1)
        self.manual = QCheckBox("已确认持盒稳定，按工位规程完成人工接管，已进入原厂拖动示教记录状态")
        self.manual.setEnabled(False)
        body.addWidget(title("3　停稳后人工接管"))
        body.addWidget(self.manual)
        self.enter = button("进入拖动示教", self.finish)
        self.enter.setEnabled(False)
        self.manual.toggled.connect(lambda yes: self.enter.setEnabled(yes and self.phase == "handover"))
        self.stop = button("请求停止", self.cancel)
        prop(self.stop, "accent", "stop")
        self.stop.setEnabled(False)
        self.back = button("返回", self.reject)
        body.addLayout(row(self.stop, None, self.back, self.enter))
        self.watch = QTimer(self, interval=500)
        self.watch.timeout.connect(self.wait_for_release)
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(pickup.PROJECT))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.drain)
        self.proc.finished.connect(self.completed)
        self.proc.errorOccurred.connect(self.process_error)

    def message(self, text, tone="neutral"):
        self.status.setText(text)
        prop(self.status, "tone", tone)

    def available(self):
        try:
            state = p5.progress(p5.history(self.root))
            if self.trial in state and state[self.trial][1]["result"] != "需补采":
                raise ValueError("该条已登记或待复核，请返回清单检查。")
            return True
        except Exception as exc:
            self.message(str(exc), "bad")
            return False

    def prepare(self):
        if self.phase != "idle" or not self.available():
            return
        self.chosen = list(pickup.POLICIES)[self.policy.currentIndex()]
        pickup.expected(self.trial, self.chosen)
        self.phase = "checking"
        self.precheck.setEnabled(False)
        self.policy.setEnabled(False)
        self.back.setEnabled(False)
        self.stop.setEnabled(True)
        self.stop.setText("取消预检")
        self.message("正在校验策略、历史录像、相机身份和 B 臂反馈，请稍候。")
        args = ["-u", "-m", "piperx_capture.pickup_worker", "--trial", str(self.trial),
                "--policy", self.chosen, "--request", self.request]
        self.proc.start(sys.executable, args)

    def launch(self):
        if self.phase != "ready" or not self.clear.isChecked() or not self.available():
            return
        self.phase = "moving"
        self.sent = True
        self.clear.setEnabled(False)
        self.go.setEnabled(False)
        self.stop.setText("请求停止")
        self.message("B 臂即将运动，请远离。请在 PICK 窗口监看，核对绿框后按 Enter 放行一次取盒。", "wait")
        if self.proc.write(("GO " + self.request + "\n").encode()) < 0:
            self.cancel()

    def cancel(self):
        if self.phase not in ("checking", "ready", "moving"):
            return
        self.cancelled = True
        self.phase = "stopping"
        self.stop.setEnabled(False)
        self.clear.setEnabled(False)
        self.go.setEnabled(False)
        self.proc.write(b"STOP\n")
        self.proc.closeWriteChannel()
        self.message("已请求停止，等待程序退出。请检查实物与保持反馈，未确认前不要接管。"
                     if self.sent else "正在取消预检，等待进程退出。", "wait")

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.phase = "failed"
            self.back.setEnabled(True)
            self.stop.setEnabled(False)
            self.message("取盒进程启动失败　" + self.proc.errorString(), "bad")

    def drain(self):
        while self.proc.canReadLine():
            line = bytes(self.proc.readLine()).decode("utf-8", "replace").strip()
            if not line.startswith(pickup.PREFIX):
                if line:
                    self.log.appendPlainText(line)
                continue
            try:
                self.receive(json.loads(line[len(pickup.PREFIX):]))
            except Exception as exc:
                self.detail = str(exc)
                self.cancel()

    def receive(self, event):
        kind = event["state"]
        if kind == "ready" and self.phase == "checking":
            self.phase = "ready"
            self.clear.setEnabled(True)
            prop(self.go, "accent", "yes")
            self.message("预检通过。请核对现场条件再确认启动，确认后将自动调爪并移动到起点。", "wait")
        elif kind == "starting" and self.phase == "moving":
            self.folder = event["folder"]
            self.log.appendPlainText("取盒记录　" + self.folder)
            self.watch.start()
        elif kind == "released" and self.phase == "moving":
            self.released = event["folder"]
        elif kind == "error":
            self.detail = event["reason"]

    def wait_for_release(self):
        # The original worker may still be exporting its replay after the arm has stopped.
        if self.phase == "moving" and (Path(self.folder)/"result.json").is_file():
            self.watch.stop()
            self.message("取盒动作已结束，正在保存报告和视频。请继续监看，等待取盒进程退出和保持确认。", "wait")

    def completed(self, code, status):
        self.drain()
        self.watch.stop()
        self.stop.setEnabled(False)
        self.go.setEnabled(False)
        self.clear.setEnabled(False)
        self.back.setEnabled(True)
        try:
            if (code != 0 or status != QProcess.NormalExit or self.phase != "moving" or self.cancelled
                    or not self.sent or self.detail or not self.folder or self.folder != self.released):
                raise ValueError(self.detail or "任务已取消或未收到本次取盒释放确认")
            self.evidence = pickup.handover(self.folder, self.request, self.trial, self.chosen)
        except Exception as exc:
            self.phase = "failed"
            note = "请按工位规程确认机械臂与持盒状态，禁止直接重启取盒。" if self.sent else "未启动运动。"
            self.message(f"无法进入示教。{exc}　{note}", "bad")
            return
        self.phase = "handover"
        self.message(f"P5 已到达，原位保持已确认，取盒进程已退出。触发偏差 {self.evidence['trigger_mm']:.2f} mm。"
                     "请核实实物并按工位规程人工接管，保留自然抓姿。", "ok")
        self.manual.setEnabled(True)
        QApplication.alert(self)
        prop(self.enter, "accent", "yes")

    def finish(self):
        if self.phase == "handover" and self.manual.isChecked() and self.evidence:
            self.accept()

    def reject(self):
        if self.phase in ("checking", "ready", "moving", "stopping"):
            self.cancel()
            return
        super().reject()
