"""Operator console. Commands are available only for the worker's current question."""

from __future__ import annotations

from datetime import datetime
from math import ceil
from pathlib import Path
from time import monotonic

from PyQt5.QtCore import QProcess, Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .channel import Worker
from .dialogs import Consent, Journal
from .maps import Steps
from .panels import Photos, Racks, single
from .visual import INK, SLATE, TEAL, TUBE, button, icon, label, panel

STEPS = {
    "observe": 0,
    "select": 1,
    "plan": 1,
    "planned": 1,
    "empty": 1,
    "pick": 2,
    "review": 2,
    "loaded": 2,
    "align": 3,
    "place_auto": 3,
    "insert": 4,
    "inspect": 4,
}
ACTION = {
    "plan": ("检查路径", "path"),
    "refresh": ("重新取景", "reload"),
    "empty": ("空爪高位核对", "path"),
    "pick": ("抓取并持管回程", "arrow"),
    "place_auto": ("确认持管并自动放置", "arrow"),
    "held": ("我已确认试管被提起", "check"),
    "replay": ("回放纠偏结果", "view"),
    "observe": ("前往观察位 3", "eye"),
    "edit": ("重新选孔", "reload"),
    "log": ("查看运行记录", "log"),
    "exit": ("关闭窗口", "clear"),
}


class Window(QWidget):
    def __init__(self, record: Path | None):
        super().__init__()
        self.record = record
        self.real = record is None
        self.setObjectName("desk")
        self.setWindowTitle(
            "V10.2 P17 试管分拣工作台  ·  " + ("实机调试" if self.real else "存档回放")
        )
        self.setWindowIcon(icon("mark", TEAL, 32))
        self.setMinimumSize(1000, 625)
        bounds = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1380, bounds.width() - 40), min(840, bounds.height() - 68))
        self.worker = Worker(self)
        self.worker.packet.connect(self.receive)
        self.worker.done.connect(self.complete)
        self.dialog = None
        self.journal = Journal(self)
        self.worker.info.connect(self.journal.write)
        self.racks = Racks()
        self.photos = Photos(self)
        self.steps = Steps()
        self.plan = {}
        self.observation = {}
        self.pending = {}
        self.result = {}
        self.replay = None
        self.failure = ""
        self.insertion_interrupted = False
        self.stopping = False
        self.closing = False
        self.finished = False
        self.stage = "idle"
        self.primary = ""
        self.secondary = ""
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.tick)
        self.build()
        self.racks.changed.connect(self.selection)
        self.racks.message.connect(self.invalid)
        self.racks.set_editable(False)
        self.set_stop(False)
        if self.real:
            self.set_state("待连接")
            self.task(
                "准备观察",
                "确认爪内无管、两架开盖、路径净空。确认后会调节空爪并前往观察位。",
                "observe",
            )
            self.note("窗口已就绪，未连接设备。现场急停须保持可用。")
        else:
            self.set_state("读取存档")
            self.photos.caption.setText("正在读取历史图像")
            self.task("加载记录", "正在用 V10.2 读取历史照片并识别两架孔位。")
            self.journal.location(str(record.resolve()))
            self.note("存档模式只使用已有文件，所有实机动作均已关闭。")
            self.launch()

    def build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = panel("header")
        bar = QHBoxLayout(head)
        bar.setContentsMargins(22, 12, 22, 12)
        bar.setSpacing(12)
        glyph = label()
        glyph.setPixmap(icon("mark", "#63dbcd", 31).pixmap(31, 31))
        bar.addWidget(glyph)
        bar.addWidget(label("试管分拣工作台", 20, "white", True))
        bar.addWidget(label("V10.2 P17", 14, "#8edbd1", True))
        bar.addSpacing(10)
        color, bg = ("#ffdcab", "#60432a") if self.real else ("#b6dcff", "#214967")
        bar.addWidget(
            label(
                "实机调试" if self.real else "存档回放",
                13,
                color,
                True,
                f"background:{bg};padding:4px 11px;border-radius:5px;",
            )
        )
        self.state = label("", 13, "#d7e3eb")
        bar.addWidget(self.state)
        bar.addStretch()
        self.finish = button("结束会话", "finish", "dark")
        self.finish.clicked.connect(lambda: self.submit("finish"))
        self.finish.hide()
        bar.addWidget(self.finish)
        self.logs = button("运行记录", "logs", "dark", "log")
        self.logs.clicked.connect(self.open_log)
        bar.addWidget(self.logs)
        self.stop = button(
            "停止任务" if self.real else "结束回放", "stop", "stop" if self.real else "dark", "stop"
        )
        bar.addWidget(self.stop)
        self.stops = [self.stop, self.photos.gallery.stop, self.journal.stop]
        for btn in self.stops:
            btn.clicked.connect(self.interrupt)
        outer.addWidget(head)
        body = QVBoxLayout()
        body.setContentsMargins(20, 4, 20, 8)
        body.setSpacing(6)
        body.addWidget(self.steps)
        row = QHBoxLayout()
        row.setSpacing(15)
        row.addWidget(self.racks, 66)
        right = QVBoxLayout()
        right.setSpacing(12)
        right.addWidget(self.photos, 1)
        controls = panel()
        controls.setMinimumWidth(338)
        block = QVBoxLayout(controls)
        block.setContentsMargins(16, 12, 16, 15)
        block.setSpacing(7)
        heading = QHBoxLayout()
        self.heading = single("", 17, INK, True)
        heading.addWidget(self.heading, 1)
        self.edit = button("重新选孔", "edit", "flat", "reload", 29)
        self.edit.clicked.connect(lambda: self.submit("edit"))
        heading.addWidget(self.edit)
        block.addLayout(heading)
        self.help = label("", 14, SLATE)
        self.help.setMinimumWidth(4)
        self.help.setWordWrap(True)
        self.help.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.help.setMinimumHeight(45)
        block.addWidget(self.help)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.main = button("", "primary", "primary", height=43)
        self.alt = button("", "secondary", height=43)
        self.main.clicked.connect(lambda: self.click(self.primary))
        self.alt.clicked.connect(lambda: self.click(self.secondary))
        actions.addWidget(self.main, 1)
        actions.addWidget(self.alt)
        block.addLayout(actions)
        right.addWidget(controls)
        row.addLayout(right, 34)
        body.addLayout(row, 1)
        bottom = QHBoxLayout()
        bottom.setContentsMargins(2, 3, 2, 0)
        name = label("最近事件", 13, SLATE, True)
        bottom.addWidget(name)
        self.last = single()
        bottom.addWidget(self.last, 1)
        bottom.addWidget(
            label(
                "软件停止不能替代硬件急停" if self.real else "只读存档  ·  未连接设备",
                13,
                TUBE if self.real else TEAL,
                True,
            )
        )
        body.addLayout(bottom)
        outer.addLayout(body, 1)

    def set_state(self, text):
        self.state.setText("●  " + text)

    def note(self, text):
        self.journal.write(text)
        stamp = datetime.now().strftime("%H:%M:%S")
        self.last.setToolTip(text)
        self.last.setText(
            self.last.fontMetrics().elidedText(
                f"{stamp}   {text}", Qt.ElideRight, self.last.width() if self.isVisible() else 645
            )
        )

    def set_stop(self, on):
        self.stop.setEnabled(on)
        for btn in self.stops[1:]:
            btn.setVisible(on and self.real)

    def stage_at(self, stage):
        self.stage = stage
        self.steps.current = STEPS.get(stage, self.steps.current)
        self.steps.update()

    def task(self, title, help_text, primary="", secondary="", *, warn=False):
        self.heading.setText(title)
        self.heading.setStyleSheet(f"font-size:17px;font-weight:600;color:{TUBE if warn else INK};")
        self.help.setToolTip(help_text)
        self.help.setText(help_text if len(help_text) <= 82 else help_text[:77] + "…")
        self.primary, self.secondary = primary, secondary
        for btn, action in [(self.main, primary), (self.alt, secondary)]:
            btn.setVisible(bool(action))
            btn.setEnabled(bool(action))
            if action:
                name, glyph = ACTION[action]
                btn.setText(name)
                btn.setIcon(icon(glyph, "#ffffff" if btn == self.main else SLATE))
        self.edit.setVisible("edit" in self.pending.get("actions", ()) and primary != "edit")
        self.finish.setVisible(self.real and "finish" in self.pending.get("actions", ()))
        self.racks.set_editable(self.pending.get("stage") == "select")

    def open_log(self):
        self.journal.show()
        self.journal.raise_()
        self.journal.activateWindow()

    def launch(self):
        self.set_stop(True)
        self.worker.launch(self.record)

    def click(self, action):
        if not action or self.stopping:
            return
        if action == "log":
            self.open_log()
            return
        if action == "exit":
            self.close()
            return
        if action in ("observe", "pick", "empty"):
            if not self.real:
                return
            before = self.pending
            self.dialog = Consent(self, action, self.plan)
            accepted = self.dialog.exec_() == QDialog.Accepted
            self.dialog.deleteLater()
            self.dialog = None
            if not accepted or before is not self.pending or self.stopping:
                return
        if action == "observe":
            if self.stage != "idle":
                return
            self.stage_at("observe")
            self.task("连接工作站", "正在加载模型并核对工位配置。请勿进入运动区域。")
            self.set_state("正在准备")
            self.note("已确认进入观察位。")
            self.launch()
            return
        self.submit(action)

    def submit(self, action):
        if self.stopping or action not in self.pending.get("actions", ()):
            return
        if action == "plan" and not all(self.racks.pair()):
            return
        prompt, self.pending = self.pending, {}
        self.clock.stop()
        pair = prompt["pair"] or self.racks.pair()
        self.worker.answer(prompt["ticket"], action, pair)
        if action == "finish":
            self.worker.closeWriteChannel()
            self.set_stop(False)
        busy = {
            "plan": "检查路径",
            "refresh": "重新取景",
            "empty": "空爪高位核对",
            "pick": "抓取并持管回程",
            "place_auto": "已授权本单自动放置，复核通过后自动浅插、松爪和按压",
            "held": "持管复核已确认",
            "replay": "回放纠偏结果",
            "edit": "切换孔位",
            "finish": "结束会话",
        }[action]
        self.set_state("处理中")
        self.stage_at(action)
        self.task(busy, "等待工作进程返回。" if not self.real else "请留意工作站状态。")
        self.note(busy + ("  ·  " + " → ".join(pair) if all(pair) else ""))

    def selection(self):
        self.photos.annotate(self.racks.pair())
        if self.pending.get("stage") != "select":
            return
        a, b = self.racks.pair()
        title = "核对选孔" if a and b else "选择孔位"
        if a and b:
            detail = f"{a} 有管，{b} 为空。检查路径只计算可达性和名义高度，不会移动机械臂。"
        elif a:
            detail = f"已选 {a}。请在 B 架选择一个空孔。"
        elif b:
            detail = f"已选 {b}。请在 A 架选择一支试管。"
        else:
            detail = "点选 A 架红色试管和 B 架空孔。"
            if self.real:
                detail += "若架体或库存变化，请重新取景。"
            elif self.observation["record_pair"]:
                detail += "原记录为 " + " → ".join(self.observation["record_pair"]) + "。"
        self.task(title, detail, "plan", "refresh" if self.real else "")
        self.main.setEnabled(bool(a and b))

    def invalid(self, message):
        self.help.setText(message)
        self.help.setToolTip(message)
        self.note(message)

    def tick(self):
        left = ceil(self.pending["deadline"] - monotonic())
        self.heading.setText(f"请复核提离  ·  剩余 {max(0, left)} 秒")
        self.main.setEnabled(left > 0)

    def display_prompt(self, event):
        self.pending = event
        stage = event["stage"]
        self.stage_at(stage)
        if stage == "select":
            self.plan = {}
            self.racks.update_choice()
            self.set_state("等待选孔")
            self.selection()
            if self.failure:
                self.task(
                    "路径预检未通过",
                    self.failure,
                    "plan",
                    "refresh" if self.real else "",
                    warn=True,
                )
                self.failure = ""
            return
        if stage == "planned":
            repeated = bool(self.plan)
            self.plan = plan = event["plan"]
            self.racks.update_choice(plan)
            self.set_state("静态预检通过")
            if repeated and self.replay is not None:
                a, b = self.replay["counts"]
                self.task(
                    "存档回放完成",
                    f"抓取 {a} 帧，放置 {b} 帧。未执行阶段不评估。逐帧数据见运行记录。",
                    "replay",
                )
                return
            self.note(
                f"名义路径已核对  ·  抓取 {plan['grip']:g} / 松爪 {plan['release']:g} / 按压 {plan['press']:g} mm"
            )
            self.journal.write(f"基座 XY (mm) {plan['base_xy_mm']}    转腕 {plan['yaw']}°")
            if "turned_bias_mm" in plan:
                self.journal.write(
                    f"P8 转腕高位预定位 · 原孔 XY {plan['place_grid_xy_mm']}，"
                    f"基座偏移 {plan['turned_bias_mm']} mm，仍需高位实拍复核"
                )
            self.note(
                f"放置高位复核 Z {plan['high']:g} mm，末段参考 {plan['align']:g} mm，"
                f"名义指令 {plan['place_goal']:.3f} mm"
            )
            if plan["yaw"][0] == 0:
                self.journal.write(
                    f"直腕抓取 · 保留点位与双帧复核，必要时原位复拍两组 · 名义下降目标 Z {plan['descent_z']:.3f} mm"
                )
            else:
                self.journal.write("旋转腕姿 · 使用原版 V10.2 抓取")
            if self.real:
                self.task(
                    "静态预检通过",
                    "采用历史标定，实物高度待核。建议先做空爪高位核对，再重新选孔抓取。",
                    "empty",
                    "pick",
                )
            elif "replay" in event["actions"]:
                self.task(
                    "静态预检通过",
                    "与存档孔位一致，可逐帧查看模型输出。记录中没有执行的阶段不计失败。",
                    "replay",
                )
            else:
                self.task("静态预检通过", "未找到对应的抓放决策帧，仅展示静态路径结果。", "edit")
            return
        self.set_state("等待现场确认")
        if stage == "review":
            self.photos.tabs.button(1).setChecked(True)
            self.photos.new(event["before"], "提离前  ·  对照帧", "提离前抓取位置")
            self.photos.new(event, "提离后  ·  侧面复核", "请与提离前照片及实物对照")
            self.task(
                "请复核提离",
                "侧面相机未确认持管。请核实实物，存疑请停止，超时将中止本单。",
                "held",
                warn=True,
            )
            self.tick()
            self.clock.start(200)
        elif stage == "loaded":
            a, b = event["pair"]
            self.racks.details.setText(f"本单 {a} → {b}  ·  确认后自动放置，低位不再等待点击。")
            self.photos.new(
                event, f"持管回到观察位 3  ·  法兰 Z {event['z']:.2f} mm", "当前暂停点拍摄，非连续视频"
            )
            self.task(
                "持管回程完成 · 确认整段放置",
                f"核实 {a} 持稳、{b} 为空、路径净空。纠偏停稳复核后自动浅插、松爪和按压，不再询问。低力复核通过会续插一次。",
                "place_auto",
            )
        self.note(self.heading.text())

    def survey(self, event):
        self.observation = event
        after = event["kind"] == "result"
        self.racks.inventory(event, preserve=after)
        if self.real and not after:
            self.journal.location(event["folder"])
        when = event["when"]
        if not self.real and len(when) == 15 and when[8] == "_":
            when = f"{when[:4]}-{when[4:6]}-{when[6:8]}  {when[9:11]}:{when[11:13]}:{when[13:]}"
        title = "回程复查" if after else "观察位 3" if self.real else "历史快照"
        self.photos.new(event, f"{title}  ·  {when}", event["folder"], self.racks.pair())
        self.note(f"{title}  ·  已获取双架图像，点击“双图”可放大核对。")
        if after:
            self.result = event["result"]
            labels = {True: "有管", False: "空孔", None: "未知"}
            actual = "    /    ".join(
                f"{name}  {labels[event['inventory'][name[0]][name[1:]]]}"
                for name in self.racks.pair()
            )
            self.racks.details.setText("回程识别    " + actual)
            self.racks.details.setToolTip("回程识别    " + actual)
            self.journal.write(f"回程库存比对 {self.result}")
            self.task("正在结束会话", "正在保存回程盘点和动作记录。")

    def show_capture(self, pair, *, replay):
        if not pair:
            return
        prefix = "存档复算" if replay else "双帧复核"
        if not pair["confirmed"]:
            self.note(f"{prefix} · 两次低位未同时匹配同一持管样本")
            return
        for m in pair["matches"]:
            (a, b), (c, d) = m["left_right_mm"]
            self.note(f"{prefix} · 同一样本 {m['reference']}")
            self.note(f"两帧左右指图像差折算 (mm) · {a:.6f} / {b:.6f} 和 {c:.6f} / {d:.6f}")
        self.note("双帧条件通过 · 本次回放未发指令" if replay else "双帧条件通过 · 等待工位闭爪检查")

    def show_still_review(self, result, *, replay):
        prefix = "存档原位复拍" if replay else "原位复拍"
        n = len(result["labels"])
        if result["confirmed"]:
            if result.get("method") == "same_plane_d415":
                old = result["prior_closest"]["worst_mm"]
                self.note(f"{prefix} · 旧投影 {old:.3f} mm · 改用同平面双指复核，参考为 D415 确认提离的记录")
            self.note(f"{prefix} · 2/2 组通过同一持管样本")
            self.show_capture(result, replay=replay)
            return
        reason = {
            "missing_pair": "缺少两组独立复拍，不能确认闭爪",
            "missing_stop": "缺少复拍后的停稳反馈",
            "reused_exposure": "检测到重复画面",
            "height_or_z": "高度或模型 Z 未通过",
            "finger_edges": "双指边缘不完整",
            "no_shared_reference": "两组双指未同时匹配同一持管样本",
        }[result["reason"]]
        self.note(f"{prefix} · {n}/2 组 · {reason}")
        if result.get("reference_disagreement"):
            self.note("旧投影已有单组匹配，两组未指向同一参照，不混用两种判法。")
        if local := result.get("same_plane_closest"):
            self.note(f"同平面双指复核未通过 · {local['reference']} · 最大差 {local['worst_mm']:.6f} mm")
        if near := result.get("closest"):
            finger = "左指" if near["side"] == "left" else "右指"
            (a, b), (c, d) = near["left_right_mm"]
            self.note(f"旧投影同一参照中最接近的是 {near['reference']} · 仅供排查")
            self.note(f"两组左右指图像差折算 (mm) · {a:.6f} / {b:.6f} 和 {c:.6f} / {d:.6f}")
            self.note(
                f"第 {int(near['frame'][-2:])} 组{finger}偏差最大 · {near['worst_mm']:.6f} mm"
                f" · 比 0.154 mm 多 {near['worst_mm'] - .154:.4g} mm"
            )

    def replay_report(self, event):
        self.replay = event
        a, b = event["counts"]
        self.note(f"存档回放  ·  抓取 {a} 帧，放置 {b} 帧。")
        self.journal.write("纠偏量（mm）               X          Y          Z       法兰 Z")
        self.journal.write("下列为动作限幅前的估计值。确认结果只适用于存档帧。")
        for row in event["rows"]:
            xs = "".join(f"{v:11.4f}" for v in (*row["raw"], row["height"]))
            self.journal.write(f"{row['label']:<17} {xs}")
            if row.get("place"):
                self.journal.write(
                    f"  目标孔 · 匹配 {row['place']['inliers']}，水平 {row['control_norm']:.3f} mm"
                )
            if row["confirm"] is not None:
                verdict = "通过" if row["confirm"] else "未通过"
                self.journal.write(
                    f"  水平量 · 网络 {row['network_norm']:.3f}，采用 {row['control_norm']:.3f}，"
                    f"本帧确认{verdict}"
                )
        first = event.get("first_review")
        if first:
            self.journal.write(
                f"P17 首次停稳 · 固定像素 {first['fixed_mm']:.3f} mm，"
                f"高度校正 {first['calibrated_mm']:.3f} mm，原位新图 {first['fresh_count']}/2 组"
            )
            if not first["recorded"]:
                self.journal.write("该姿态缺少原位复拍，不能推定抓取。后续帧只属于历史路径。")
        corrected = event.get("correction_review")
        if corrected:
            self.journal.write(
                f"P17 末段微调复检 · 固定参考 {corrected['fixed_mm']:.6f} mm，"
                f"高度校正 {corrected['calibrated_mm']:.6f} mm，原位新图 {corrected['fresh_count']}/2 组"
            )
            if not corrected["recorded"]:
                self.journal.write("缺少微调后原位复拍，不能推定抓取。微调前后两帧不能代替复拍。")
        if event.get("paired_capture"):
            self.show_capture(event["paired_capture"], replay=True)
        if event.get("still_review"):
            self.show_still_review(event["still_review"], replay=True)
        if event.get("uncommitted_images"):
            self.journal.write("仅保存图像，未形成有效决策  ·  " + "、".join(event["uncommitted_images"]))
            self.journal.write("原记录  ·  " + (event["source_error"] or "没有对应决策"))
        elif (event.get("source_error") or "").endswith("close_not_confirmed"):
            self.journal.write("原记录  ·  " + event["source_error"] + "，未通过闭爪确认。")
            if (event.get("still_review") or {}).get("method") == "same_plane_d415":
                self.journal.write("P17 复算通过视觉复核，现场仍需完成闭爪前检查。原单未闭爪。")
        elif event.get("alignment_wait_stop"):
            self.journal.write("原单放置视觉已通过，人工确认前静止复核中止。未浅插、未松爪、未按压。")
            self.journal.write("原记录  ·  " + event["source_error"])
        elif (event.get("source_error") or "").endswith("insert_not_confirmed"):
            self.journal.write("原单放置末段未通过，未浅插、未松爪、未按压。")
            self.journal.write("归档旧图不能验证改变下降轨迹后的位置。")
        elif (event.get("source_error") or "").startswith("ValueError: Outside destination axis:"):
            self.journal.write("原记录  ·  " + event["source_error"])
            io = event["source_io"]
            if io.get("loaded_obs3") and not io["release_attempted"]:
                self.journal.write("原单已持管回观察位，未请求松爪。")
        if (auto := event.get("auto_place", {})).get("authorized"):
            if review := auto["recheck"]:
                self.journal.write(
                    f"原单停稳复核 · {review['slot']} 水平 {review['xy_mm']:.3f} mm，"
                    f"浅插目标差 {review['axis_error_mm']:.3f} mm，"
                    + ("通过。执行结果另见原单。" if review["accepted"] else "未通过。")
                )
            else:
                self.journal.write("原单已授权自动放置，未记录到停稳复核结果。")
        for axis in event.get("high_views", []):
            self.journal.write(
                f"原单高位复测 {axis['label']} · 停稳残差 {axis['error_mm']:.3f} / 0.340 mm"
            )
        if event.get("stopped_high"):
            self.journal.write("原单停止在高位。未浅插，未触发低力复核，未续插、松爪或按压。")
        dip = event.get("insertion")
        if dip:
            self.journal.write(
                f"原单浅插第 {dip['index']} 次检查 · 夹持反馈 {-dip['force_n']:.3f} N，"
                f"原下限 {dip['floor_n']:.3f} N，开度反馈 {1000*dip['width_m']:.2f} mm，"
                f"法兰 Z {1000*dip['flange_z_m']:.3f} mm。"
            )
            self.journal.write(
                f"停稳新反馈 {dip['new_samples']}/{dip['required']} · "
                + (dip["review_state"] or "原单缺少停后复核，无法确认恢复。")
            )
            if not event["source_io"]["release_attempted"]:
                self.journal.write("原单未请求松爪，未按压。")
        if event.get("legacy_place"):
            self.journal.write("放置帧来自旧路径，保留原采图高度。P4 高位复核不通过时不会继续下探。")
        self.journal.write("以上为历史帧逐张复算。本次回放未发出闭爪指令或其他设备命令。")
        self.open_log()

    def receive(self, event):
        kind = event["kind"]
        if kind in ("session", "order"):
            self.journal.location(event["path"])
        elif kind == "failed":
            self.failure = event["message"]
            self.note(self.failure)
        elif kind == "finished":
            self.finished = True
        elif self.stopping:
            return
        elif kind in ("observation", "result"):
            self.survey(event)
        elif kind == "prompt":
            self.display_prompt(event)
        elif kind == "progress":
            self.stage_at(event["stage"])
            self.set_state("执行中")
            self.task("正在执行", event["message"])
            self.note(event["message"])
        elif kind == "rejected":
            self.failure = event["message"]
            self.note(self.failure)
        elif kind == "replay":
            self.replay_report(event)
        elif kind == "place_recheck":
            self.stage_at("align")
            self.racks.details.setText(f"{event['slot']} · 停稳图已复核。请勿进入运动范围。")
            ok = event["accepted"]
            note = (
                f"{event['slot']} 停稳复核 · 水平 {event['xy']:.3f} mm，"
                f"浅插目标差 {event['axis']:.3f} mm，模型 Z {event['z']:+.3f} mm，"
                f"相对高度 {event['height']:.3f} mm"
            )
            self.photos.new(event, f"{event['slot']} 末段纠偏后", "停稳后双路实拍 · 非连续视频")
            self.task("复核通过 · 自动放置" if ok else "复核未通过 · 停止放置",
                      note, warn=not ok)
            self.note(note + (" · 复核通过" if ok else " · 未通过，未浅插"))
        elif kind == "insert_still":
            self.insertion_interrupted = True
            self.stage_at("insert")
            self.photos.tabs.button(1).setChecked(True)
            self.photos.new(event, f"保持后  ·  法兰 Z {event['z']:.2f} mm",
                            "停稳后双路实拍。可切换到对准时的照片作对照。")
            self.set_state("保持中 · 自动复核")
            self.task("正在原位复核", "复核通过会自动竖直续插一次。请远离运动区域，异常请立即停止。", warn=True)
            self.note(f"浅插暂停 · 停稳法兰 Z {event['z']:.3f} mm，开度反馈 {event['width']:.2f} mm")
        elif kind == "insert_feedback":
            self.note(f"原位夹持复核 · 最低 {event['min_n']:.3f} N，"
                      f"中位 {event['median_n']:.3f} N，开度反馈 {1000*event['width_m']:.2f} mm")
        elif kind == "decision":
            title = (
                "放置" if event["part"] else "抓取"
            ) + f"  K{event['k']}  ·  法兰 Z {event['z']:.2f} mm"
            text = "采用 XYZ (mm)   " + "   ".join(f"{v:+.3f}" for v in event["raw"])
            if event.get("placement"):
                place = event["placement"]
                dx, dy = place["base_mm"]
                self.note(
                    f"{place['slot']} 近景 · {place['inliers']} 个管口匹配，"
                    f"基座 ΔXY ({dx:+.3f}, {dy:+.3f}) mm"
                )
            if event["k"] == 1 and event["aim"] is not None:
                u, v = event["aim"]["observed"]
                a, b = event["aim"]["target"]
                self.note(
                    f"抓取中间取景 · 管口 ({u:.2f}, {v:.2f})，下降参考 ({a:.2f}, {b:.2f}) px"
                )
            if event["k"] == 2:
                self.note(
                    f"水平量 (mm) · 网络 {event['network_norm']:.3f}，采用 {event['control_norm']:.3f}"
                )
                if not event["part"]:
                    if event["aim"] is not None:
                        u, v = event["aim"]["observed"]
                        a, b = event["aim"]["target"]
                        self.note(
                            f"抓取末段 · 管口 ({u:.2f}, {v:.2f})，闭爪前参考 ({a:.2f}, {b:.2f}) px"
                        )
                    self.note(
                        f"闭爪前核对 (mm) · 水平 {event['control_norm']:.3f} / 0.154，"
                        f"|模型 Z| {abs(event['raw'][2]):.3f} / 0.300"
                    )
                    self.note(
                        f"推理后法兰 Z {event['checked_z']:.3f} mm，"
                        f"相对抓取面 {event['checked_height']:+.3f} mm，允许 ±0.320 mm"
                    )
            if event.get("paired_capture"):
                self.show_capture(event["paired_capture"], replay=False)
            if event["part"] and event["k"] == 2:
                self.note(
                    f"放置末段核对 · 水平 {event['control_norm']:.3f} / 0.340 mm，"
                    f"|模型 Z| {abs(event['raw'][2]):.3f} / 0.400 mm，"
                    f"相对高度 {event['checked_height']:.3f} mm (29.95–31.25)"
                )
            self.photos.new(event, title, text)
            self.note(title + "   " + text)
        elif kind == "still_frame":
            title = f"原位复拍 {int(event['label'][-2:])}/2"
            best = event["best"]
            tip = "双指不可见"
            if best is not None:
                tip = f"旧投影 {best:.6f} mm"
                if event.get("same_plane") is not None:
                    tip += f" · 同平面候选 {event['same_plane']:.6f} mm"
                tip += " · 须两组匹配同一样本"
            text = f"相对高度 {event['height']:+.3f} mm，模型 Z {event['model_z']:+.3f} mm，{tip}"
            self.photos.new(event, title, text)
            self.note(f"{title} · {text}")
        elif kind == "still_review":
            self.show_still_review(event["result"], replay=False)
        elif kind == "place_down":
            self.note(
                f"放置竖直下降 · 指令 Z {event['goal']:.3f} mm，停稳 {event['stopped']:.3f} mm"
            )
        elif kind == "place_axis":
            line = (
                f"{event['slot']} 高位第 {event['attempt']} 轮 · {event['matches']} 个管口，"
                f"停稳残差 {event['error']:.3f} mm，放行线 0.340 mm，额外纠偏剩 {event['remaining']} 次"
            )
            self.photos.new(event, f"高位复测 · 第 {event['attempt']} 轮", line)
            self.task("高位对孔复测", line)
            self.note(line)
        elif kind == "place_ok":
            phase = "允许竖直下降至末段复核面" if event["k"] == 1 else "前往高位复核面"
            line = (
                f"{event['slot']} 高位 K{event['k']} · 残差 {event['error_mm']:.3f} mm，"
                f"法兰 {event['stopped_z_m']*1000:.2f} mm，{phase}"
            )
            self.task("高位复核通过", line)
            self.note(line)
        elif kind == "approach":
            dx, dy = event["base_xy_mm"]
            self.note(f"下降前水平指令 · 基座 X {dx:+.3f} mm，Y {dy:+.3f} mm")
        elif kind == "descent":
            self.note(
                f"抓取下降 · 目标 Z {event['target']:.3f} mm，停稳 {event['stopped']:.3f} mm，"
                f"差值 {event['stopped'] - event['target']:+.3f} mm"
            )
        elif kind == "pair_response":
            target = " / ".join(f"{v:+.3f}" for v in event["target"])
            feedback = " / ".join(f"{v:+.3f}" for v in event["feedback"])
            self.note(f"第 {event['k']} 段 J1 / J6 (mrad)  指令 {target}，反馈 {feedback}")
        elif kind == "high":
            name = "源孔" if event["label"] == "source_high" else "目标孔"
            title = name + "上方  ·  法兰 Z " + f"{event['z']:.2f} mm"
            self.photos.new(event, title, "空爪高位照片，未进行下探")
            self.note(title)
        elif kind == "empty_done":
            self.note("空爪已返回，核对“双图”历史快照后请重新选孔。")
        elif kind == "jaw":
            self.insertion_interrupted = False
            self.note(
                ("已请求抓取闭爪" if event["phase"] == "clamp" else "已请求松爪")
                + f"  ·  控制开度 {event['width']:g} mm"
            )

    def interrupt(self):
        if self.stopping or self.stage == "finish" or self.worker.state() == QProcess.NotRunning:
            return
        if "finish" in self.pending.get("actions", ()):
            self.submit("finish")
            return
        self.pending = {}
        self.stopping = True
        self.clock.stop()
        self.set_stop(False)
        self.set_state("停止请求已发出")
        self.task(
            "等待进程结束",
            "请留意实物状态。存在危险时请立即使用现场硬件急停。"
            if self.real
            else "正在结束存档读取。",
            warn=True,
        )
        self.note("已请求停止，正在等待进程退出。")
        if self.worker.state() == QProcess.Starting:
            self.worker.started.connect(self.worker.terminate)
        else:
            self.worker.terminate()

    def complete(self, ok):
        self.pending = {}
        self.clock.stop()
        self.set_stop(False)
        self.stage_at("done")
        if self.dialog:
            self.dialog.reject()
        if self.stopping or not ok or not self.finished:
            self.steps.failed = True
            self.steps.update()
            title = "任务已中止" if self.stopping else "工作进程异常结束"
            desc = self.failure or "请查看运行记录。"
            if self.real:
                if not self.stopping and self.failure.startswith("StationaryMotion · "):
                    title = "静止复核未通过"
                    detail = self.failure.removeprefix("StationaryMotion · ").removeprefix(
                        "Motion during stationary check: "
                    )
                    desc = "已停止当前流程。" + detail.replace("position ", "位置变化 ", 1)
                elif not self.stopping and "未取得连续停稳反馈" in self.failure:
                    title = "放置微调未停稳"
                    desc = "未取得停稳后的新图，未浅插、未松爪、未按压。"
                elif not self.stopping and "放置停稳复核未通过" in self.failure:
                    title = "放置停稳复核未通过"
                    desc = "没有执行浅插、松爪或按压。请查看停稳复核图和测量值。"
                elif not self.stopping and (self.insertion_interrupted or "浅插" in self.failure):
                    title = "浅插已中止"
                elif not self.stopping and self.failure == "ValueError · close_not_confirmed":
                    title = "抓取对准未通过"
                    desc = "未发出抓取闭爪指令。请查原位复拍、双帧复核、模型 Z 和法兰高度。"
                elif not self.stopping and self.failure == "ValueError · insert_not_confirmed":
                    title = "放置末段未通过"
                    desc = "未浅插、未松爪、未按压。请查末段水平量、模型 Z 与相对高度。"
                elif not self.stopping and self.failure.startswith("ValueError · Outside destination axis: "):
                    title = "放置轴线偏移超限"
                    desc = self.failure.removeprefix("ValueError · Outside destination axis: ")
                elif not self.stopping and "高位未对准" in self.failure:
                    title = "高位未对准，禁止下降"
                    desc = self.failure.split(" · ")[-1] + "。未开始浅插。"
                desc = "请现场核实停机与夹持状态，按现场规程接管。" + desc
            self.set_state(title)
            self.task(title, desc, "log", warn=True)
            self.note(title + "  ·  " + desc)
        elif self.result:
            match = self.result["pair_matches"]
            rest = self.result["other_changes"]
            title = "两孔状态符合预期" if match else "两孔状态未确认"
            more = "另有变化 " + ", ".join(rest) + "。" if rest else ""
            self.set_state("会话结束")
            self.task(
                title,
                more + "库存无法确认最终落座，请现场检查试管是否到底、直立且稳定。",
                "log",
                warn=not match or bool(rest),
            )
            self.note(title + "  ·  " + more + "需核实落座。")
        else:
            self.set_state("会话结束")
            self.task("会话已结束", "本次会话没有执行抓放。", "exit")
            self.note("工作进程已退出。")
        if self.closing:
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        if self.worker.state() != QProcess.NotRunning:
            event.ignore()
            if not self.closing:
                self.closing = True
                self.interrupt()
            return
        self.journal.close()
        self.photos.gallery.close()
        event.accept()
