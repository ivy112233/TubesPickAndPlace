"""Three-camera recording with an explicit operator decision for each take."""
from concurrent.futures import ThreadPoolExecutor

from PyQt5.QtWidgets import QCheckBox, QComboBox

from .episode import DEFAULT_JPEG_QUALITY, Take, export, next_path
from .mask import SPLIT, masked
from .signals import GRIP, SIDE, TOP, WRIST
from .widgets import Console, label, prop, row

OUTCOMES = {"s": "success", "f": "failure", "i": "interrupted"}


def finish_take(take, outcome, session, export_now=True):
    raw = take.finish(outcome)
    print(outcome, raw, flush=True)
    size = raw.stat().st_size / 1e6
    if outcome == "success" and export_now:
        output = export(raw, next_path(session, "training"))
        print(output, flush=True)
        train = output.stat().st_size / 1e6
        return (f"已导出 training/{output.name}　原片 {size:.1f} MB　"
                f"训练文件 {train:.1f} MB　合计 {size+train:.1f} MB")
    status = {"success": "成功，待导出", "failure": "失败", "interrupted": "中断"}[outcome]
    return f"{status}　原片 {size:.1f} MB　raw/{raw.parent.name}/raw.h5"


class Recording(Console):
    def __init__(self, rig, config, session):
        super().__init__(rig, "示教采集", ["侧面  ·  D415", "腕部  ·  D435i",
                                      "顶部  ·  D455", "顶部  ·  训练遮罩"])
        self.config, self.session = config, session
        self.detail[3].setText("三位置分段" if config.get("mask_method") == SPLIT else "旧版四边形")
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.job = self.pending = None
        self.summary = label("", "caption")
        self.start = self.bind("r", "开始录制")
        self.tools.addLayout(row(self.summary, None, self.start, self.bind("s", "成功并导出"),
                                 self.bind("f", "标记失败"), self.bind("i", "标记中断")))
        self.quality = QComboBox()
        self.quality.addItem(f"均衡 · JPEG {DEFAULT_JPEG_QUALITY}", DEFAULT_JPEG_QUALITY)
        self.quality.addItem("省空间 · JPEG 80", 80)
        self.quality.addItem("无损 · LZF", None)
        self.quality.setToolTip("仅影响三路原片画质，分辨率和帧率不变。训练图像由原片生成。")
        self.immediate = QCheckBox("成功后立即导出训练文件")
        self.immediate.setChecked(True)
        self.immediate.setToolTip("取消勾选后只保留原片和成功标记，之后可用 export-session 批量导出。")
        self.immediate.toggled.connect(self.export_changed)
        self.tools.insertLayout(0, row(label("原片画质", "caption"), self.quality,
                                       self.immediate, None, label("640 × 480　30 Hz", "muted")))
        self.controls.setToolTip(str(session))

    def export_changed(self, enabled):
        self.actions["s"].setText("成功并导出" if enabled else "标记成功")

    def update_view(self):
        if self.job is not None:
            if not self.job.done():
                return
            job, self.job = self.job, None
            self.message(job.result())
            self.exit.setEnabled(True)
        if self.pending is not None:
            return
        self.frames, latest, self.waiting = self.rig.snapshot()
        for pane, key in zip(self.panes, (SIDE, WRIST, TOP)):
            if key in self.frames:
                pane.show_frame(self.frames[key].rgb)
        top = self.frames.get(TOP)
        if top is not None and top.stencil is not None:
            self.panes[3].show_frame(masked(top.rgb, top.stencil))
        take = self.rig.take
        self.quality.setEnabled(take is None)
        self.immediate.setEnabled(take is None)
        self.start.setEnabled(not self.waiting)
        self.start.setText("结束录制" if take else "开始录制")
        prop(self.start, "accent", "stop" if take else "yes")
        for key in OUTCOMES:
            self.actions[key].setEnabled(False)
        gap = "等待夹爪反馈"
        if not self.waiting:
            width, status, _, force = latest[GRIP].values
            enabled = "使能" if status & 0x40 else "失能"
            gap = f"开度 {width*1000:.2f} mm　力反馈 {force:+.3f} N　{enabled}"
        self.summary.setText(gap)
        self.feedback("检查三个机位和顶视遮罩，确认画面正常后开始录制。")
        if take:
            self.status_text("正在录制", "bad")
            self.summary.setText(f"顶视 {len(take.times[TOP])} 帧　{gap}")

    def make_take(self, *, p5_trial=None, handover=None):
        return Take(next_path(self.session, "raw"), self.config, jpeg_quality=self.quality.currentData(),
                    reserve_training=self.immediate.isChecked(), p5_trial=p5_trial, handover=handover)

    def act(self, key):
        if key == "r" and not self.rig.take:
            take = self.make_take()
            try:
                self.rig.attach(take)
            except BaseException:
                take.finish("interrupted")
                raise
            self.message("正在记录三路原图和机械臂反馈。示范结束并停稳后，点击「结束录制」。")
        elif key == "r":
            self.pending = self.rig.detach()
            if self.rig.error:
                self.fail(self.rig.error)
                return
            self.summary.setText(f"本段顶视共  {len(self.pending.times[TOP])}  帧")
            self.status_text("等待标记", "wait")
            mode = "成功后立即导出训练文件。" if self.immediate.isChecked() else "只保存原片，成功片段可稍后导出。"
            self.info.setText("已停录，请选择示范结果。" + mode)
            prop(self.info, "tone", "wait")
            self.start.setEnabled(False)
            for k in OUTCOMES:
                self.actions[k].setEnabled(True)
            prop(self.actions["s"], "accent", "yes")
        elif key in OUTCOMES and self.pending is not None:
            self.job = self.writer.submit(finish_take, self.pending, OUTCOMES[key], self.session,
                                          self.immediate.isChecked())
            self.pending = None
            self.status_text("正在保存", "neutral")
            self.info.setText("正在保存数据，请等待写入完成。")
            prop(self.info, "tone", "neutral")
            for item in self.actions.values():
                item.setEnabled(False)
            self.exit.setEnabled(False)

    def reject(self):
        if self.job is not None:
            return
        if self.rig.take or self.pending is not None:
            if not self.confirm_exit("本段将标记为中断，只保留原始数据。确定退出吗？"):
                return
        super().reject()

    def run(self):
        try:
            return super().run()
        finally:
            self.writer.shutdown(wait=True)
            if self.pending is not None:
                self.pending.finish("interrupted")
            # open_rig finalizes a still-attached take on every exit path.
