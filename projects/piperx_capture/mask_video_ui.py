"""Record unmasked reference footage or edit the three positions on saved frames."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QSlider

from .calibration_ui import Calibration
from .mask import Mask
from .mask_video import ClipWriter
from .signals import TOP
from .widgets import Console, button, label, prop, row


class ClipWindow(Console):
    def __init__(self, rig, config, folder):
        super().__init__(rig, "录制遮罩视频", ["D455  ·  未遮罩原画面"])
        self.config, self.folder = config, folder
        Mask(config, rig.optics[TOP])
        self.clip = self.saved = None
        self.count = label("等待开始", "caption")
        self.toggle = self.bind("r", "开始录像")
        self.tools.addLayout(row(self.count, None, self.toggle))
        self.timer.setInterval(90)  # X11 refresh does not gate the camera writer.
        self.exit.setText("关闭")

    def update_view(self):
        frames, _, self.waiting = self.rig.snapshot()
        top = frames.get(TOP)
        if top is not None:
            self.panes[0].show_frame(top.rgb)
        active = self.clip is not None
        if active and self.clip.error:
            raise self.clip.error
        self.toggle.setEnabled(active or not self.waiting)
        self.toggle.setText("停止并保存" if active else "开始录像")
        prop(self.toggle, "accent", "stop" if active else "yes")
        self.detail[0].setText("原图 640 × 480   ·   无音频")
        self.feedback("保持平时的握姿。从画面左侧到中间、右侧各停留约 2 秒，再走一遍常用轨迹。")
        if active:
            rows = self.clip.rows
            self.status_text("录像中" if not self.waiting else "录像中 · 等待反馈", "bad" if not self.waiting else "wait")
            if rows:
                duration = (rows[-1]["stamp_ns"] - rows[0]["stamp_ns"])*1.e-9
                self.count.setText(f"{duration:.1f} 秒    ·    {len(rows)} 帧    ·    跳过 {self.clip.skipped} 帧")

    def act(self, key):
        if self.clip is None:
            clip = ClipWriter(self.folder, self.config, self.rig.optics[TOP])
            try:
                self.rig.attach_clip(clip)
            except BaseException:
                clip.close()
                raise
            self.clip = clip
            self.note = ""
            self.exit.setText("停止并退出")
            self.count.setText("正在接收首帧…")
        else:
            self.stop_recording()

    def stop_recording(self):
        self.timer.stop()
        self.toggle.setEnabled(False)
        self.status_text("正在保存", "neutral")
        self.status.repaint()
        self.rig.detach_clip()
        clip, self.clip = self.clip, None
        try:
            self.saved = clip.finish()
            print("遮罩视频已保存", self.saved, flush=True)
            self.accept()
        except Exception as exc:
            self.fail(exc)

    def reject(self):
        if self.clip is not None:
            self.stop_recording()
        else:
            super().reject()


class ClipReview(Calibration):
    def __init__(self, replay, output):
        super().__init__(replay, output, replay.config)
        self.setWindowTitle("PiPER-X  ·  遮罩视频复核")
        self.heading.setText("遮罩视频复核")
        self.titles[0].setText("录像  ·  手掌 / 小臂")
        self.playing = False
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, len(replay.rows)-1)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.seek)
        self.slider.setTracking(True)
        self.counter = label("", "caption")
        self.play = button("慢放", self.toggle_video)
        self.navigation = [self.play,
                           button("上帧", lambda: self.jump(self.rig.index-1)),
                           button("下帧", lambda: self.jump(self.rig.index+1))]
        prefix = "标注" if replay.annotated else "候选"
        for pos, i in zip(("左", "中", "右"), replay.suggestions):
            self.navigation.append(button(f"{prefix}{pos}位", lambda checked, k=i: self.jump(k)))
        self.tools.insertLayout(0, row(*self.navigation, None, self.counter))
        self.tools.insertWidget(1, self.slider)
        self.adjust = button("展开微调", self.toggle_editor)
        self.tools.insertLayout(2, row(self.adjust, None, self.actions["s"]))
        self.stack.hide()
        self.timer.timeout.disconnect(self.refresh)
        self.timer.timeout.connect(self.advance)
        self.timer.setInterval(80)

    def toggle_editor(self):
        self.pause()
        self.stack.setVisible(self.stack.isHidden())
        self.adjust.setText("展开微调" if self.stack.isHidden() else "收起微调")
        self.refresh()

    def keyPressEvent(self, event):
        if self.stack.isHidden() and event.key() not in (Qt.Key_Q, Qt.Key_Escape, Qt.Key_S):
            return
        super().keyPressEvent(event)

    def pause(self):
        self.playing = False
        self.timer.stop()
        self.play.setText("慢放")

    def advance(self):
        if not self.playing or self.rig.index == len(self.rig.rows)-1:
            self.pause()
        else:
            self.slider.setValue(self.rig.index+1)

    def toggle_video(self):
        if self.playing:
            self.pause()
        else:
            if self.rig.index == len(self.rig.rows)-1:
                self.jump(0)
            self.playing = True
            self.timer.start()
            self.play.setText("暂停")

    def jump(self, i):
        self.pause()
        self.slider.setValue(i)

    def seek(self, i):
        if self.editor.slot is None:
            self.rig.index = i
            self.refresh()

    def act_editor(self, key):
        self.pause()
        super().act_editor(key)

    def update_view(self):
        r = self.rig
        super().update_view()
        editing = self.editor.slot is not None
        simple = self.stack.isHidden()
        pending = simple and not r.annotated and not self.editor.dirty
        self.panes[1].parentWidget().setVisible(not pending)
        self.titles[0].setText("D455  ·  录像原图" if simple else "录像  ·  手掌 / 小臂")
        if simple:
            self.panes[0].show_frame(self.frames[TOP].rgb)
            self.detail[0].setText(f"腕部 X  {r.rows[r.index]['wrist_x_px']:.0f} px")
        if pending:
            self.actions["s"].setEnabled(False)
            self.feedback("本段录像还没有标注。请告诉助手「遮罩视频已录好」，标注完成后重新打开本段录像。")
        self.adjust.setEnabled(not editing)
        for item in [*self.navigation, self.slider]:
            item.setEnabled(not editing)
        self.counter.setText(f"帧  {r.index+1} / {len(r.rows)}")
        if not pending and not editing and not self.note and not self.editor.problem:
            self.detail[0].setText(self.detail[0].text().replace("实时", "录像"))
            if self.editor.ready:
                self.feedback("慢放检查手掌和小臂是否遮全，确认夹指和目标可见后，点「保存并退出」另存新配置。")
            elif not r.suggestions:
                self.feedback("录像中的腕部横向跨度不足，请扩大左、中、右三处的间距后重新录像。")
            else:
                self.feedback("候选按钮只定位画面。可交给助手标注，也可以停在相应位置后点击定格自行调整。")
        status = "离线  ·  已载入标注" if r.annotated else "离线  ·  视频复核"
        if self.editor.mask.preserve_robot:
            status += "  ·  保留臂身和夹爪"
        self.status_text(status, "ok")
