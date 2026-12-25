"""Live wrist RGB, calibration-board axes, numbered capture and retakes."""

from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk


class HandeyeApplication:
    """All Tk operations stay on the main thread; hardware stays in the worker."""

    def __init__(self, root, controller):
        self.root, self.controller = root, controller
        self.closing = False
        self.last_preview = None
        self.photo = None
        self.pressed = set()
        self.releases = {}
        self.count = tk.StringVar(value="已采集 0 组 · 建议 20～30 组")
        self.target_status = tk.StringVar(value="正在连接 D435 腕部相机…")
        self.axes_status = tk.StringVar(value="坐标轴：X 红 / Y 绿 / Z 蓝 · 圆点板原点为标注 0 的圆心")
        self.feedback_status = tk.StringVar(value="机械臂反馈：等待连接")
        self.status = tk.StringVar(value="连接后调整视角，停稳，再按空格采集。")
        root.title("Piper V4 · 眼在手上交互采集")
        root.geometry("1040x760")
        root.minsize(940, 720)
        shell = ttk.Frame(root, padding=12)
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="眼在手上标定 · 腕部 D435", font=("Sans", 17, "bold")).pack(anchor="w")
        ttk.Label(shell, text=str(Path(controller.directory).resolve()),
                  wraplength=980).pack(anchor="w", pady=(2, 10))
        content = ttk.Frame(shell)
        content.pack(fill="both", expand=True)
        left = ttk.Frame(content)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, width=640, height=480, background="#141a24", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(320, 240, text="等待腕部相机画面", fill="white", font=("Sans", 16))
        ttk.Label(left, textvariable=self.axes_status, wraplength=680).pack(anchor="w", pady=(6, 0))
        self.target_label = ttk.Label(left, textvariable=self.target_status, wraplength=680)
        self.target_label.pack(anchor="w", pady=(5, 0))
        ttk.Label(left, textvariable=self.feedback_status, wraplength=680).pack(anchor="w", pady=3)
        right = ttk.Frame(content, padding=(14, 0, 0, 0))
        right.pack(side="right", fill="y")
        ttk.Label(right, textvariable=self.count, font=("Sans", 12, "bold")).pack(anchor="w", pady=(0, 8))
        table = ttk.Frame(right)
        table.pack(fill="both", expand=True)
        self.groups = ttk.Treeview(table, columns=("rms",), height=15, selectmode="browse")
        self.groups.heading("#0", text="已采集组")
        self.groups.column("#0", width=105, stretch=False)
        self.groups.heading("rms", text="RMS / px")
        self.groups.column("rms", width=90, stretch=False)
        self.groups.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self.groups.yview)
        scrollbar.pack(side="right", fill="y")
        self.groups.configure(yscrollcommand=scrollbar.set)
        self.capture_button = ttk.Button(right, text="采集新一组  [空格 / S]", command=self.capture)
        self.capture_button.pack(fill="x", pady=(10, 5))
        self.retake_button = ttk.Button(right, text="重采选中组  [R]", command=self.retake)
        self.retake_button.pack(fill="x", pady=5)
        ttk.Label(right, text="默认选中最近一组。\n重采成功后替换，旧版保留。",
                  wraplength=205).pack(anchor="w", pady=6)
        ttk.Button(right, text="结束采集  [Esc / Q]", command=self.close).pack(fill="x", pady=5)
        ttk.Separator(shell).pack(fill="x", pady=(12, 8))
        ttk.Label(shell, textvariable=self.status, wraplength=980).pack(anchor="w")
        ttk.Label(shell, text="采样时请保持静止约 1 秒；程序只读取反馈，不发送运动或使能指令。",
                  foreground="#586174").pack(anchor="w", pady=(6, 0))
        self.capture_button.state(["disabled"])
        self.retake_button.state(["disabled"])
        # Put shortcuts before widget class bindings to avoid a second Space action.
        self.key_tag = f"HandeyeKeys{id(self)}"
        root.bind_class(self.key_tag, "<KeyPress>", self._key_press)
        root.bind_class(self.key_tag, "<KeyRelease>", self._key_release)
        root.bind("<FocusOut>", self._clear_keys)
        self._bind_shortcuts(root)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(30, self.poll)

    def _bind_shortcuts(self, widget):
        widget.bindtags((self.key_tag,) + widget.bindtags())
        for child in widget.winfo_children():
            self._bind_shortcuts(child)

    def _key_press(self, event):
        key = event.keysym.lower()
        actions = {"space": self.capture, "s": self.capture, "r": self.retake,
                   "escape": self.close, "q": self.close}
        if key not in actions:
            return None
        if key in self.releases:
            self.root.after_cancel(self.releases.pop(key))
        if key not in self.pressed:
            self.pressed.add(key)
            actions[key]()
        return "break"

    def _key_release(self, event):
        key = event.keysym.lower()
        if key not in self.pressed:
            return None
        if key in self.releases:
            self.root.after_cancel(self.releases[key])

        def released():
            self.pressed.discard(key)
            self.releases.pop(key, None)

        self.releases[key] = self.root.after(80, released)
        return "break"

    def _clear_keys(self, event=None):
        for callback in self.releases.values():
            self.root.after_cancel(callback)
        self.releases.clear()
        self.pressed.clear()

    def _can_capture(self):
        preview = self.controller.preview()
        return (not self.closing and self.controller.ready and not self.controller.busy
                and preview is not None and preview["observation"] is not None
                and preview["feedback_ok"] and time.monotonic() - preview["timestamp"] < .5)

    def capture(self):
        if self._can_capture() and self.controller.request():
            self.status.set("正在采集新一组，请保持静止…")

    def retake(self):
        selected = self.groups.selection()
        if selected and self._can_capture() and self.controller.request(selected[0]):
            self.status.set(f"正在重采 {selected[0]}；新数据通过检查后才替换原组…")

    def _refresh_groups(self, result):
        self.groups.delete(*self.groups.get_children())
        for group in result["groups"]:
            self.groups.insert("", "end", iid=group["name"], text=group["name"],
                               values=(f"{group['reprojection_rms_px']:.3f}",))
        if result["groups"]:
            selected = result.get("name", result["groups"][-1]["name"])
            self.groups.selection_set(selected)
            self.groups.see(selected)
        self.count.set(f"已采集 {result['count']} 组 · 建议 20～30 组")
        self.capture_button.configure(text=f"采集 {result['next_name']}  [空格 / S]")

    def poll(self):
        while True:
            try:
                kind, value = self.controller.events.get_nowait()
            except queue.Empty:
                break
            if kind == "ready":
                self._refresh_groups(value)
                self.status.set("已连接。调整视角，停稳后按空格采集；按 R 重采选中组。")
            elif kind == "capturing":
                self.status.set(f"正在{'重采 ' + value if value else '采集新一组'}，请保持静止约 1 秒…")
            elif kind == "saved":
                self._refresh_groups(value)
                action = "重采成功，旧版已备份" if value["replaced"] else "保存成功"
                self.status.set(f"{value['name']} {action} · 当前共 {value['count']} 组。")
            elif kind == "rejected":
                self.status.set(f"本次未保存，原数据和计数保持不变：{value}")
            elif kind == "fatal":
                self.status.set(f"设备或会话异常，已停止采集：{value}")
            elif kind == "cancelled":
                self.status.set("已取消本次未完成采样。")
        preview = self.controller.preview()
        if preview is not None:
            if preview is not self.last_preview:
                self.last_preview = preview
                rgb = cv2.cvtColor(preview["image"], cv2.COLOR_BGR2RGB)
                bitmap = Image.fromarray(rgb)
                bitmap.thumbnail((max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())))
                self.photo = ImageTk.PhotoImage(bitmap)
                self.canvas.delete("all")
                self.canvas.create_image(self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
                                         image=self.photo)
            fresh = self.controller.ready and time.monotonic() - preview["timestamp"] < .5
            observation = preview["observation"]
            if not fresh:
                self.target_status.set("画面已过期或连接已断开；采集不可用。")
            elif observation is None:
                self.target_status.set(f"标定板位姿不可用：{preview['target_message']}")
            else:
                target = observation["target"]
                if target.get("type") == "asymmetric_circles":
                    label = f"圆点板 {target['columns']}×{target['rows']} · 44/44 圆心"
                    if observation.get("detection", {}).get("method") == "board_region":
                        label += " · 已自动排除板外背景"
                    self.axes_status.set("X 红 / Y 绿 / Z 蓝 · 原点为圆心 0 · "
                                         f"排距 {target['row_spacing_m'] * 1000:g} mm / "
                                         f"同排间距 {target['column_spacing_m'] * 1000:g} mm")
                else:
                    label = f"ArUco ID {target['id']} 可见"
                    self.axes_status.set("坐标轴：X 红 / Y 绿 / Z 蓝 · 原点为 ArUco 中心")
                self.target_status.set(f"{label} · 重投影 RMS {observation['reprojection_rms_px']:.3f} px")
            self.target_label.configure(foreground="#18824d" if fresh and observation else "#b54d24")
            self.feedback_status.set("机械臂反馈在线 · 停稳后采集" if fresh and preview["feedback_ok"]
                                     else f"机械臂反馈不可用：{preview['feedback_message']}")
        available = self._can_capture()
        self.capture_button.state(["!disabled"] if available else ["disabled"])
        self.retake_button.state(["!disabled"] if available and self.groups.selection() else ["disabled"])
        if self.closing and not self.controller.thread.is_alive():
            self.root.destroy()
            return
        self.root.after(30, self.poll)

    def close(self):
        self.closing = True
        self._clear_keys()
        self.status.set("正在取消未完成采样并关闭相机和反馈连接…")
        self.controller.stop()


def launch_handeye(config, directory, *, target_config=None):
    from tube_sorting.common.hardware.handeye_live import LiveHandeyeCapture

    root = tk.Tk()
    controller = LiveHandeyeCapture(config, directory, target_config=target_config)
    try:
        HandeyeApplication(root, controller)
        controller.start()
        root.mainloop()
    finally:
        controller.stop()
        if controller.thread is not None:
            controller.thread.join(timeout=10)
            if controller.thread.is_alive():
                raise RuntimeError("Hand-eye device worker has not finished closing")
        try:
            root.destroy()
        except tk.TclError:
            pass
