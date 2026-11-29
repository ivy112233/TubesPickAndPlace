"""V1.6-style rack selection driving V4's two-observation grasp/place cycle."""

import argparse
import json
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from .cycle_controller import CycleController, ROWS, STAGES, normalize_slot
from .cycle_store import SPEED_DEFAULTS_REVISION
from ..inventory.barcodes import BarcodeStore
from ..workflow.config import Config
from ..terminal_logging import plain_text


LOG_COLORS = {"DEBUG": "#60a5fa", "INFO": "#4ade80", "WARNING": "#facc15",
              "ERROR": "#f87171", "CRITICAL": "#f87171"}


def rack_geometry(width: float, height: float) -> tuple[float, float, float, float]:
    """Use the full rack panel, with the same cell geometry for drawing and clicks."""
    return 32., 25., max(1., (width - 42) / 10.), max(1., (height - 34) / 10.)


def slot_at(x: float, y: float, width: float, height: float) -> str | None:
    x0, y0, cell_width, cell_height = rack_geometry(width, height)
    if not (x0 <= x < x0 + 10 * cell_width and y0 <= y < y0 + 10 * cell_height):
        return None
    column, row = int((x - x0) // cell_width), int((y - y0) // cell_height)
    return f"{ROWS[row]}{column + 1}" if 0 <= row < 10 and 0 <= column < 10 else None


class RackCanvas(tk.Canvas):
    """Selectable A1..K10 canvas; unknown occupancy is never presented as empty."""

    def __init__(self, parent, selected, callback):
        super().__init__(parent, background="white", highlightthickness=0, width=320, height=280)
        self.selected, self.callback = selected, callback
        self.occupancy = {}
        self.enabled = True
        self.hovered = None
        self.bind("<Motion>", self.hover)
        self.bind("<Leave>", lambda event: self.itemconfigure("tooltip", text=""))
        self.bind("<Configure>", lambda event: self.redraw())
        self.bind("<Button-1>", self.clicked)

    def hover(self, event):
        slot = slot_at(event.x, event.y, self.winfo_width(), self.winfo_height())
        if slot != self.hovered:
            self.hovered = slot
            self.delete("tooltip")
            if slot:
                state = self.occupancy.get(slot)
                text = "有管" if state is True else "空槽" if state is False else "待确认"
                self.create_text(self.winfo_width() - 8, 10, anchor="ne",
                                 text=f"{slot} · {text}", fill="#2563eb", tags="tooltip")

    def clicked(self, event) -> None:
        if self.enabled:
            slot = slot_at(event.x, event.y, self.winfo_width(), self.winfo_height())
            if slot:
                self.callback(slot)

    def redraw(self) -> None:
        self.delete("all")
        x0, y0, cell_width, cell_height = rack_geometry(self.winfo_width(), self.winfo_height())
        cell = min(cell_width, cell_height)
        font = ("Sans", max(7, int(cell * .25)))
        for column in range(10):
            self.create_text(x0 + (column + .5) * cell_width, y0 - 12, text=str(column + 1), font=font)
        for row, letter in enumerate(ROWS):
            self.create_text(x0 - 16, y0 + (row + .5) * cell_height, text=letter, font=font)
            for column in range(10):
                slot = f"{letter}{column + 1}"
                left, top = x0 + column * cell_width, y0 + row * cell_height
                selected = slot == self.selected
                self.create_rectangle(left + 1.5, top + 1.5, left + cell_width - 1.5, top + cell_height - 1.5,
                                      fill="#dbeafe" if selected else "#f1f5f9",
                                      outline="#2563eb" if selected else "#e2e8f0",
                                      width=2 if selected else 1)
                value = self.occupancy.get(slot)
                color = "#e85468" if value is True else "white" if value is False else "#e2e8f0"
                cx, cy, radius = left + cell_width / 2, top + cell_height / 2, cell * .27
                self.create_oval(cx - radius, cy - radius, cx + radius, cy + radius,
                                 fill=color, outline="#94a3b8", width=1)


class CycleApplication:
    """Tk owns widgets; the controller owns devices and worker events."""

    def __init__(self, root, config, *, backend="simulation", controller=None, tracking_method="lk"):
        self.root, self.config = root, config
        self.controller = controller or CycleController(config, tracking_method=tracking_method)
        self.tracking_method = tk.StringVar(value=self.controller.tracking_method)
        self.busy = self.closing = False
        self.output = None
        self.photo_refs = {}
        self.displayed_stamps = {}
        self.source, self.target = tk.StringVar(value="F4"), tk.StringVar(value="H2")
        self.backend = tk.StringVar(value=backend)
        self.speed = tk.StringVar(value="30")
        self.grasp_speed, self.place_speed = tk.StringVar(value="20"), tk.StringVar(value="20")
        self.movel_speed = tk.StringVar(value="10")
        self.status = tk.StringVar(value="选择盒1有管槽和盒2空槽，然后开始；启动GUI本身不连接设备")
        self.selection = tk.StringVar()
        self.result = tk.StringVar(value="尚未执行")
        self.retries = tk.StringVar(value="1")
        self.auto_retry = tk.BooleanVar(value=False)
        self.post_place_press = tk.BooleanVar(value=True)
        self.inventory_status = tk.StringVar(value="库存：尚无观察记录")
        self.press_status = tk.StringVar(value="抬升30mm后闭爪，再按压一次\n原放置XY/姿态，Z=0.190m")
        self.tapir_status = tk.StringVar(value="光流：就绪，无需GPU" if self.controller.tracking_method == "lk" else "TAPIR：准备后台加载…")
        self.log_action_status = tk.StringVar()
        self.scan_text = tk.StringVar()
        self.scan_status = tk.StringVar(value="扫码：到位后自动接收编号 + Enter；请保持本窗口在前台")
        self.scan_token, self.scan_buffer = None, ""
        self.scan_overflow = False
        self.scan_discard = False
        self.scan_bindtag = f"V4Barcode{id(self)}"
        root.title("自动化试管分拣工作站")
        width = min(1220, root.winfo_screenwidth() - 40)
        height = min(1390, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}+20+20")
        root.minsize(min(900, width), min(800, height))
        root.configure(background="#eef2f7")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#eef2f7")
        style.configure("TLabelframe", background="#ffffff", bordercolor="#dce4ee", relief="solid")
        style.configure("TLabelframe.Label", background="#ffffff", foreground="#172b4d", font=("Sans", 11, "bold"))
        style.configure("TLabel", background="#eef2f7", foreground="#253247", font=("Sans", 10))
        style.configure("TEntry", padding=5, fieldbackground="white", bordercolor="#dce4ee")
        style.configure("TButton", padding=(9, 6), font=("Sans", 10))
        style.configure("TCheckbutton", background="#ffffff", foreground="#253247")
        style.configure("Settings.TLabelframe.Label", font=("Sans", 13, "bold"))
        style.configure("Settings.TLabel", font=("Sans", 12))
        style.configure("SettingsNote.TLabel", font=("Sans", 11))
        style.configure("Settings.TCheckbutton", font=("Sans", 12))
        style.configure("Settings.TButton", font=("Sans", 12), padding=(5, 5))
        style.configure("SettingsHistory.TButton", font=("Sans", 11), padding=(3, 5))
        style.configure("CameraTitle.TLabel", font=("Sans", 13, "bold"), anchor="center")
        style.configure("LogAction.TButton", padding=(9, 5))
        style.configure("Run.TButton", font=("Sans", 12, "bold"), padding=(18, 10), foreground="white", background="#2563eb")
        style.map("Run.TButton", background=[("active", "#1d4ed8"), ("disabled", "#cbd5e1")])
        style.configure("Stop.TButton", font=("Sans", 12, "bold"), foreground="white", background="#dc3545", padding=(18, 10))
        style.map("Stop.TButton", background=[("active", "#b91c1c"), ("disabled", "#cbd5e1")])
        header = tk.Frame(root, background="#10243d", padx=18, pady=12)
        header.pack(fill="x")
        header.columnconfigure((0, 2), weight=1, uniform="header_sides")
        tk.Label(header, text="自动化试管分拣工作站", font=("Sans", 19, "bold"),
                 fg="white", bg="#10243d").grid(row=0, column=1)
        tk.Label(header, textvariable=self.tapir_status, fg="#93c5fd", bg="#10243d",
                 font=("Sans", 10)).grid(row=0, column=2, sticky="e")
        panes = tk.PanedWindow(root, orient="vertical", sashwidth=6, background="#f1f5f9")
        panes.pack(fill="both", expand=True, padx=12, pady=6)
        top = ttk.Frame(panes)
        previews = ttk.Frame(panes)
        log_frame = ttk.Frame(panes)
        panes.add(top, minsize=500, height=680, stretch="never")
        panes.add(previews, minsize=240, height=440, stretch="always")
        panes.add(log_frame, minsize=110, height=140, stretch="never")
        sidebar = ttk.LabelFrame(top, text="运行设置", padding=10, width=220)
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        self.inputs = []
        for label, variable in (("后端", self.backend), ("盒1抓取槽", self.source),
                                ("盒2放置槽", self.target)):
            ttk.Label(sidebar, text=label).pack(anchor="w", pady=(5, 2))
            widget = (ttk.Combobox(sidebar, textvariable=variable, values=("simulation", "physical"), state="readonly")
                      if variable is self.backend else ttk.Entry(sidebar, textvariable=variable, width=19))
            widget.pack(fill="x")
            self.inputs.append(widget)
        ttk.Label(sidebar, text="跟踪方法（lk=光流）").pack(anchor="w", pady=(5, 2))
        self.tracking_combo = ttk.Combobox(sidebar, textvariable=self.tracking_method, values=("lk", "tapir"), state="readonly")
        self.tracking_combo.pack(fill="x")
        self.inputs.append(self.tracking_combo)
        self.tracking_method.trace_add("write", self.tracking_changed)
        ttk.Checkbutton(sidebar, text="识别失败后自动重试", variable=self.auto_retry).pack(anchor="w", pady=(8, 2))
        retries_row = ttk.Frame(sidebar)
        retries_row.pack(fill="x")
        ttk.Label(retries_row, text="额外次数（0～3）").pack(side="left")
        ttk.Spinbox(retries_row, from_=0, to=3, textvariable=self.retries, width=4).pack(side="right")
        self.press_toggle = ttk.Checkbutton(sidebar, text="放置后按压一次（默认）", variable=self.post_place_press)
        self.press_toggle.pack(anchor="w", pady=(8, 2))
        ttk.Label(sidebar, textvariable=self.press_status, wraplength=210).pack(anchor="w")
        ttk.Button(sidebar, text="按压流程说明", command=self.show_press_setup).pack(fill="x", pady=3)
        ttk.Label(sidebar, textvariable=self.inventory_status, wraplength=210).pack(anchor="w", pady=5)
        ttk.Label(sidebar, text="simulation：仅演示，不连接设备\nphysical：点击开始后实际抓放",
                  wraplength=210).pack(anchor="w", pady=5)
        history_row = ttk.Frame(sidebar)
        history_row.pack(fill="x", pady=4)
        ttk.Button(history_row, text="本次 Episode", command=self.show_report).pack(side="left", fill="x", expand=True)
        ttk.Button(history_row, text="历史/失败经验", command=self.show_history).pack(side="left", fill="x", expand=True)
        center = ttk.Frame(top)
        center.pack(side="left", fill="both", expand=True)
        grids = ttk.Frame(center)
        grids.pack(fill="both", expand=True)
        grids.columnconfigure((0, 1), weight=1, uniform="racks")
        grids.rowconfigure(0, weight=1)
        self.grids = {}
        for box, name, variable in ((1, "抓取来源 · 盒1", self.source), (2, "放置目标 · 盒2", self.target)):
            panel = ttk.LabelFrame(grids, text=name, padding=4)
            panel.grid(row=0, column=box - 1, sticky="nsew", padx=(0, 6) if box == 1 else 0)
            canvas = RackCanvas(panel, variable.get(), lambda slot, v=variable: v.set(slot))
            canvas.pack(fill="both", expand=True)
            ttk.Label(panel, text="红：有管  白：空槽  灰：未确认  蓝框：选中").pack()
            self.grids[box] = canvas
        speed_row = ttk.Frame(center, padding=(4, 7))
        speed_row.pack(fill="x")
        for label, variable in (("观察 / 运输 %", self.speed),
                                ("抓取伺服 %", self.grasp_speed), ("放置伺服 %", self.place_speed),
                                ("抓放 / 抬升 / 按压 MoveL %", self.movel_speed)):
            ttk.Label(speed_row, text=label).pack(side="left", padx=(0, 5))
            widget = ttk.Spinbox(speed_row, from_=1, to=100, textvariable=variable, width=5)
            widget.pack(side="left", padx=(0, 16))
            self.inputs.append(widget)
        buttons = ttk.Frame(center, padding=(0, 7))
        buttons.pack(fill="x")
        ttk.Label(buttons, textvariable=self.selection, font=("Sans", 11, "bold")).pack(side="left")
        self.stop_button = ttk.Button(buttons, text="停止", command=self.stop, style="Stop.TButton", state="disabled")
        self.stop_button.pack(side="right", padx=4)
        self.run_button = ttk.Button(buttons, text="开始抓放", command=self.start, style="Run.TButton", width=8)
        self.run_button.pack(side="right")
        self.observe_button = ttk.Button(buttons, text="更新占用", command=self.observe,
                                         style="Run.TButton", width=8)
        self.observe_button.pack(side="right", padx=(0, 6))
        self.progress = ttk.Progressbar(center, maximum=len(STAGES), mode="determinate")
        self.progress.pack(fill="x")
        ttk.Label(center, textvariable=self.status, wraplength=800).pack(anchor="w", pady=3)
        scan_row = ttk.Frame(center)
        scan_row.pack(fill="x", pady=3)
        ttk.Label(scan_row, text="试管编号").pack(side="left", padx=(0, 5))
        self.scan_entry = ttk.Entry(scan_row, textvariable=self.scan_text, state="readonly", width=26)
        self.scan_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(scan_row, text="扫码入库记录", command=self.show_barcodes).pack(side="right", padx=5)
        ttk.Label(center, textvariable=self.scan_status, wraplength=780).pack(anchor="w")
        self.preview_labels, self.preview_titles = {}, {}
        previews.columnconfigure((0, 1), weight=1, uniform="cameras")
        previews.rowconfigure(0, weight=1)
        for column, (key, title) in enumerate((("live", "腕部相机D435-实时原图"), ("measured", "腕部相机D435-检测结果"))):
            panel = ttk.Frame(previews)
            panel.grid(row=0, column=column, sticky="nsew", padx=(0, 6) if column == 0 else 0)
            panel.grid_propagate(False)
            panel.columnconfigure(0, weight=1)
            panel.rowconfigure(1, weight=1)
            heading = tk.StringVar(value=title)
            ttk.Label(panel, textvariable=heading, style="CameraTitle.TLabel").grid(row=0, column=0, sticky="ew")
            label = tk.Label(panel, text="等待任务启动，相机尚未连接", foreground="#94a3b8", background="#0b1627")
            label.grid(row=1, column=0, sticky="nsew")
            self.preview_labels[key], self.preview_titles[key] = label, heading
        log_toolbar = ttk.Frame(log_frame)
        log_toolbar.pack(fill="x", pady=(0, 4))
        ttk.Label(log_toolbar, text="执行日志 / 视觉确认占用；试管编号由扫码枪录入").pack(side="left")
        self.clear_log_button = ttk.Button(log_toolbar, text="清除显示", command=self.clear_log,
                                           style="LogAction.TButton")
        self.clear_log_button.pack(side="right")
        self.copy_log_button = ttk.Button(log_toolbar, text="一键复制", command=self.copy_log,
                                          style="LogAction.TButton")
        self.copy_log_button.pack(side="right", padx=6)
        ttk.Label(log_toolbar, textvariable=self.log_action_status).pack(side="right", padx=6)
        self.log = tk.Text(log_frame, height=6, background="#14263d", foreground="#e2e8f0", wrap="word")
        for level, color in LOG_COLORS.items():
            self.log.tag_configure(level, foreground=color)
        scrollbar = ttk.Scrollbar(log_frame, command=self.log.yview)
        scrollbar.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        self.log.configure(yscrollcommand=scrollbar.set, state="disabled")
        ttk.Label(root, textvariable=self.result, padding=(12, 4), wraplength=1150).pack(fill="x")
        for variable in (self.source, self.target):
            variable.trace_add("write", lambda *args: self.update_selection())
        self.update_selection()
        self.controller.restore_inventory(backend)
        preferences = self.controller.state.data.get("preferences", {})
        current_speed_defaults = preferences.get("speed_defaults_revision") == SPEED_DEFAULTS_REVISION
        for key, variable in (("source", self.source), ("target", self.target), ("speed", self.speed),
                              ("grasp_speed", self.grasp_speed), ("place_speed", self.place_speed),
                              ("movel_speed", self.movel_speed)):
            if key in preferences and (key in {"source", "target", "speed"} or current_speed_defaults):
                variable.set(str(preferences[key]))
        self.backend.trace_add("write", lambda *args: self.restore_inventory())
        # Freeze the existing sidebar footprint before enlarging its text, so
        # larger font requests cannot push the rack panels or resize the window.
        root.update_idletasks()
        sidebar.configure(width=sidebar.winfo_width())
        sidebar.pack_propagate(False)
        sidebar.configure(style="Settings.TLabelframe")
        self.enlarge_settings_text(sidebar)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda event: self.stop())
        # Capture before widget/class bindings: scanner Enter must never invoke
        # a focused button, start another cycle, or edit the selected rack slot.
        root.bind_class(self.scan_bindtag, "<KeyPress>", self.scanner_key)
        self.install_scan_capture(root)
        root.bind("<FocusOut>", self.scanner_focus_out, add="+")
        root.after(50, self.poll)
        self.controller.preload_tracking()

    def enlarge_settings_text(self, parent) -> None:
        """Apply local fonts without changing the surrounding panel geometry."""
        for widget in parent.winfo_children():
            kind = widget.winfo_class()
            if kind in {"TLabel", "TCheckbutton", "TButton"}:
                widget.configure(style=f"Settings.{kind}")
                if kind == "TLabel" and int(widget.cget("wraplength") or 0) > 0:
                    widget.configure(style="SettingsNote.TLabel", wraplength=max(100, parent.winfo_width() - 24))
                if kind == "TButton" and widget.cget("text") in {"本次 Episode", "历史/失败经验"}:
                    widget.configure(style="SettingsHistory.TButton")
            elif kind in {"TEntry", "TCombobox", "TSpinbox"}:
                widget.configure(font=("Sans", 12))
            self.enlarge_settings_text(widget)

    def install_scan_capture(self, widget) -> None:
        widget.bindtags((self.scan_bindtag, *widget.bindtags()))
        for child in widget.winfo_children():
            self.install_scan_capture(child)

    def scanner_focus_out(self, event) -> None:
        # Clear an unfinished scan when focus leaves this application. Internal
        # widget focus changes must not discard characters from the same code.
        def clear_if_unfocused():
            if self.root.focus_displayof() is None:
                if self.scan_buffer:
                    self.scan_discard = True
                self.scan_buffer, self.scan_token, self.scan_overflow = "", None, False
        self.root.after_idle(clear_if_unfocused)

    def scanner_key(self, event):
        token = self.controller.barcode_inbox.session()
        if token is None:
            self.scan_buffer, self.scan_token, self.scan_overflow = "", None, False
            if event.keysym in {"Return", "KP_Enter"}:
                self.scan_discard = False
            elif getattr(self.controller, "busy", False) and event.char and event.char.isprintable():
                # Discard a line that started in transit, including its suffix
                # if the arrival window opens before its Enter is received.
                self.scan_discard = True
            # No global Enter-to-start shortcut: unsolicited scanner input
            # cannot start motion, including after a completed task.
            return "break" if event.keysym in {"Return", "KP_Enter"} else None
        if event.keysym == "Escape":
            self.stop()
            return "break"
        if token != self.scan_token:
            self.scan_token, self.scan_buffer, self.scan_overflow = token, "", False
        if self.scan_discard:
            if event.keysym in {"Return", "KP_Enter"}:
                self.scan_discard = False
                self.scan_status.set("已丢弃到位前开始的编号，请重新扫描")
            return "break"
        if event.keysym in {"Return", "KP_Enter"}:
            try:
                if self.scan_overflow:
                    raise ValueError("编号超过256字符，请重新扫描")
                self.controller.barcode_inbox.submit(token, self.scan_buffer)
                self.scan_text.set(self.scan_buffer)
                self.scan_status.set("已接收编号，正在停止旋转并保存；保存成功后继续放置")
            except ValueError as error:
                self.scan_status.set(str(error))
                self.append_log(str(error), level="WARNING")
            self.scan_buffer, self.scan_overflow = "", False
        elif event.keysym == "BackSpace":
            self.scan_buffer = self.scan_buffer[:-1]
            self.scan_text.set(self.scan_buffer)
        elif event.char and event.char.isprintable():
            if len(self.scan_buffer) >= 256:
                self.scan_overflow = True
            else:
                self.scan_buffer += event.char
                self.scan_text.set(self.scan_buffer)
        return "break"

    def show_barcodes(self) -> None:
        try:
            records = BarcodeStore(self.config, self.backend.get()).recent()
        except Exception as error:
            self.append_log(f"扫码数据库读取失败：{error}", level="ERROR")
            return
        window = tk.Toplevel(self.root)
        window.title(f"扫码入库记录 · {self.backend.get()}")
        window.geometry("1100x440")
        ttk.Label(window, text="最近200条；编号保存先于放置。动作完成仍需核对实物；双击打开运行证据。",
                  padding=8).pack(anchor="w")
        columns = ("barcode", "scanned_at_utc", "source_slot", "target_slot", "status")
        tree = ttk.Treeview(window, columns=columns, show="headings")
        for key, label, width in zip(columns, ("编号", "扫码时间 UTC", "盒1源槽", "盒2目标槽", "状态"),
                                      (240, 230, 100, 100, 240)):
            tree.heading(key, text=label)
            tree.column(key, width=width)
        tree.pack(fill="both", expand=True, padx=8, pady=8)
        paths = {}
        statuses = {"registered": "已入库，待放置 / 核对", "needs_review": "需人工核对",
                    "simulation_completed": "模拟流程完成，未操作硬件",
                    "placement_command_completed": "放置动作完成，实物未验证"}
        for record in records:
            item = tree.insert("", "end", values=tuple(statuses.get(record.get(key), record.get(key))
                               if key == "status" else record.get(key) for key in columns))
            paths[item] = record["attempt_path"]
        def open_record(event):
            if tree.selection():
                import subprocess
                path = Path(paths[tree.selection()[0]])
                if not path.is_dir():
                    self.append_log("该历史记录的附件未迁入新系统；扫码记录仍已保留。", level="INFO")
                    return
                subprocess.Popen(["xdg-open", str(path)])
        tree.bind("<Double-1>", open_record)
        self.install_scan_capture(window)

    def restore_inventory(self):
        for canvas in self.grids.values():
            canvas.occupancy.clear()
            canvas.redraw()
        self.controller.restore_inventory(self.backend.get())

    def show_press_setup(self):
        self.append_log("按压配置：" + str(self.config.path("config/observation2_cycle.yaml")))
        self.append_log("post_place_press：放置松爪→抬升→闭爪→原XY/姿态下压至法兰Z=0.190m→抬升；不使用D415。")
        import subprocess
        subprocess.Popen(["xdg-open", str(self.config.path("docs/side_press_setup.md"))])

    def update_selection(self) -> None:
        self.selection.set(f"抓取：盒1 {self.source.get().upper()}    →    放置：盒2 {self.target.get().upper()}")
        for box, variable in ((1, self.source), (2, self.target)):
            self.grids[box].selected = variable.get().strip().upper()
            self.grids[box].redraw()

    def append_log(self, message: str, *, level: str = "INFO") -> None:
        self.log.configure(state="normal")
        self.log.insert("end", plain_text(message) + "\n", (level if level in LOG_COLORS else "INFO",))
        if int(self.log.index("end-1c").split(".")[0]) > 2000:
            self.log.delete("1.0", "500.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def copy_log(self) -> None:
        """Copy all currently displayed log text, including off-screen lines."""
        text = self.log.get("1.0", "end-1c")
        if not text:
            self.log_action_status.set("暂无日志可复制")
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        except tk.TclError:
            self.log_action_status.set("复制失败，请重试")
            return
        self.log_action_status.set("已复制全部显示日志")

    def clear_log(self) -> None:
        """Clear only the GUI display; keep episode logs and pending events."""
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.log_action_status.set("已清除显示，运行记录保留")

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        for index, widget in enumerate(self.inputs):
            widget.configure(state="disabled" if busy else "readonly" if isinstance(widget, ttk.Combobox) else "normal")
        for canvas in self.grids.values():
            canvas.enabled = not busy
        self.run_button.configure(state="disabled" if busy else "normal")
        self.observe_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if busy else "disabled")
        self.press_toggle.configure(state="disabled" if busy else "normal")

    def start(self) -> None:
        if self.busy or self.closing:
            return
        try:
            source, target = normalize_slot(self.source.get()), normalize_slot(self.target.get())
            output = self.controller.start(source, target, backend=self.backend.get(), speed=self.speed.get(),
                                           grasp_servo_speed=self.grasp_speed.get(), place_servo_speed=self.place_speed.get(),
                                           movel_speed=self.movel_speed.get(),
                                           retries=int(self.retries.get()) if self.auto_retry.get() else 0,
                                           tracking_method=self.tracking_method.get(),
                                           press_enabled=self.post_place_press.get())
        except (ValueError, RuntimeError, OSError) as error:
            self.append_log(str(error), level="ERROR")
            self.status.set(str(error))
            return
        self.output = output
        self.scan_discard = False
        self.scan_text.set("")
        self.scan_status.set("扫码：等待抓取抬升并到达扫码位")
        self.set_busy(True)
        self.progress["value"] = 0
        self.status.set("初始化；正在验证参考与设备配置…")
        self.result.set(str(output))
        self.append_log(f"{self.backend.get()}：盒1 {source} → 盒2 {target}\n结果：{output}")
        for key, label in self.preview_labels.items():
            label.configure(image="", text="等待本次任务图像")
        self.displayed_stamps.clear()

    def tracking_changed(self, *args):
        try:
            self.controller.select_tracking_method(self.tracking_method.get())
            if self.tracking_method.get() == "lk":
                self.tapir_status.set("光流：就绪，无需GPU")
            elif self.controller.tapir.ready.is_set():
                error = self.controller.tapir.error
                self.tapir_status.set(f"TAPIR加载失败：{error}" if error else "TAPIR：GPU已就绪")
            else:
                self.tapir_status.set("TAPIR：等待后台加载/预热")
        except (ValueError, RuntimeError) as error:
            self.status.set(str(error))

    def stop(self) -> None:
        if self.busy:
            self.controller.stop()
            self.status.set("正在停止并保持；等待设备资源关闭，不自动松爪或返回")

    def observe(self) -> None:
        if self.busy or self.closing:
            return
        try:
            output = self.controller.start_observation(backend=self.backend.get(), speed=self.speed.get())
        except (ValueError, RuntimeError, OSError) as error:
            self.append_log(str(error), level="ERROR")
            self.status.set(str(error))
            return
        self.output = output
        self.set_busy(True)
        self.progress["value"] = 0
        self.status.set("观察位1更新：保持夹爪开度，MoveJ到位后采集新图…")
        self.result.set(str(output))
        self.append_log(f"{self.backend.get()}：观察位1更新两盒占用\n结果：{output}")
        for label in self.preview_labels.values():
            label.configure(image="", text="等待本次观察的新图像")
        self.displayed_stamps.clear()

    def show_history(self):
        path = self.config.path(f"data/gui/{self.backend.get()}_experience.json")
        try:
            records = json.loads(path.read_text())["records"] if path.exists() else []
        except (ValueError, KeyError, OSError) as error:
            self.append_log(f"经验记录无法读取，文件保留：{error}", level="ERROR")
            return
        window = tk.Toplevel(self.root)
        window.title("Episode 历史与失败经验")
        window.geometry("1000x480")
        ttk.Label(window, text="双击打开完整 Episode；经验只记录证据，不自动修改控制参数", padding=10).pack(anchor="w")
        tree = ttk.Treeview(window, columns=("time", "status", "phase", "reason"), show="headings")
        for name, label, width in (("time", "时间", 180), ("status", "结果", 90),
                                   ("phase", "阶段", 220), ("reason", "原因 / 重试条件", 470)):
            tree.heading(name, text=label)
            tree.column(name, width=width)
        tree.pack(fill="both", expand=True, padx=10, pady=10)
        paths = {}
        for index, row in enumerate(reversed(records[-200:])):
            item = tree.insert("", "end", values=(row.get("at_utc"), row.get("status"),
                       row.get("phase"), row.get("error") or row.get("retry_reason")))
            paths[item] = row.get("episode")
        def open_episode(event):
            selection = tree.selection()
            if selection and paths.get(selection[0]):
                import subprocess
                subprocess.Popen(["xdg-open", paths[selection[0]]])
        tree.bind("<Double-1>", open_episode)

    def show_report(self) -> None:
        if self.output is None:
            self.append_log("尚无本次运行记录")
            return
        import subprocess
        subprocess.Popen(["xdg-open", str(self.output)])
        path = self.output / "run_report.json"
        if path.exists():
            data = json.loads(path.read_text())
            self.append_log(json.dumps({key: data.get(key) for key in (
                "status", "phase", "error", "grasp_executed", "placement_executed", "placement_state")},
                ensure_ascii=False, indent=2))

    def poll(self) -> None:
        while True:
            try:
                kind, value = self.controller.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                if isinstance(value, dict):
                    self.append_log(value["message"], level=value["level"])
                else:
                    self.append_log(str(value))
            elif kind == "tapir":
                if self.tracking_method.get() == "tapir":
                    self.tapir_status.set(value["message"])
            elif kind == "tracking":
                if self.tracking_method.get() == value["method"]:
                    self.tapir_status.set(value["message"])
            elif kind == "inventory":
                self.inventory_status.set("库存已恢复/更新 · 灰色槽位需重新确认")
                for box, slots in value.items():
                    self.grids[box].occupancy.update(slots)
                    self.grids[box].redraw()
            elif kind == "status":
                scan_state = value.get("scan_state")
                if scan_state == "moving":
                    self.scan_status.set("保持夹持，正在移动到扫码位；暂不接收编号")
                elif scan_state == "waiting":
                    self.scan_status.set(f"等待扫码 + Enter；超时 {value['scan_timeout_s']:g}s；Esc/停止保持夹持")
                    self.scan_entry.focus_set()
                elif scan_state == "registered":
                    self.scan_text.set(value["barcode"])
                    self.scan_status.set(f"编号 {value['barcode']} 已入库，继续放置")
                    self.append_log(f"扫码入库：{value['barcode']} → 盒2 {value['barcode_record']['target_slot']}")
                elif scan_state == "failed":
                    self.scan_status.set("扫码失败，未放置：" + value["scan_error"])
                phase = value.get("phase", "")
                if phase == "approach_with_lk_and_periodic_detection":
                    phase = "approach_with_tapir_and_measured_reseed"
                if value.get("lk_status"):
                    lk = value["lk_status"]
                    counts = lk["counts"]
                    self.tapir_status.set(f'光流：{lk["event"]} · 纠偏{counts.get("correction_applied", 0)} · 忙时跳过{counts.get("detection_busy_skipped", 0)}')
                if phase in dict(STAGES):
                    self.progress["value"] = [key for key, _ in STAGES].index(phase) + 1
                text = dict(STAGES).get(phase, phase)
                text = {"post_place_press:lift_after_release": "放置松爪后抬升30mm",
                        "post_place_press:press_down": "闭合夹爪，沿放置姿态按压至法兰Z=0.190m",
                        "post_place_press:retreat": "按压结束，抬升退出"}.get(phase, text)
                if "error_uv" in value:
                    text += f" · 像素误差 {value['error_uv']}"
                if text and not self.controller.cancel.is_set():
                    self.status.set(text)
            elif kind == "done":
                self.set_busy(False)
                status = (value or {}).get("status", "failed")
                self.status.set({"completed": "动作序列完成；请核对实物结果", "demo_completed": "模拟演示结束；未操作硬件",
                                 "interrupted": "已停止并结束连接"}.get(status, "执行失败，查看日志与本次记录"))
                if status == "completed" and (value or {}).get("operation") == "refresh_occupancy":
                    self.status.set("两盒槽位占用已更新；机械臂停在观察位1")
                pressing = ((value or {}).get("placement_state") or {}).get("placement_press", {})
                if status == "completed" and pressing.get("status") == "completed":
                    self.status.set("放置及一次闭爪按压完成；已返回观察位1复核占用")
                if status == "failed" and any(row.get("resource") == "barcode_outcome"
                                              for row in (value or {}).get("cleanup", [])):
                    self.status.set("扫码入库结果更新失败；请核对本次记录和实物，勿直接重复抓放")
                self.append_log(json.dumps({key: (value or {}).get(key) for key in (
                    "status", "phase", "error", "grasp_executed", "placement_executed")}, ensure_ascii=False),
                    level="INFO" if status in {"completed", "demo_completed"} else "ERROR")
                if self.closing:
                    self.controller.tapir.close()
                    self.root.destroy()
                    return
        live, live_at, measured, measured_at = self.controller.images()
        for key, pixels, stamp in (("live", live, live_at), ("measured", measured, measured_at)):
            if pixels is None:
                if key in self.displayed_stamps:
                    self.preview_labels[key].configure(image="", text="等待当前阶段的新图像")
                    self.displayed_stamps.pop(key, None)
                    self.photo_refs.pop(key, None)
                continue
            label = self.preview_labels[key]
            token = (stamp, label.winfo_width(), label.winfo_height())
            if key in self.displayed_stamps and self.displayed_stamps[key] == token:
                continue
            image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
            width = max(1, label.winfo_width())
            image = image.resize((width, max(1, round(image.height * width / image.width))), Image.BILINEAR)
            photo = ImageTk.PhotoImage(image)
            label.configure(image=photo, text="")
            self.photo_refs[key] = photo
            self.displayed_stamps[key] = token
        self.root.after(50, self.poll)

    def close(self) -> None:
        self.closing = True
        if self.busy:
            self.stop()
        else:
            self.controller.tapir.close()
            self.root.destroy()


def launch(config, *, backend="simulation", tracking_method="lk") -> None:
    root = tk.Tk()
    CycleApplication(root, config, backend=backend, tracking_method=tracking_method)
    root.mainloop()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="双10×10槽位选择GUI，执行V4两观察位完整抓放")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--physical", action="store_true", help="默认选择实机后端；仍需在GUI点击开始才运行")
    parser.add_argument("--tracking-method", choices=("lk", "tapir"), default="lk", help="默认光流；可在GUI运行设置中切换")
    parser.add_argument("--tapir-input-size", type=int, choices=(256, 288, 320),
                        help="TAPIR网络输入边长；256为速度模式，省略则沿用配置。原始图和椭圆检测尺寸不变")
    args = parser.parse_args(argv)
    overrides = None if args.tapir_input_size is None else {
        "tracking": {"input_height": args.tapir_input_size, "input_width": args.tapir_input_size}}
    launch(Config.load(args.config, overrides=overrides), backend="physical" if args.physical else "simulation", tracking_method=args.tracking_method)
    return 0
