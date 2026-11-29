"""Tkinter desktop application for visual tube sorting."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2
from PIL import Image, ImageTk

from wrist_tube_sorter.configuration import DEFAULT_CONFIG, load_config
from wrist_tube_sorter.placement_perception import (
    add_placement_perception_arguments, apply_placement_perception_overrides,
)
from .controller import (
    GUI_OBSERVATION_SPEED_PERCENT,
    GUI_SERVO_START_ERROR_MAX_PX,
    GUI_PLACE_APPROACH_Z_M,
    GUI_SERVO_Z_BOX_2_M,
    GUI_SERVO_Z_M,
    GuiController,
    GuiGraspOptions,
)
from .log_visibility import GuiLogVisibility
from .inventory import (
    BOX_IDS,
    DEFAULT_INVENTORY_PATH,
    InventoryError,
    InventoryStore,
    ROWS,
    normalize_box_id,
    normalize_slot,
    normalize_tube_id,
    tube_display_name,
)
from .camera_preview import PreviewSchedule


try:
    _IMAGE_RESAMPLING_LANCZOS = Image.Resampling.LANCZOS
    _IMAGE_RESAMPLING_BILINEAR = Image.Resampling.BILINEAR
except AttributeError:
    # Pillow before 9.1 exposes filters directly on Image.
    _IMAGE_RESAMPLING_LANCZOS = Image.LANCZOS
    _IMAGE_RESAMPLING_BILINEAR = Image.BILINEAR


def _default_window_geometry(
    screen_width: int,
    screen_height: int,
    preferred_width: int = 1120,
    preferred_height: int = 980,
) -> tuple[int, int, int, int]:
    """Return a centered, screen-bounded default application geometry."""
    width = min(int(preferred_width), max(900, int(screen_width * 0.94)))
    height = min(int(preferred_height), max(720, int(screen_height * 0.94)))
    width = min(width, screen_width)
    height = min(height, screen_height)
    x = max(0, (screen_width - width) // 2)
    y = max(0, (screen_height - height) // 2)
    return width, height, x, y


class RackCanvas(tk.Canvas):
    """Responsive selectable 10x10 rack with occupancy tooltips."""

    def __init__(self, master, inventory, box_variable, on_select, **kwargs):
        super().__init__(master, highlightthickness=0, background="#ffffff", **kwargs)
        self.inventory = inventory
        self.box_variable = box_variable
        self.on_select = on_select
        self.selected: str | None = None
        self.enabled = True
        self._tooltip: tk.Toplevel | None = None
        self._tooltip_slot = None
        self.bind("<Configure>", lambda _event: self.redraw())
        self.bind("<Button-1>", self._clicked)
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda _event: self._hide_tooltip())

    def set_selected(self, slot: str | None) -> None:
        self.selected = slot
        self.redraw()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _geometry(self):
        width = max(120, self.winfo_width())
        height = max(120, self.winfo_height())
        margin_left, margin_top, margin_right, margin_bottom = 32, 25, 8, 8
        cell = min(
            (width - margin_left - margin_right) / 10.0,
            (height - margin_top - margin_bottom) / 10.0,
        )
        grid_width = cell * 10
        grid_height = cell * 10
        x0 = margin_left + max(0.0, (width - margin_left - margin_right - grid_width) / 2)
        y0 = margin_top + max(0.0, (height - margin_top - margin_bottom - grid_height) / 2)
        return x0, y0, cell

    def _slot_at(self, x: float, y: float) -> str | None:
        x0, y0, cell = self._geometry()
        column = int((x - x0) // cell)
        row = int((y - y0) // cell)
        if 0 <= row < 10 and 0 <= column < 10:
            return f"{ROWS[row]}{column + 1}"
        return None

    def redraw(self) -> None:
        self.delete("all")
        x0, y0, cell = self._geometry()
        rack = self.inventory.box(self.box_variable.get())
        for column in range(10):
            self.create_text(
                x0 + (column + 0.5) * cell,
                y0 - 11,
                text=str(column + 1),
                fill="#253247",
                font=("Sans", max(8, int(cell * 0.26))),
            )
        for row, row_name in enumerate(ROWS):
            self.create_text(
                x0 - 15,
                y0 + (row + 0.5) * cell,
                text=row_name,
                fill="#253247",
                font=("Sans", max(8, int(cell * 0.28)), "bold"),
            )
            for column in range(10):
                slot = f"{row_name}{column + 1}"
                left = x0 + column * cell
                top = y0 + row * cell
                selected = slot == self.selected
                self.create_rectangle(
                    left + 1.5,
                    top + 1.5,
                    left + cell - 1.5,
                    top + cell - 1.5,
                    fill="#f1f5f9" if not selected else "#dbeafe",
                    outline="#dce4ee" if not selected else "#2563eb",
                    width=2 if selected else 1,
                )
                if rack[slot] is not None:
                    pad = max(3.0, cell * 0.18)
                    self.create_oval(
                        left + pad,
                        top + pad,
                        left + cell - pad,
                        top + cell - pad,
                        fill="#f46a7b",
                        outline="#e85468",
                    )

    def _clicked(self, event) -> None:
        if not self.enabled:
            return
        slot = self._slot_at(event.x, event.y)
        if slot is not None:
            self.set_selected(slot)
            self.on_select(slot)

    def _motion(self, event) -> None:
        slot = self._slot_at(event.x, event.y)
        if slot == self._tooltip_slot:
            return
        self._hide_tooltip()
        if slot is None:
            return
        box_id = self.box_variable.get()
        tube_id = self.inventory.tube_at(box_id, slot)
        text = (
            f"盒子：{box_id}\n位置：{slot}\n试管："
            f"{tube_display_name(tube_id)}"
        )
        tip = tk.Toplevel(self)
        tip.wm_overrideredirect(True)
        tip.attributes("-topmost", True)
        label = tk.Label(
            tip,
            text=text,
            justify="left",
            background="#fffbd8",
            relief="solid",
            borderwidth=1,
            padx=7,
            pady=4,
        )
        label.pack()
        tip.geometry(f"+{event.x_root + 14}+{event.y_root + 14}")
        self._tooltip = tip
        self._tooltip_slot = slot

    def _hide_tooltip(self) -> None:
        if self._tooltip is not None:
            self._tooltip.destroy()
        self._tooltip = None
        self._tooltip_slot = None


class TubeSorterApp:
    """Main application window."""

    def __init__(
        self,
        root: tk.Tk,
        inventory: InventoryStore,
        config: Path,
        window_width: int = 1100,
        window_height: int = 1300,
        control_height: int = 580,
        log_height: int = 150,
        grasp_options: GuiGraspOptions | None = None,
        source_box: str = "01",
        source_slot: str = "A1",
        target_box: str = "02",
        target_slot: str = "A1",
    ) -> None:
        self.root = root
        self.inventory = inventory
        self.controller = GuiController(inventory, config, grasp_options)
        options = grasp_options or GuiGraspOptions()
        configured_mode = options.d415_grid_mode or load_config(config)[
            "side_camera"
        ]["servo"].get("grid_line_mode", "dynamic")
        self.grid_mode_labels = {"固定空架分割": "fixed", "动态识别": "dynamic"}
        self.grid_mode_var = tk.StringVar(value=(
            "固定空架分割" if configured_mode == "fixed" else "动态识别"
        ))
        self.auto_retry_var = tk.BooleanVar(
            value=bool(options.auto_retry_enabled)
        )
        self.max_retries_var = tk.IntVar(value=int(options.max_retries))
        self.place_servo_only_var = tk.BooleanVar(value=options.place_servo_only)
        self.speed_vars = {
            "speed_percent": tk.StringVar(value=(
                "配置默认" if options.speed_percent is None
                else str(options.speed_percent)
            )),
            "observation_speed_percent": tk.StringVar(value=(
                "配置默认" if options.observation_speed_percent is None
                else str(options.observation_speed_percent)
            )),
            "place_servo_speed_percent": tk.StringVar(value=(
                "配置默认" if options.place_servo_speed_percent is None
                else str(options.place_servo_speed_percent)
            )),
        }
        self._last_preview_displayed = {}
        self._preview_schedule = PreviewSchedule()
        self._display_times = {}
        self._camera_status = {}
        self.source_box = tk.StringVar(value=normalize_box_id(source_box))
        self.target_box = tk.StringVar(value=normalize_box_id(target_box))
        self.source_slot = tk.StringVar(value=normalize_slot(source_slot))
        self.target_slot = tk.StringVar(value=normalize_slot(target_slot))
        self.stage = tk.StringVar(value="等待操作")
        self.message = tk.StringVar(value="GUI 已就绪")
        self.target_summary = tk.StringVar()
        self._photo = None
        self._global_photo = None
        self._close_pending = False
        self.log_text = None
        self.window_width = int(window_width)
        self.window_height = int(window_height)
        self.control_height = int(control_height)
        self.log_height = int(log_height)
        self._status_values = {
            "connected": False,
            "arm_enabled": False,
            "gripper_enabled": False,
        }
        self._build()
        # Warm TAPIR in a daemon worker as soon as the GUI is constructed.
        # The controller keeps the model process-local and later grasp/place
        # jobs only reset its per-target causal state.
        self.controller.start_tapir_preload()
        try:
            self.controller.start_camera_preview()
        except Exception as error:
            self._append_log(f"【相机】实时预览启动失败：{error}")
        # The window manager applies the requested top-level geometry after
        # Tk's first idle pass.  Size panes only after that mapping settles.
        self.root.after(150, self._set_initial_pane_sizes)
        self.root.after(350, self._report_initial_geometry)
        self._refresh_targets()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(50, self._poll_events)

    def _build(self) -> None:
        bg, card, ink, muted = "#eef2f7", "#ffffff", "#172b4d", "#64748b"
        border, navy = "#dce4ee", "#10243d"
        self.root.title("Piper · 试管分拣控制台")
        width, height, x, y = _default_window_geometry(
            self.root.winfo_screenwidth(), self.root.winfo_screenheight(),
            self.window_width, self.window_height,
        )
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.minsize(
            min(900, self.root.winfo_screenwidth()),
            min(780, self.root.winfo_screenheight()),
        )
        self.root.configure(background=bg)
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TButton", font=("Sans", 10), padding=(9, 5))
        style.configure(
            "Action.TButton", font=("Sans", 11), padding=(12, 8),
            foreground=ink, background="#f1f5f9", bordercolor=border,
        )
        style.map("Action.TButton", background=[("active", "#e2e8f0")])
        for name, color, hover in (
            ("Primary", "#2563eb", "#1d4ed8"),
            ("Danger", "#dc3545", "#b91c1c"),
        ):
            style.configure(
                f"{name}.TButton", font=("Sans", 12, "bold"),
                padding=(18, 9), foreground="white", background=color,
                bordercolor=color,
            )
            style.map(
                f"{name}.TButton", background=[("active", hover), ("disabled", "#e2e8f0")],
                foreground=[("disabled", "#94a3b8")],
            )
        style.configure(
            "TCombobox", padding=4, fieldbackground=card,
            background="#f1f5f9", bordercolor=border, arrowsize=12,
        )
        style.configure(
            "TSpinbox", padding=4, fieldbackground=card,
            background="#f1f5f9", bordercolor=border, arrowsize=12,
        )

        header = tk.Frame(self.root, background=navy, height=68)
        header.pack(fill="x")
        tk.Label(
            header, text="PIPER  /  试管分拣控制台", foreground="white",
            background=navy, font=("Sans", 20, "bold"),
        ).pack(side="left", padx=22, pady=15)
        tk.Label(
            header, text="双相机视觉  ·  10 × 10 槽位", foreground="#a9c2de",
            background=navy, font=("Sans", 11),
        ).pack(side="right", padx=22)
        work = tk.PanedWindow(
            self.root, orient="vertical", sashwidth=6, sashrelief="flat",
            background=bg, borderwidth=0,
        )
        self.main_panes = work
        work.pack(fill="both", expand=True, padx=12, pady=10)
        upper = tk.Frame(work, height=self.control_height, background=bg)
        lower = tk.Frame(work, height=260, background=bg)
        log_panel = tk.Frame(work, height=self.log_height, background=navy)
        # Camera images and the Text widget have large requested sizes. They
        # must fit their panes, not resize the panes after each preview tick.
        for pane in (upper, lower, log_panel):
            pane.pack_propagate(False)
        work.add(upper, minsize=420, stretch="never")
        work.add(lower, minsize=160, stretch="always")
        work.add(log_panel, minsize=90, stretch="never")

        sidebar = tk.Frame(
            upper, width=180, background=card,
            highlightbackground=border, highlightthickness=1,
        )
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        sidebar.pack_propagate(False)
        tk.Label(
            sidebar, text="设备与操作", font=("Sans", 13, "bold"),
            foreground=ink, background=card, anchor="w",
        ).pack(fill="x", padx=16, pady=(15, 10))
        self.indicators = {}
        for key, label in (
            ("connected", "机械臂连接"),
            ("arm_enabled", "关节使能"),
            ("gripper_enabled", "夹爪使能"),
        ):
            row = tk.Frame(sidebar, background=card)
            row.pack(fill="x", padx=16, pady=4)
            tk.Label(
                row, text=label, font=("Sans", 10), background=card, foreground=muted,
            ).pack(side="left")
            light = tk.Canvas(row, width=16, height=16, highlightthickness=0, background=card)
            light.pack(side="right")
            item = light.create_oval(3, 3, 13, 13, fill="#cbd5e1", outline="")
            self.indicators[key] = (light, item)
        tk.Frame(sidebar, height=1, background=border).pack(fill="x", padx=16, pady=14)
        for attribute, label, command in (
            ("home_button", "回零位", self._home),
            ("observe_button", "观察与库存同步", self._observe),
            ("tube_query_button", "试管编号查询", self._tube_query),
            ("position_query_button", "槽位查询", self._position_query),
            ("restore_inventory_button", "还原逻辑库存", self._restore_inventory),
        ):
            button = ttk.Button(sidebar, text=label, style="Action.TButton", command=command)
            button.pack(fill="x", padx=14, pady=5)
            setattr(self, attribute, button)
        tk.Label(
            sidebar, text="Enter  开始抓放\nO  观察位  ·  H  回零\nEsc  软件停止",
            justify="left", anchor="w", foreground=muted, background=card, font=("Sans", 9),
        ).pack(side="bottom", fill="x", padx=16, pady=16)

        center = tk.Frame(upper, background=bg)
        center.pack(side="left", fill="both", expand=True)
        racks = tk.Frame(center, background=bg)
        rack_frames = []
        for index in range(2):
            frame = tk.Frame(
                racks, background=card, highlightbackground=border, highlightthickness=1,
            )
            frame.pack(side="left", fill="both", expand=True, padx=(0, 10) if index == 0 else 0)
            rack_frames.append(frame)
        source_frame, target_frame = rack_frames
        self.source_combo = self._rack_header(source_frame, "抓取来源", self.source_box)
        self.target_combo = self._rack_header(target_frame, "放置目标", self.target_box)
        self.source_grid = RackCanvas(
            source_frame, self.inventory, self.source_box,
            lambda slot: self._select("source", slot),
        )
        self.target_grid = RackCanvas(
            target_frame, self.inventory, self.target_box,
            lambda slot: self._select("target", slot),
        )
        for grid, frame, selected in (
            (self.source_grid, source_frame, self.source_slot.get()),
            (self.target_grid, target_frame, self.target_slot.get()),
        ):
            legend = tk.Frame(frame, background=card)
            legend.pack(side="bottom", pady=(0, 8))
            for text, color in (
                ("● 有管", "#e85468"), ("○ 空槽", muted),
                ("□ 选中", "#2563eb"),
            ):
                tk.Label(
                    legend, text=text, background=card, foreground=color,
                    font=("Sans", 9),
                ).pack(side="left", padx=8)
            grid.pack(fill="both", expand=True, padx=5)
            grid.set_selected(selected)

        # Allocate the action area first. At a small window size only the
        # rack graphics shrink; start/stop, speeds and progress stay visible.
        actions = tk.Frame(center, background=bg)
        actions.pack(side="bottom", fill="x")
        speeds = tk.Frame(
            actions, background=card, highlightbackground=border,
            highlightthickness=1,
        )
        speeds.pack(fill="x", pady=(9, 0))
        self.speed_widgets = []
        for index, (key, label, maximum) in enumerate((
            ("speed_percent", "抓放速度", 30),
            ("observation_speed_percent", "观察速度", 40),
            ("place_servo_speed_percent", "放置伺服", 30),
        )):
            speeds.columnconfigure(index, weight=1, uniform="speed")
            group = tk.Frame(speeds, background=card)
            group.grid(row=0, column=index, sticky="ew", padx=10, pady=8)
            tk.Label(
                group, text=f"{label}  1–{maximum}%", background=card,
                foreground=muted, font=("Sans", 9), anchor="w",
            ).pack(side="left", padx=(0, 8))
            spin = ttk.Spinbox(
                group, values=("配置默认", *range(1, maximum + 1)),
                width=9, textvariable=self.speed_vars[key], font=("Sans", 10),
            )
            spin.pack(side="left", fill="x", expand=True)
            self.speed_widgets.append(spin)
            spin.bind("<Return>", lambda _event: "break")

        controls = tk.Frame(actions, background=bg)
        controls.pack(fill="x", pady=(9, 0))
        tk.Label(
            controls, textvariable=self.target_summary, justify="left", anchor="w",
            foreground=ink, background=bg, font=("Sans", 11, "bold"),
        ).pack(side="left")
        self.stop_button = ttk.Button(
            controls, text="停止", style="Danger.TButton", command=self._stop, state="disabled",
        )
        self.stop_button.pack(side="right", padx=(8, 0))
        self.run_button = ttk.Button(
            controls, text="开始抓放", style="Primary.TButton", command=self._run_sort,
        )
        self.run_button.pack(side="right")
        retry = tk.Frame(actions, background=bg)
        retry.pack(fill="x", pady=(6, 0))
        self.auto_retry_check = tk.Checkbutton(
            retry, text="失败后安全放回、重新观察并重试", variable=self.auto_retry_var,
            background=bg, activebackground=bg, foreground=ink, font=("Sans", 9),
            selectcolor=card, borderwidth=0, highlightthickness=0,
        )
        self.auto_retry_check.pack(side="left")
        tk.Label(
            retry, text="重试上限（0=不限）", background=bg, foreground=muted, font=("Sans", 9),
        ).pack(side="left", padx=(12, 4))
        self.max_retries_spin = ttk.Spinbox(
            retry, from_=0, to=999, width=4, textvariable=self.max_retries_var, font=("Sans", 10),
        )
        self.max_retries_spin.pack(side="left")
        self.place_servo_only_check = tk.Checkbutton(
            actions, text="完整抓取并放置对准后结束（不下降、不松爪、不重试）",
            variable=self.place_servo_only_var, command=self._update_run_mode,
            anchor="w",
            background=bg, activebackground=bg, foreground=ink, font=("Sans", 9),
            selectcolor=card, borderwidth=0, highlightthickness=0,
        )
        self.place_servo_only_check.pack(fill="x", pady=(4, 0), anchor="w")
        grid_mode = tk.Frame(actions, background=bg)
        grid_mode.pack(fill="x", pady=(4, 0))
        tk.Label(grid_mode, text="D415 分割线", background=bg, foreground=ink,
                 font=("Sans", 9)).pack(side="left", padx=(0, 8))
        self.grid_mode_combo = ttk.Combobox(
            grid_mode, textvariable=self.grid_mode_var,
            values=tuple(self.grid_mode_labels), state="readonly", width=17,
        )
        self.grid_mode_combo.pack(side="left")
        self._update_run_mode()
        status = tk.Frame(actions, background=bg)
        status.pack(fill="x", pady=(7, 0))
        self.stage_badge = tk.Label(
            status, textvariable=self.stage, background="#dbeafe", foreground="#1e3a8a",
            font=("Sans", 10, "bold"), padx=9, pady=4,
        )
        self.stage_badge.pack(side="left")
        tk.Label(
            status, text="停止后不再发送后续指令", foreground="#b45309", background=bg, font=("Sans", 9),
        ).pack(side="right")
        racks.pack(fill="both", expand=True)

        self.camera_badges = {}
        for role, label, attribute, color in (
            ("D435", "腕部相机 · D435", "wrist_label", "#38bdf8"),
            ("D415", "侧视相机 · D415", "global_camera_label", "#2dd4bf"),
        ):
            frame = tk.Frame(
                lower, background=navy, highlightbackground=border,
                highlightthickness=1,
            )
            frame.pack(
                side="left", fill="both", expand=True,
                padx=(0, 10) if role == "D435" else 0,
            )
            camera_header = tk.Frame(frame, background=navy)
            camera_header.pack(fill="x")
            tk.Label(
                camera_header, text=label, foreground=color, background=navy,
                font=("Sans", 11, "bold"),
            ).pack(side="left", padx=12, pady=7)
            badge = tk.Label(
                camera_header, text="连接中", foreground="#94a3b8", background=navy, font=("Sans", 9),
            )
            badge.pack(side="right", padx=12)
            self.camera_badges[role] = badge
            view = tk.Label(
                frame, text="正在连接相机…", foreground="#94a3b8", background="#0b1627",
                font=("Sans", 12), anchor="center",
            )
            view.pack(fill="both", expand=True)
            setattr(self, attribute, view)

        log_header = tk.Frame(log_panel, background="#1c3451")
        log_header.pack(fill="x")
        tk.Label(
            log_header, text="执行日志", foreground="#cbd5e1",
            background="#1c3451", font=("Sans", 10, "bold"),
        ).pack(side="left", padx=12, pady=6)
        ttk.Button(log_header, text="复制", command=self._copy_log).pack(
            side="right", padx=6, pady=3,
        )
        ttk.Button(log_header, text="清空", command=self._clear_log).pack(side="right", pady=3)
        tk.Label(
            log_header, textvariable=self.message, anchor="w", width=36,
            foreground="#94a3b8", background="#1c3451", font=("Sans", 9),
        ).pack(side="left", fill="x", expand=True, padx=12)
        log_body = tk.Frame(log_panel, background="#0b1627")
        log_body.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(log_body, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        self.log_text = tk.Text(
            log_body, wrap="word", state="disabled", yscrollcommand=scrollbar.set,
            background="#0b1627", foreground="#cbd5e1", insertbackground="white",
            font=("Monospace", 10), relief="flat", padx=12, pady=6,
        )
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.configure(command=self.log_text.yview)
        for tag, color in (("error", "#fda4af"), ("success", "#86efac"), ("stage", "#7dd3fc")):
            self.log_text.tag_configure(tag, foreground=color)
        self._append_log("GUI 已启动；后台 stdout/stderr 同时保留在启动终端。")
        for sequence, command in (
            ("<Return>", self._run_sort), ("<KeyPress-o>", self._observe),
            ("<KeyPress-h>", self._home),
        ):
            self.root.bind(
                sequence,
                lambda _event, action=command: action()
                if not self.controller.busy else None,
            )
        self.root.bind("<Escape>", lambda _event: self._stop() if self.controller.busy else None)

    def _set_initial_pane_sizes(self) -> None:
        """Prioritize the rack/control area, then fit camera and log panes."""
        # Use the height Tk actually assigned to the paned area.  A fixed lower
        # bound here can put a sash outside the visible window and make the
        # command-line sizing options appear to have no effect.
        height = max(1, self.main_panes.winfo_height())
        upper_height = min(850, max(420, self.control_height))
        log_height = min(450, max(90, self.log_height))

        # The rack is the primary operating area.  If all requested pane sizes
        # do not fit, shrink the debug log first, then the rack only as a last
        # resort, while retaining a usable camera preview.
        separators = 12
        minimum_camera_height = min(240, max(160, height - 420 - 90 - separators))
        available_log_height = (
            height - upper_height - minimum_camera_height - separators
        )
        log_height = max(90, min(log_height, available_log_height))
        if upper_height + log_height + minimum_camera_height + separators > height:
            upper_height = max(
                420,
                height - log_height - minimum_camera_height - separators,
            )
        self.main_panes.sash_place(0, 1, upper_height)
        # Tk computes downstream sash positions during idle layout. Apply
        # the first move before placing the log sash against its new origin.
        self.main_panes.update_idletasks()
        self.main_panes.sash_place(1, 1, height - log_height)

    def _report_initial_geometry(self) -> None:
        """Log requested and effective sizes for operator layout tuning."""
        self.root.update_idletasks()
        # Re-apply once using the final mapped height.  This also handles slow
        # window managers where the earlier delayed callback ran too soon.
        self._set_initial_pane_sizes()
        self.root.update_idletasks()
        pane_height = self.main_panes.winfo_height()
        first_sash_y = self.main_panes.sash_coord(0)[1]
        second_sash_y = self.main_panes.sash_coord(1)[1]
        self._append_log(
            "窗口尺寸：请求 "
            f"{self.window_width}x{self.window_height}，实际 "
            f"{self.root.winfo_width()}x{self.root.winfo_height()}，"
            f"窗口状态={self.root.state()}；"
            f"分区请求：控制区={self.control_height}，日志区={self.log_height}；"
            f"分区实际：控制区约={first_sash_y}，"
            f"相机区约={second_sash_y - first_sash_y}，"
            f"日志区约={pane_height - second_sash_y}。"
        )

    def _rack_header(self, parent, text, variable):
        header = tk.Frame(parent, background="#ffffff")
        header.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(
            header, text=text, font=("Sans", 12, "bold"),
            background="#ffffff", foreground="#172b4d",
        ).pack(side="left")
        combo = ttk.Combobox(
            header,
            textvariable=variable,
            values=BOX_IDS,
            state="readonly",
            width=5,
            font=("Sans", 11),
        )
        combo.pack(side="left", padx=8)
        combo.bind("<<ComboboxSelected>>", lambda _event: self._box_changed())
        return combo

    def _box_changed(self) -> None:
        self.source_grid.redraw()
        self.target_grid.redraw()
        self._refresh_targets()

    def _select(self, side: str, slot: str) -> None:
        if side == "source":
            self.source_slot.set(slot)
        else:
            self.target_slot.set(slot)
        self._refresh_targets()

    def _refresh_targets(self) -> None:
        self.target_summary.set(
            f"抓取目标：Box {self.source_box.get()} {self.source_slot.get()}\n"
            f"放置目标：Box {self.target_box.get()} {self.target_slot.get()}"
        )

    def _set_busy(self, busy: bool) -> None:
        action_state = "disabled" if busy else "normal"
        combo_state = "disabled" if busy else "readonly"
        for button in (
            self.home_button,
            self.observe_button,
            self.run_button,
            self.restore_inventory_button,
        ):
            button.configure(state=action_state)
        self.place_servo_only_check.configure(state=action_state)
        self._update_run_mode(busy=busy)
        for widget in self.speed_widgets:
            widget.configure(state=action_state)
        self.source_combo.configure(state=combo_state)
        self.target_combo.configure(state=combo_state)
        self.grid_mode_combo.configure(state=combo_state)
        self.source_grid.set_enabled(not busy)
        self.target_grid.set_enabled(not busy)
        self.stop_button.configure(state="normal" if busy else "disabled")

    def _update_run_mode(self, *, busy: bool | None = None) -> None:
        """Show the selected endpoint and disable retries for alignment only."""
        if busy is None:
            busy = self.controller.busy
        # --fake must finish the physical placement even if the legacy
        # --place-servo-only switch is also present.
        fake_mode = bool(self.controller.grasp_options.fake)
        align_only = bool(self.place_servo_only_var.get()) and not fake_mode
        retry_state = "disabled" if busy or align_only else "normal"
        self.auto_retry_check.configure(state=retry_state)
        self.max_retries_spin.configure(state=retry_state)
        self.run_button.configure(
            text="开始抓取并对准" if align_only else "开始抓放"
        )

    def _set_stage(self, value: str, tone: str = "info") -> None:
        """Update the stage badge with a compact semantic colour."""
        self.stage.set(str(value))
        if not hasattr(self, "stage_badge"):
            return
        palette = {
            "info": ("#dbeafe", "#1e3a8a"),
            "success": ("#dcfce7", "#166534"),
            "warning": ("#fef3c7", "#92400e"),
            "error": ("#fee2e2", "#991b1b"),
        }
        background, foreground = palette.get(tone, palette["info"])
        self.stage_badge.configure(background=background, foreground=foreground)

    def _start(self, callback) -> None:
        if self._close_pending:
            return
        try:
            self._apply_speed_settings()
            self.controller.set_grid_mode(self.grid_mode_labels[self.grid_mode_var.get()])
            callback()
        except (InventoryError, RuntimeError, ValueError) as error:
            messagebox.showerror("无法执行", str(error), parent=self.root)
            return
        self._set_busy(True)

    def _apply_speed_settings(self) -> None:
        """Read editable speeds before queuing a job, never during motion."""
        values = []
        for variable in self.speed_vars.values():
            text = variable.get().strip()
            if text in ("", "配置默认"):
                values.append(None)
            else:
                try:
                    values.append(int(text))
                except ValueError as error:
                    raise ValueError("速度请输入整数百分比，或选择配置默认") from error
        self.controller.set_speed_options(*values)

    def _home(self) -> None:
        if messagebox.askokcancel(
            "回零位确认",
            "确认机械臂工作区已清空、现场急停可用，并执行六关节全零回位？",
            parent=self.root,
        ):
            self._start(self.controller.start_home)

    def _observe(self) -> None:
        if messagebox.askokcancel(
            "观察位确认",
            "确认机械臂工作区已清空、现场急停可用，并前往配置的观察位？",
            parent=self.root,
        ):
            self._start(self.controller.start_observation)

    def _restore_inventory(self) -> None:
        if not messagebox.askyesno(
            "一键还原库存",
            "这会覆盖当前库存记录，恢复为：\n"
            "盒子01放置001-100，盒子02全部为空。\n\n"
            "该操作不会移动机械臂。确认继续？",
            parent=self.root,
        ):
            return
        try:
            self.inventory.restore_initial()
        except InventoryError as error:
            messagebox.showerror("还原失败", str(error), parent=self.root)
            return
        self.source_grid.redraw()
        self.target_grid.redraw()
        self._set_stage("库存已一键还原", "success")
        self.message.set("库存已恢复初始状态；机械臂和现场试管未被移动")
        self._append_log("库存一键还原：盒01=001-100，盒02=空")

    def _run_sort(self) -> None:
        source_box = self.source_box.get()
        source_slot = self.source_slot.get()
        target_box = self.target_box.get()
        target_slot = self.target_slot.get()
        fake_mode = bool(self.controller.grasp_options.fake)
        align_only = bool(self.place_servo_only_var.get()) and not fake_mode
        try:
            tube_id = self.inventory.validate_move(
                source_box, source_slot, target_box, target_slot
            )
        except InventoryError as error:
            messagebox.showerror("目标无效", str(error), parent=self.root)
            return
        endpoint = (
            "抓取并搬运至放置对准位后直接结束，保持夹持，不下降、不松爪、不重试。"
            if align_only else "完成下降并释放。"
        )
        confirmed = messagebox.askokcancel(
            "执行确认",
            f"将试管 {tube_display_name(tube_id)} 从 Box {source_box} {source_slot}\n"
            f"移动到 Box {target_box} {target_slot}。\n\n"
            f"{endpoint}\n确认工作区已清空，可以开始？",
            parent=self.root,
        )
        if confirmed:
            self._start(
                lambda: self.controller.start_sort(
                    source_box,
                    source_slot,
                    target_box,
                    target_slot,
                    auto_retry_enabled=(
                        False if align_only else bool(self.auto_retry_var.get())
                    ),
                    max_retries=0 if align_only else int(self.max_retries_var.get()),
                    place_servo_only=align_only,
                )
            )

    def _stop(self) -> None:
        self.controller.stop()

    def _tube_query(self) -> None:
        value = simpledialog.askstring(
            "试管查询", "请输入试管编号（001-100）：", parent=self.root
        )
        if value is None:
            return
        try:
            tube_id = normalize_tube_id(value)
            location = self.inventory.find_tube(tube_id)
        except InventoryError as error:
            messagebox.showerror("输入错误", str(error), parent=self.root)
            return
        if location is None:
            messagebox.showinfo("查询结果", f"未记录试管 {tube_id}", parent=self.root)
        else:
            messagebox.showinfo(
                "查询结果",
                f"试管 {tube_id}\n盒子编号：{location[0]}\n位置编码：{location[1]}",
                parent=self.root,
            )

    def _position_query(self) -> None:
        box_value = simpledialog.askstring(
            "位置查询", "请输入盒子编号（01/02）：", parent=self.root
        )
        if box_value is None:
            return
        slot_value = simpledialog.askstring(
            "位置查询", "请输入位置编码（例如 A1、K10）：", parent=self.root
        )
        if slot_value is None:
            return
        try:
            box_id = normalize_box_id(box_value)
            slot = normalize_slot(slot_value)
            tube_id = self.inventory.tube_at(box_id, slot)
        except InventoryError as error:
            messagebox.showerror("输入错误", str(error), parent=self.root)
            return
        text = (
            f"盒子 {box_id} 的 {slot} 为空"
            if tube_id is None
            else (
                f"盒子 {box_id} 的 {slot} 有试管\n"
                f"试管编号：{tube_display_name(tube_id)}"
            )
        )
        messagebox.showinfo("查询结果", text, parent=self.root)

    def _poll_events(self) -> None:
        latest_preview = None
        latest_global_preview = None
        # Bound log work per tick; image rendering and Tk input must not wait
        # for an arbitrarily large stdout backlog.
        deadline = time.monotonic() + 0.008
        for _ in range(200):
            if time.monotonic() >= deadline:
                break
            try:
                kind, payload = self.controller.events.get_nowait()
            except queue.Empty:
                break
            if kind == "stage":
                self._set_stage(str(payload), "info")
                self._append_log(f"[阶段] {payload}")
            elif kind == "status":
                self._apply_status(payload)
            elif kind == "preview":
                latest_preview = payload
            elif kind == "global_preview":
                latest_global_preview = payload
            elif kind == "camera_status":
                self._camera_status[payload["role"]] = payload
            elif kind == "inventory_updated":
                self.source_grid.redraw()
                self.target_grid.redraw()
                summary = payload
                self.message.set(
                    "观察位库存同步：清除%d，恢复%d，未知编号%d"
                    % (
                        summary["cleared"],
                        summary["restored"],
                        summary.get("unknown_added", 0),
                    )
                )
            elif kind == "run_directory":
                self._append_log(f"[结果目录] {payload}")
            elif kind == "log":
                self.message.set(str(payload).splitlines()[-1][:120])
                self._append_log(str(payload))
            elif kind == "completed":
                self._completed(payload)
        if latest_preview is not None:
            try:
                self._show_preview(latest_preview)
            except Exception as error:
                # A display conversion failure must not stop event polling or
                # interfere with the hardware worker's safety/status events.
                self.message.set(f"Wrist Camera 显示失败: {error}")
        if latest_global_preview is not None:
            try:
                self._show_global_preview(latest_global_preview)
            except Exception as error:
                self.message.set(f"D415 显示失败: {error}")
        self._refresh_camera_previews()
        if self._close_pending and not self.controller.busy:
            self.controller.close_camera_preview()
            if self.controller.cameras_closed:
                self.root.destroy()
                return
        self.root.after(self._preview_schedule.next_delay_ms(), self._poll_events)

    def _refresh_camera_previews(self) -> None:
        now = time.monotonic()
        frames = self.controller.previews.latest(now)
        for role, badge in self.camera_badges.items():
            frame = frames.get(role)
            status = self._camera_status.get(role, {})
            if frame is None:
                failed = status.get("connected") is False
                badge.configure(
                    text="连接失败" if failed else "连接中",
                    foreground="#fda4af" if failed else "#94a3b8",
                )
                if failed:
                    label = self.wrist_label if role == "D435" else self.global_camera_label
                    label.configure(
                        text=f"相机暂不可用\n{status.get('reason', '')[:100]}",
                        wraplength=330,
                    )
                continue
            age = max(0.0, now - frame.timestamp)
            live = age <= 0.25 and status.get("connected", True)
            display_times = self._display_times.get(role, ())
            display_fps = (
                (len(display_times) - 1) / max(
                    1e-6, display_times[-1] - display_times[0]
                )
                if len(display_times) >= 2 and now - display_times[-1] < 0.25
                else 0.0
            )
            rates = f"采集 {frame.fps:.1f} · 显示 {display_fps:.1f} Hz"
            if role == "D435" and self._status_values.get("tracking_active"):
                tracking_timestamp = self._status_values.get(
                    "tracking_frame_timestamp_s"
                )
                if tracking_timestamp is not None and now - tracking_timestamp <= 0.25:
                    tracking_fps = self._status_values.get("tracking_fps", 0.0)
                    rates += f" · 跟踪 {tracking_fps:.1f} Hz"
            badge.configure(
                text=(f"{rates} · {age * 1000:.0f} ms" if live
                      else f"画面暂停 · {age:.1f} s"),
                foreground="#6ee7b7" if live else "#fbbf24",
            )
            label = self.wrist_label if role == "D435" else self.global_camera_label
            display_key = (
                frame.timestamp, label.winfo_width(), label.winfo_height(),
            )
            if self._last_preview_displayed.get(role) == display_key:
                continue
            try:
                if role == "D435":
                    self._show_preview(frame.image)
                else:
                    self._show_global_preview(frame.image)
                self._last_preview_displayed[role] = display_key
                self._display_times.setdefault(role, deque(maxlen=30)).append(
                    time.monotonic()
                )
            except Exception as error:
                badge.configure(text="显示异常", foreground="#fda4af")
                self.message.set(f"{role} 显示失败：{error}")

    def _apply_status(self, values) -> None:
        self._status_values.update(values)
        for key, active in self._status_values.items():
            # Hardware status now also carries telemetry such as
            # ``gripper_width_m``. It is useful to retain that value in the
            # status cache, but only the three boolean connection fields have
            # indicator canvases in the sidebar.
            if key not in self.indicators:
                continue
            canvas, item = self.indicators[key]
            canvas.itemconfigure(
                item,
                fill="#00b86b" if self._status_values[key] else "#cbd5e1",
            )

    def _append_log(self, value: str) -> None:
        if self.log_text is None:
            return
        visibility = getattr(self, "_log_visibility", None)
        if visibility is None:
            visibility = self._log_visibility = GuiLogVisibility()
        visibility.hide_diagnostics = bool(self.controller.grasp_options.fake)
        # Direct hook/preload messages also pass this gate; stdout/stderr
        # have already been mirrored in full by the worker's queue writer.
        lines = [line for line in str(value).rstrip().splitlines()
                 if visibility.allow(line)]
        if not lines:
            return
        self.log_text.configure(state="normal")
        text = "\n".join(lines)
        tag = (
            "error" if any(word in text for word in ("失败", "Traceback", "Error:"))
            else "success" if "完成" in text
            else "stage" if "阶段" in text else ""
        )
        self.log_text.insert("end", text + "\n", (tag,) if tag else ())
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > 2000:
            self.log_text.delete("1.0", f"{line_count - 1800}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _copy_log(self) -> None:
        content = self.log_text.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.message.set("执行日志已复制到剪贴板")

    def _show_preview(self, bgr_image) -> None:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        width = max(1, self.wrist_label.winfo_width() - 8)
        height = max(1, self.wrist_label.winfo_height() - 8)
        image.thumbnail((width, height), _IMAGE_RESAMPLING_BILINEAR)
        self._photo = ImageTk.PhotoImage(image)
        self.wrist_label.configure(image=self._photo, text="")

    def _show_global_preview(self, bgr_image) -> None:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        width = max(1, self.global_camera_label.winfo_width() - 8)
        height = max(1, self.global_camera_label.winfo_height() - 8)
        image.thumbnail((width, height), _IMAGE_RESAMPLING_BILINEAR)
        self._global_photo = ImageTk.PhotoImage(image)
        self.global_camera_label.configure(
            image=self._global_photo,
            text="",
        )

    def _completed(self, result) -> None:
        self._apply_status(
            {"connected": False, "arm_enabled": False, "gripper_enabled": False}
        )
        if self._close_pending:
            return
        self._set_busy(False)
        if result.get("place_servo_only"):
            if result["success"]:
                self._set_stage("抓取与放置对准完成", "success")
                self.message.set("保持夹持并停在对准位；任务已结束，未下降或松爪")
            else:
                self._set_stage(
                    "任务已停止" if result["cancelled"] else "执行失败",
                    "warning" if result["cancelled"] else "error",
                )
                self.message.set(str(result["reason"] or "任务已结束，未重试"))
            return
        if result["success"]:
            self._set_stage(f"{result['action']}完成", "success")
            self.message.set("操作成功，库存已按规则更新")
            self.source_grid.redraw()
            self.target_grid.redraw()
            messagebox.showinfo("执行完成", f"{result['action']}成功", parent=self.root)
        elif result["cancelled"]:
            self._set_stage("任务已停止，库存未更新", "warning")
            self.message.set(str(result["reason"] or "操作员已停止当前任务"))
            if not self._close_pending:
                messagebox.showwarning(
                    "任务已停止", "机械臂任务已停止，逻辑库存未更新，请核对现场状态。", parent=self.root
                )
        else:
            self._set_stage("执行失败，库存未更新", "error")
            self.message.set(str(result["reason"] or "未知错误"))
            messagebox.showerror(
                "执行失败",
                f"{result['reason'] or '未知错误'}\n\n库存未更新，请核对现场状态。",
                parent=self.root,
            )

    def _close(self) -> None:
        if not self.controller.busy:
            self._close_pending = True
            self._set_busy(True)
            self.stop_button.configure(state="disabled")
            self.controller.close_camera_preview()
            self._set_stage("正在释放相机并退出", "info")
            return
        if messagebox.askyesno(
            "退出确认",
            "任务仍在执行。退出将停止后续指令并等待资源释放，是否继续？",
            parent=self.root,
        ):
            self._close_pending = True
            self.controller.stop()
            self._set_stage("正在停止并安全退出", "warning")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Piper 试管分拣桌面 GUI")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--inventory", default=str(DEFAULT_INVENTORY_PATH))
    parser.add_argument("--box", type=int, choices=(1, 2), default=None)
    parser.add_argument("--slot", default=None, help="预选抓取槽位，例如 E2")
    parser.add_argument(
        "--place-box", type=int, choices=(1, 2), default=None
    )
    parser.add_argument(
        "--place-slot", default=None, help="预选放置槽位，例如 G3"
    )
    parser.add_argument("--window-width", type=int, default=1100)
    parser.add_argument("--window-height", type=int, default=1300)
    parser.add_argument("--control-height", type=int, default=580)
    parser.add_argument("--log-height", type=int, default=150)
    parser.add_argument(
        "--servo-z",
        type=float,
        default=GUI_SERVO_Z_M,
        help="抓取低位视觉伺服 TCP 高度，单位 m（默认 0.21）",
    )
    parser.add_argument(
        "--servo-start-error-max-px",
        type=float,
        default=GUI_SERVO_START_ERROR_MAX_PX,
        help="抓取低位视觉伺服允许的初始最大误差，单位 px",
    )
    parser.add_argument(
        "--servo-max-steps",
        type=int,
        default=None,
        help="覆盖抓取低位视觉伺服最大校正次数",
    )
    parser.add_argument(
        "--servo-tolerance-px",
        type=float,
        default=None,
        help="覆盖抓取低位视觉伺服及死区验证容差，单位 px",
    )
    parser.add_argument(
        "--servo-xy-step-mm",
        type=float,
        default=None,
        help="覆盖抓取低位视觉伺服单步最大 XY 校正量，单位 mm",
    )
    parser.add_argument(
        "--pre-descent-gripper-width-mm",
        type=float,
        default=None,
        help="XY 对中后收爪至此宽度，停稳复核后才下降，单位 mm",
    )
    parser.add_argument(
        "--servo-gripper-width-mm",
        type=float,
        default=None,
        help="覆盖抓取低位视觉伺服期间的夹爪宽度，单位 mm",
    )
    parser.add_argument(
        "--speed-percent",
        type=int,
        default=None,
        help="覆盖抓取和放置搬运速度，范围 1..30；观察位单独使用观察速度",
    )
    parser.add_argument(
        "--observation-speed-percent",
        type=int,
        default=GUI_OBSERVATION_SPEED_PERCENT,
        help="前往观察位的速度百分比，范围 1..40",
    )
    parser.add_argument(
        "--place-servo-speed-percent",
        type=int,
        default=None,
        help="覆盖 D415/D435 放置分轴视觉伺服速度，范围 1..30",
    )
    parser.add_argument(
        "--grasp-travel-speed-percent",
        type=int,
        default=None,
        help="观察位到抓取高位的运动速度百分比，范围 1..30",
    )
    parser.add_argument(
        "--tracking-method",
        choices=("optical-flow", "tapir"),
        default=None,
        help="抓取高位目标跟踪方法",
    )
    parser.add_argument(
        "--tracking-min-fps",
        type=float,
        default=None,
        help="TAPIR 最低实时帧率门限",
    )
    parser.add_argument(
        "--grasp-descent-mm",
        type=float,
        default=16.0,
        help="抓取对准后的最终垂直下降距离，单位 mm，默认 16",
    )
    parser.add_argument(
        "--grasp-width-mm",
        type=float,
        default=None,
        help="最终抓取闭合宽度，单位 mm",
    )
    parser.add_argument(
        "--grasp-force-n",
        type=float,
        default=None,
        help="仅覆盖抓取闭合力度，单位 N，范围 (0, 3]",
    )
    parser.add_argument(
        "--place-descent-mm",
        type=float,
        default=None,
        help="覆盖放置对准后的最终下降距离，单位 mm",
    )
    parser.add_argument(
        "--place-release-z",
        type=float,
        default=None,
        help="最终放置释放 TCP Z，单位 m",
    )
    parser.add_argument(
        "--place-high-z",
        type=float,
        default=None,
        help="放置前调整姿态的高位 TCP Z，单位 m；开环放置也生效",
    )
    parser.add_argument(
        "--place-approach-z",
        type=float,
        default=GUI_PLACE_APPROACH_Z_M,
        help="放置垂直下降后的 approach TCP Z，单位 m（默认 0.20）",
    )
    parser.add_argument(
        "--servo-z-box-2",
        type=float,
        default=GUI_SERVO_Z_BOX_2_M,
        help="盒2放置低位视觉伺服 TCP 高度，单位 m（默认 0.23）",
    )
    placement_modes = parser.add_mutually_exclusive_group()
    placement_modes.add_argument(
        "--no-place-servo",
        action="store_true",
        help="关闭盒2放置低位视觉伺服，仅使用示教/插值位置",
    )
    placement_modes.add_argument(
        "--side-place-servo",
        action="store_true",
        help="使用 D415 校正 A-K、D435 校正 1-10 的分轴放置伺服",
    )
    parser.add_argument(
        "--place-servo-only", action="store_true",
        help="预选完整抓取并放置对准后结束：不下降、不松爪、不重试",
    )
    parser.add_argument(
        "--fake", action="store_true",
        help="放置时按 D415→D435 尝试；两路均成功使用伺服位置，任一路失败使用保存点位",
    )
    parser.add_argument(
        "--auto-retry",
        action="store_true",
        help=(
            "启动 GUI 的失败自动回退/重试开关；也可在窗口内手动切换"
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="GUI 自动重试次数，0 表示直到成功或人工停止",
    )
    parser.add_argument(
        "--side-place-servo-z",
        type=float,
        default=None,
        help="D415/D435 分轴放置视觉伺服 TCP Z，单位 m",
    )
    parser.add_argument(
        "--d415-grid-mode",
        choices=("fixed", "dynamic"), default=None,
        help="D415 分割线模式；窗口中也可选择固定空架分割或动态识别",
    )
    parser.add_argument(
        "--side-place-tolerance-px",
        type=float,
        default=None,
        help="兼容旧参数；当前 D415 放置对准阈值固定为 1.5 px，并检查稳定性和槽位余量",
    )
    parser.add_argument(
        "--side-place-xy-tolerance-mm",
        type=float,
        default=None,
        help="兼容旧参数；连续放置纠偏不使用 XY 到位容差",
    )
    parser.add_argument(
        "--side-place-z-tolerance-mm",
        type=float,
        default=None,
        help="兼容旧参数；连续放置纠偏不使用 Z 跟随容差",
    )
    parser.add_argument(
        "--place-entry-projection",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "开启/关闭放置入口高度模块（向上探测及分段下降检查）；"
            "需 --side-place-servo；省略时沿用 YAML 配置"
        ),
    )
    add_placement_perception_arguments(parser)
    return parser


def main() -> int:
    parser = build_parser()
    arguments = parser.parse_args()
    if any(value is not None for value in (
        arguments.place_entry_projection, arguments.side_place_xy_tolerance_mm,
        arguments.side_place_z_tolerance_mm,
    )) and not arguments.side_place_servo:
        parser.error("放置入口高度或 XY/Z 容差参数需 --side-place-servo")
    try:
        apply_placement_perception_overrides(load_config(arguments.config), arguments)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    root = tk.Tk()
    try:
        inventory = InventoryStore(arguments.inventory)
    except InventoryError as error:
        root.withdraw()
        messagebox.showerror("库存文件错误", str(error), parent=root)
        root.destroy()
        return 1
    try:
        source_box = normalize_box_id(
            "01" if arguments.box is None else arguments.box
        )
        source_slot = normalize_slot(
            "A1" if arguments.slot is None else arguments.slot
        )
        target_box = normalize_box_id(
            "02" if arguments.place_box is None else arguments.place_box
        )
        target_slot = normalize_slot(
            "A1" if arguments.place_slot is None else arguments.place_slot
        )
    except InventoryError as error:
        root.withdraw()
        messagebox.showerror("启动参数错误", str(error), parent=root)
        root.destroy()
        return 1
    TubeSorterApp(
        root,
        inventory,
        Path(arguments.config),
        window_width=arguments.window_width,
        window_height=arguments.window_height,
        control_height=arguments.control_height,
        log_height=arguments.log_height,
        grasp_options=GuiGraspOptions(
            servo_z=arguments.servo_z,
            servo_start_error_max_px=arguments.servo_start_error_max_px,
            servo_max_steps=arguments.servo_max_steps,
            servo_tolerance_px=arguments.servo_tolerance_px,
            servo_xy_step_mm=arguments.servo_xy_step_mm,
            servo_gripper_width_mm=arguments.servo_gripper_width_mm,
            pre_descent_gripper_width_mm=arguments.pre_descent_gripper_width_mm,
            speed_percent=arguments.speed_percent,
            observation_speed_percent=arguments.observation_speed_percent,
            place_servo_speed_percent=arguments.place_servo_speed_percent,
            grasp_travel_speed_percent=(
                arguments.grasp_travel_speed_percent
            ),
            tracking_method=arguments.tracking_method,
            tracking_min_fps=arguments.tracking_min_fps,
            grasp_descent_mm=arguments.grasp_descent_mm,
            grasp_width_mm=arguments.grasp_width_mm,
            grasp_force_n=arguments.grasp_force_n,
            place_descent_mm=arguments.place_descent_mm,
            place_release_z=arguments.place_release_z,
            place_high_z=arguments.place_high_z,
            place_approach_z=arguments.place_approach_z,
            servo_z_box_2=arguments.servo_z_box_2,
            side_place_servo_z=arguments.side_place_servo_z,
            side_place_tolerance_px=arguments.side_place_tolerance_px,
            d415_grid_mode=arguments.d415_grid_mode,
            place_perception=arguments.place_perception,
            place_wrist_model=arguments.place_wrist_model,
            place_side_model=arguments.place_side_model,
            place_grid_backend=arguments.place_grid_backend,
            place_tube_backend=arguments.place_tube_backend,
            place_deeplsd_checkpoint=arguments.place_deeplsd_checkpoint,
            place_deeplsd_repo=arguments.place_deeplsd_repo,
            place_perception_device=arguments.place_perception_device,
            place_grid_device=arguments.place_grid_device,
            place_min_confidence=arguments.place_min_confidence,
            place_max_inference_ms=arguments.place_max_inference_ms,
            side_place_xy_tolerance_mm=arguments.side_place_xy_tolerance_mm,
            side_place_z_tolerance_mm=arguments.side_place_z_tolerance_mm,
            place_entry_projection=arguments.place_entry_projection,
            no_place_servo=arguments.no_place_servo,
            side_place_servo=arguments.side_place_servo,
            auto_retry_enabled=arguments.auto_retry,
            max_retries=arguments.max_retries,
            place_servo_only=arguments.place_servo_only,
            fake=arguments.fake,
        ),
        source_box=source_box,
        source_slot=source_slot,
        target_box=target_box,
        target_slot=target_slot,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
