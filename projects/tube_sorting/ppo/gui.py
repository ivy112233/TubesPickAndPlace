"""Grid02 operator console."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageTk

from wrist_tube_sorter.rack_canvas import ROWS, RackCanvas
from wrist_tube_sorter.workflow.config import Config, DEFAULT_ROOT

MODES = {
    "check": "离线检查",
    "single": "实机 · 抓放并按压",
    "pick": "实机 · 只抓取并保持",
    "inventory": "实机 · 更新库存",
}
NOTES = {
    "check": "用录制数据预演抓放和按压路径，不连接设备。孔位占用需现场核实。",
    "single": "对孔后原位松爪，自由落管。抬升后按压至 Z 236 mm。无二次确认，无法验证入孔。\n请先核实管高、空爪、源孔有管、目标孔为空、双架开盖、路径净空、人员隔离及急停可用。",
    "pick": "仍需核实目标孔为空。抬升后保持夹持，请在场接管，不会自动放置。",
    "inventory": "确认后可能移动至观察位 3，拍摄两架共 200 孔，不操作夹爪。",
}
RESULTS = {
    "check": ("offline_passed", "离线轨迹检查通过，未连接设备。"),
    "single": ("single_completed", "已原位松爪、按压一次并抬升张爪，请现场核实入孔和落座。"),
    "pick": ("pick_completed", "已抬升并请求保持夹持，请立即现场接管。"),
    "inventory": ("inventory_completed", "双架库存已更新，未执行抓放。"),
}
SLOTS = {f"{row}{col}" for row in ROWS for col in range(1, 11)}


def available_slots(rack: str) -> set[str]:
    """Selection only. ppo.slots.select revalidates every request."""
    return {f"{row}{col}" for row in ROWS[1:-1] for col in range(2, 10)}


def start_process(project: Path, mode: str, pair: tuple[str, str]) -> subprocess.Popen:
    pythonpath = os.pathsep.join(map(str, (project / "src", project.parent, project)))
    if mode == "prepare":
        parent = str(os.getpid())
        return subprocess.Popen(
            [sys.executable, "-u", "-m", "ppo.grid_station", "--gui-parent", parent],
            cwd=project, env=dict(os.environ, PYTHONPATH=pythonpath, PPO_GRID02_START=parent),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
    if mode not in MODES and mode != "model":
        raise ValueError("未知运行模式")
    args = [sys.executable, "-u", "-m", "ppo", mode]
    if mode not in ("inventory", "model"):
        source, dest = pair
        if any(name[:1] != rack or name[1:] not in available_slots(rack)
               for rack, name in zip("AB", pair)):
            raise ValueError("请选择 A 架源孔和 B 架目标孔中的可用孔位")
        args.extend(["--source", source, "--dest", dest])
    if mode not in ("check", "model"):
        args.extend(["--gui-parent", str(os.getpid())])
    env = dict(os.environ, PYTHONPATH=pythonpath)
    if mode == "single":
        args.append("--press")
        env["PPO_GUI_SINGLE"] = " ".join(pair) + " PRESS"
    # Keep Torch, signal handling, stdout redirection and device ownership in the runner.
    return subprocess.Popen(
        args, cwd=project, env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )


def read_output(process: subprocess.Popen, events: Queue) -> None:
    with process.stdout as stream:
        for line in stream:
            events.put(line.rstrip())
    events.put(process.wait())


def read_inventory(out: Path) -> dict:
    racks = json.loads((out / "inventory.json").read_text())
    for rack in "AB":
        if not isinstance(racks[rack], dict) or set(racks[rack]) != SLOTS or any(
                value is not None and type(value) is not bool for value in racks[rack].values()):
            raise ValueError("库存记录不完整")
    # A pre-motion observation cannot establish where a manipulated tube ended up.
    if (out / "live.jsonl").exists():
        operator = json.loads((out / "operator.json").read_text())
        count = 1 if operator["mode"] == "pick" else 2
        for name in operator["pair"][:count]:
            racks[name[0]][name[1:]] = None
    return racks


def result_text(out: Path, mode: str, pair: tuple[str, str]) -> str:
    data = json.loads((out / "complete.json").read_text())
    status, message = RESULTS[mode]
    if mode == "check" and data["status"] == "model_checked":
        status = "model_checked"
        message = f"模型自检通过，共 {data['steps']} 组样例。未验证轨迹，未连接设备。"
    if (data["status"] != status or (mode != "inventory" and data["pair"] != list(pair))
            or (mode == "check" and data["hardware_opened"] is not False)
            or (out / "failure.txt").exists()):
        raise ValueError("完成记录与本次任务不一致")
    if mode == "inventory":
        read_inventory(out)
    if mode == "single" and data.get("press_executed") is not True:
        raise ValueError("未核实放置后的按压动作")
    return message


class PpoApplication:
    def __init__(self, root: tk.Tk, project: Path, *, physical: bool = False):
        self.auto_prepare = physical
        self.ready = False
        self.station_error = ""
        self.modes, self.notes = MODES.copy(), NOTES.copy()
        self.model_only = not physical and not (project / "ppo/reference/A/arm_state.csv").is_file()
        if self.model_only:
            self.modes = {"check": "离线模型自检"}
            self.notes["check"] = "缺少 A 臂视觉参考。仅用 AG4 → BE4 固定样例检查权重，不能验证轨迹或运行实机。"
        if self.auto_prepare:
            del self.modes["check"]
            for mode in ("single", "pick"):
                self.notes[mode] = "使用本次库存，架体或试管移动后请先更新库存。\n" + self.notes[mode]
            self.notes["inventory"] = "在观察位 3 重新拍摄双架，刷新 200 个孔位，不执行抓放。"
        self.root = root
        self.project = project
        self.events = Queue()
        self.process = None
        self.stopping = self.closing = False
        self.out = None
        self.photos = {}
        self.inventory_key = None
        self.mode = "single" if physical else "check"
        self.pair = ("A", "B") if self.auto_prepare else ("AG4", "BE4")
        self.status = tk.StringVar(value="就绪 · 请点击两架上的圆孔选择位置")
        self.selection = tk.StringVar()
        self.note = tk.StringVar()
        self.inventory_time = tk.StringVar(value="尚无实机库存 · 可选择「实机 · 更新库存」")
        root.title("Piper V4 · PPO 试管抓放")
        width = min(1120, root.winfo_screenwidth() - 40)
        height = min(940, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}")
        root.minsize(min(width, 840), min(height, 630))
        root.configure(bg="#eef2f7")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#eef2f7")
        style.configure("TLabel", background="#eef2f7", foreground="#253247", font=("Sans", 11))
        style.configure("TButton", padding=(14, 9), font=("Sans", 11, "bold"), foreground="white")
        for name, color in (("Run", "#1d4ed8"), ("Stop", "#b42331")):
            style.configure(name + ".TButton", background=color)
            style.map(name + ".TButton", background=[("disabled", "#cbd5e1"), ("active", "#334155")])

        header = tk.Frame(root, bg="#10243d", padx=20, pady=12)
        header.pack(fill="x")
        tk.Label(header, text="PPO 试管抓放", font=("Sans", 18, "bold"),
                 bg="#10243d", fg="white").pack(side="left")
        title = "Piper V4    /    Grid02    /    双架内圈 8×8    /    按孔位自动转腕"
        tk.Label(header, text=title, font=("Sans", 11),
                 bg="#10243d", fg="#bfdbfe").pack(side="right")
        main = ttk.Frame(root, padding=(16, 10))
        main.pack(fill="both", expand=True)
        main.columnconfigure((0, 1), weight=1, uniform="racks")
        main.rowconfigure(2, weight=3)
        main.rowconfigure(5, weight=2)
        controls = ttk.Frame(main)
        controls.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.combo = ttk.Combobox(controls, values=tuple(self.modes.values()), width=20,
                                  state="readonly", font=("Sans", 11))
        self.combo.set(self.modes[self.mode])
        self.combo.bind("<<ComboboxSelected>>", self.change_mode)
        self.combo.pack(side="left")
        ttk.Label(controls, textvariable=self.selection, font=("Sans", 15, "bold")).pack(side="left", padx=20)
        self.stop_button = ttk.Button(controls, text="停止", style="Stop.TButton",
                                      command=self.stop, state="disabled")
        self.stop_button.pack(side="right")
        self.run_button = ttk.Button(controls, style="Run.TButton", command=self.start)
        self.run_button.pack(side="right", padx=8)
        self.grids = {}
        self.counts = {}
        for col, (rack, title) in enumerate((("A", "源孔 · A 架"), ("B", "目标孔 · B 架"))):
            bar = ttk.Frame(main)
            bar.grid(row=1, column=col, sticky="ew", padx=6, pady=(10, 4))
            ttk.Label(bar, text=title, font=("Sans", 12, "bold")).pack(side="left")
            hover_text = tk.StringVar()
            ttk.Label(bar, textvariable=hover_text, foreground="#164b9a").pack(side="left", padx=8)
            self.counts[rack] = tk.StringVar(value="100 待确认")
            ttk.Label(bar, textvariable=self.counts[rack]).pack(side="right")
            canvas = RackCanvas(main, self.pair[col][1:], lambda slot, r=rack: self.choose(r, slot),
                                hover_text=hover_text)
            canvas.grid(row=2, column=col, sticky="nsew", padx=(0, 6) if col == 0 else (6, 0))
            self.grids[rack] = canvas
        details = ttk.Frame(main)
        details.grid(row=3, column=0, columnspan=2, sticky="ew", pady=6)
        legend = ttk.Frame(details)
        legend.pack(fill="x")
        for text, color in (("● 有管", "#ca3047"), ("○ 空槽", "#334155"),
                            ("● 待确认", "#74849b"), ("□ 选中", "#2563eb")):
            ttk.Label(legend, text=text, foreground=color).pack(side="left", padx=(0, 14))
        ttk.Label(legend, textvariable=self.inventory_time).pack(side="right")
        self.note_label = ttk.Label(details, textvariable=self.note, wraplength=800)
        self.note_label.pack(anchor="w", pady=(4, 0))
        ttk.Label(main, textvariable=self.status, foreground="#164b9a", font=("Sans", 11, "bold"),
                  wraplength=800).grid(row=4, column=0, columnspan=2, sticky="w", pady=(0, 6))

        lower = ttk.Frame(main)
        lower.grid(row=5, column=0, columnspan=2, sticky="nsew")
        lower.columnconfigure((0, 1), weight=1, uniform="pictures")
        lower.columnconfigure(2, weight=2, uniform="pictures")
        lower.rowconfigure(1, weight=1)
        self.previews = {}
        self.headings = []
        for col, title in enumerate(("腕部 D435", "侧面 D415", "运行日志")):
            heading = ttk.Label(lower, text=title)
            heading.grid(row=0, column=col, sticky="w", pady=4)
            self.headings.append(heading)
            if col < 2:
                panel = tk.Frame(lower, bg="#14263d")
                panel.grid(row=1, column=col, sticky="nsew", padx=(0, 6))
                view = tk.Label(panel, text="尚无图像", bg="#14263d", fg="#cbd5e1")
                view.place(relwidth=1, relheight=1)
                view.bind("<Configure>", lambda _: self.refresh_images())
                self.previews[col] = view
        self.log = ScrolledText(lower, state="disabled", wrap="word", height=5, width=30,
                                relief="flat", padx=10, pady=8, bg="#14263d", fg="#f1f5f9")
        self.log.grid(row=1, column=2, sticky="nsew")
        self.change_mode()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.stop())
        root.after(100, self.poll)
        if self.auto_prepare:
            self.prepare()
        elif self.model_only:
            self.status.set("准备就绪 · 仅检查模型输入和输出")
            self.inventory_time.set("未连接设备")
            self.set_busy(False)
        else:
            runs = project / "ppo" / "runs"
            latest = max((p.parent for p in runs.glob("*/inventory.json")
                          if p.parent.name.endswith(("_single", "_pick", "_inventory"))), default=None)
            if latest:
                self.refresh_inventory(latest)

    def prepare(self) -> None:
        if self.process is not None or not self.auto_prepare:
            return
        self.stopping = self.ready = False
        self.station_error = ""
        self.out = self.inventory_key = None
        self.photos.clear()
        self.combo.current(0)
        for rack, grid in self.grids.items():
            grid.selected = ""
            grid.occupancy = {}
            grid.redraw()
            self.counts[rack].set("100 待确认")
        self.inventory_time.set("正在获取现场库存")
        self.change_mode()
        self.set_busy(True)
        self.status.set("正在核验工位参考，通过后空爪将调至 10 mm，按需以 10% 速度回观察位 3")
        try:
            self.process = start_process(self.project, "prepare", self.pair)
        except OSError as exc:
            self.finish(1)
            self.status.set(f"启动失败 · {exc}")
            return
        Thread(target=read_output, args=(self.process, self.events), daemon=True).start()

    def change_mode(self, event=None) -> None:
        if self.process is not None and not self.ready:
            return
        self.mode = tuple(self.modes)[self.combo.current()]
        self.note_label.configure(foreground="#a03912" if self.mode == "single" else "#253247")
        self.note.set(self.notes[self.mode])
        self.run_button.configure(text={"check": "开始模型自检" if self.model_only else "开始离线检查", "pick": "实机抓取并保持",
                                        "inventory": "更新实机库存",
                                        "single": "开始抓放并按压"}[self.mode])
        self.update_selection()

    def choose(self, rack: str, slot: str) -> None:
        if self.model_only:
            return
        canvas = self.grids[rack]
        if (self.auto_prepare or self.process is not None) and not self.ready:
            return
        if slot not in available_slots(rack):
            self.note.set(f"{rack}{slot} 为外圈孔位，抓放范围为两架各自的内圈 8×8。已保留原选择。"
                          + ("\n" + self.notes["single"] if self.mode == "single" else ""))
            return
        if self.auto_prepare and canvas.occupancy.get(slot) is not (rack == "A"):
            self.status.set("请选择 A 架已确认有管的孔位和 B 架已确认的空孔")
            return
        self.note.set(self.notes[self.mode])
        canvas.selected = slot
        canvas.redraw()
        self.update_selection()

    def update_selection(self) -> None:
        self.pair = ("A" + self.grids["A"].selected, "B" + self.grids["B"].selected)
        labels = [name if len(name) > 1 else name + "—" for name in self.pair]
        self.selection.set("A + B 全架" if self.mode == "inventory" else "   →   ".join(labels))
        if self.ready:
            selected = all(len(name) > 1 for name in self.pair)
            enabled = self.mode == "inventory" or selected
            self.run_button.configure(state="normal" if enabled else "disabled")
            self.status.set("工作站已就绪" if enabled else "库存与 PPO 已就绪，请选择 A 架源孔和 B 架空孔")
            return
        self.out = None
        self.photos.clear()
        for col, view in self.previews.items():
            camera = ("腕部 D435", "侧面 D415")[col]
            suffix = " · 基准 AG4 → BE4" if self.mode == "check" else " · 本次抓拍"
            self.headings[col].configure(text=camera + suffix)
            view.configure(image="", text="尚无图像")

    def write(self, line: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def set_busy(self, busy: bool) -> None:
        self.combo.configure(state="disabled" if busy else "readonly")
        self.run_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if busy else "disabled")
        for grid in self.grids.values():
            grid.enabled = not busy and not self.model_only

    def start(self) -> None:
        if self.auto_prepare:
            if self.process is None:
                self.prepare()
            elif self.ready and not self.stopping:
                self.send_selection()
            return
        if self.process is not None:
            return
        self.note.set(self.notes[self.mode])
        self.update_selection()
        try:
            args = (self.project, "model" if self.model_only else self.mode, self.pair)
            self.process = start_process(*args)
        except (OSError, ValueError) as exc:
            self.status.set(f"启动失败 · {exc}")
            return
        self.stopping = False
        self.set_busy(True)
        self.write(f"—— {self.modes[self.mode]} · {self.selection.get()} ——")
        if self.mode == "single":
            action = "抓放并按压"
            self.status.set(f"{self.selection.get()} · 正在预演，检查通过后自动开始{action}")
        elif self.model_only:
            self.status.set("正在离线检查模型输出")
        elif self.mode == "check":
            self.status.set("正在离线预演 · 仅显示基准录制图像")
        else:
            self.status.set("正在离线预演 · 通过后将弹出实机确认")
        Thread(target=read_output, args=(self.process, self.events), daemon=True).start()

    def send_selection(self) -> None:
        if not self.ready or self.out is None or self.stopping:
            return
        if self.mode != "inventory" and any(
            name[1:] not in available_slots(rack)
            or self.grids[rack].occupancy.get(name[1:]) is not (rack == "A")
            for rack, name in zip("AB", self.pair)
        ):
            return
        request = [self.out.name, self.mode]
        if self.mode != "inventory":
            request.extend(self.pair)
        self.ready = False
        self.set_busy(True)
        self.status.set({"inventory": "正在刷新双架库存", "single": "使用本次库存，现场路径检查通过后自动开始抓放并按压",
                         "pick": "使用本次库存，等待只抓取确认"}[self.mode])
        self.update_selection()
        try:
            self.process.stdin.write(" ".join(request) + "\n")
            self.process.stdin.flush()
        except (OSError, ValueError) as exc:
            self.write(f"工作站通信失败 · {exc}")
            self.stop()

    def stop(self) -> None:
        if self.process is not None and not self.stopping:
            self.stopping = True
            self.ready = False
            self.set_busy(True)
            self.stop_button.configure(state="disabled")
            self.status.set("已请求停止，等待执行进程退出。紧急情况请使用硬件急停。")
            # After operator approval deploy.manual handles SIGTERM and requests a hold.
            self.process.terminate()

    def close(self) -> None:
        if self.process is None:
            self.root.destroy()
        else:
            self.closing = True
            self.stop()

    def refresh_inventory(self, out: Path) -> None:
        path = out / "inventory.json"
        key = (out, (out / "live.jsonl").exists())
        if key == self.inventory_key or not path.is_file():
            return
        try:
            racks = read_inventory(out)
            stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.write(f"库存读取失败 · {exc}")
            return
        self.inventory_key = key
        for rack, grid in self.grids.items():
            grid.occupancy = racks[rack]
            grid.redraw()
            values = list(grid.occupancy.values())
            self.counts[rack].set(f"{values.count(True)} 有管   {values.count(False)} 空槽   "
                                  f"{values.count(None)} 待确认")
        self.inventory_time.set(f"上次实机观测  {stamp}" + (" · 操作孔待复核" if key[1] else ""))

    def refresh_images(self) -> None:
        if self.out is None:
            return
        if self.mode != "check":
            self.refresh_inventory(self.out)
        folder = self.out / "offline" if self.mode == "check" else self.out
        for col, patterns in enumerate((("*_wrist.png", "*_mark.png"), ("*_side.png",))):
            view = self.previews[col]
            size = (view.winfo_width(), view.winfo_height())
            if min(size) < 2:
                continue
            try:
                path = max((p for pat in patterns for p in folder.glob(pat)),
                           key=lambda p: p.stat().st_mtime_ns, default=None)
                if path is None or self.photos.get(col, ())[:2] == (path, size):
                    continue
                with Image.open(path) as image:
                    image.thumbnail(size)
                    photo = ImageTk.PhotoImage(image)
            except OSError:
                continue  # A capture may still be in the process of being written.
            self.photos[col] = (path, size, photo)
            view.configure(image=photo, text="")

    def finish(self, code: int) -> None:
        self.ready = False
        self.process = None
        self.set_busy(False)
        if self.auto_prepare:
            self.combo.configure(state="disabled")
            if self.inventory_key is None:
                self.inventory_time.set("本次未获取现场库存")
            self.run_button.configure(text="重新准备并回观察位")
            for grid in self.grids.values():
                grid.enabled = False
        if self.stopping:
            text = "执行进程已退出，已请求停止"
        elif code != 0 or self.out is None:
            text = self.station_error or "未完成，请查看运行日志"
        else:
            try:
                text = result_text(self.out, self.mode, self.pair)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.write(str(exc))
                text = "无法核实完成记录"
            else:
                self.status.set(self.selection.get() + " · " + text)
                return
        if self.mode != "check":
            if self.out is None or self.inventory_key is None or self.inventory_key[0] != self.out:
                text += "，本次库存未更新"
            text += "，请核实机械臂和夹持状态"
        self.status.set(self.selection.get() + " · " + text)

    def poll(self) -> None:
        while True:
            try:
                event = self.events.get_nowait()
            except Empty:
                break
            if isinstance(event, int):
                self.refresh_images()
                self.finish(event)
                if self.closing:
                    self.root.destroy()
                    return
                break
            self.write(event)
            if self.out is None and event.startswith(str(self.project / "ppo" / "runs") + "/"):
                self.out = Path(event)
            if self.auto_prepare and not self.stopping:
                if event.startswith("[工作站停止]"):
                    self.station_error = event
                    self.ready = False
                    self.set_busy(True)
                if event.startswith("[准备]"):
                    self.status.set(event)
                if self.out is not None and event == f"GRID02_READY {self.out.name}":
                    self.refresh_images()
                    if self.inventory_key != (self.out, False):
                        self.write("未读取到本次库存，停止准备")
                        self.stop()
                        continue
                    self.ready = True
                    for grid in self.grids.values():
                        grid.selected = ""
                        grid.redraw()
                    self.combo.current(0)
                    self.set_busy(False)
                    self.stop_button.configure(state="normal")
                    self.change_mode()
            if not self.stopping and event.startswith(("[PPO ", "[V4]", "当前法兰", "回位路径", "已经在观察位", "试管臂 ")):
                if event.startswith("试管臂 ") and self.mode != "single":
                    self.status.set("等待现场口令确认 · 取消确认将结束本次任务")
                else:
                    self.status.set(event)
        if self.process is not None:
            self.refresh_images()
        self.root.after(200, self.poll)


def launch(config: Config, *, backend: str = "simulation") -> None:
    if config.sources.get("profile") != str(DEFAULT_ROOT / "config/run_profile.yaml"):
        raise ValueError("PPO 使用已标定的固定工位配置，不接受自定义配置")
    root = tk.Tk()
    PpoApplication(root, config.root, physical=backend == "physical")
    root.mainloop()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Grid02 直指版 PPO，默认离线。旧扫码界面请从 tube_sorting 运行 ./scripts/run_visual_servo.sh。")
    parser.add_argument("--physical", action="store_true", help="参考核验通过后自动调爪，按需回观察位 3 并更新库存")
    parser.add_argument("--grid02", action="store_true", help="兼容原 Grid02 启动命令")
    args = parser.parse_args(argv)
    launch(Config.load(), backend="physical" if args.physical else "simulation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
