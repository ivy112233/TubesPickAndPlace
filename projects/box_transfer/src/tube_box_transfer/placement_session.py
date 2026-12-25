"""Operator-paced collection of the numbered white-table demonstrations."""
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import signal
from threading import Thread
import tkinter as tk
from tkinter import messagebox, ttk

from .hardware.expert_stop import ExpertStop, ExpertStopped


COLORS = {"red": "红", "green": "绿", "yellow": "黄", None: "自动识别"}
WEIGHTS = {"light": "轻", "medium": "中", "heavy": "重", None: "自由采集"}
SIDES = {"右侧": "right", "左侧": "left"}


@dataclass
class Attempt:
    trial: dict
    complete: bool
    status: str
    mass_g: float | None
    side: str


def read_progress(directory: Path) -> dict[int, Attempt]:
    """Recover progress from recorder evidence, including saves before a stopped home."""
    latest = {}
    for manifest in sorted(directory.glob("*/episode.json")):
        episode = json.loads(manifest.read_text())
        trial = episode.get("collection_trial")
        if not trial or not trial.get("trial"):
            continue
        number = trial["trial"]
        if number in latest and latest[number].complete:
            continue
        folder = manifest.parent
        def read_optional(name):
            try:
                return json.loads((folder / name).read_text())
            except FileNotFoundError:
                return {}
        result = read_optional("result.json")
        complete = (result.get("outcome") == "success"
                    and result.get("box_color") == trial["color"]
                    and read_optional("capture.json").get("complete") is True
                    and (folder/"placement_mark/bbox.json").is_file())
        if complete:
            status = "已采" if result.get("home", {}).get("status") == "complete" else "已采 · 回零未确认"
        elif result.get("outcome") == "color_mismatch":
            status = "待重采 · 颜色不符"
        else:
            status = "待重采 · 未完整"
        latest[number] = Attempt(trial, complete, status, episode.get("mass_g"),
                                 episode["parameters"]["side"])
    return latest


def numeric_config(x, push, mass, bounds):
    try:
        values = [float(x), float(push)]
        grams = float(mass) if mass.strip() else None
    except ValueError as exc:
        raise ValueError("位置、推距及选填的质量需要填写数字") from exc
    for value, (low, high), label in zip(values, bounds, ("X", "推距")):
        if not low <= value <= high:
            raise ValueError(f"{label} 超出示教范围 {low:.2f} 至 {high:.2f} mm")
    if grams is not None and (not math.isfinite(grams) or grams <= 0):
        raise ValueError("实测总质量须为有限正数")
    return values[0], values[1], grams


class PlacementPanel:
    def __init__(self, root, trials, directory, preferred, side, mass, bounds, collect, home,
                 *, cycle_progress=None, preview=False, release=None, startup=None):
        self.root, self.directory, self.bounds, self.collect = root, directory, bounds, collect
        self.paired = cycle_progress is not None
        self.preview = preview
        self.starting = self.paired and not preview and startup is not None
        self.release = release if self.paired and not preview else None
        self.releasing = False
        self.handover = self.release_button = None
        self.read_progress = cycle_progress if self.paired else lambda: read_progress(directory)
        self.home = home
        self.homing = False
        self.plan = {t["trial"]: t for t in trials}
        self.worker = self.control = self.selected = None
        self.progress = {}
        self.messages = SimpleQueue()
        self.closing = False
        self.interrupted = False
        self.heading = "白桌放盒"
        if self.paired:
            self.heading = "白桌放盒与取盒 · " + ("离线预检" if preview else "配对采集")
        root.title(f"Piper X · {self.heading}")
        outer = ttk.Frame(root, padding=14)
        outer.pack(fill="both", expand=True)
        self.summary = tk.StringVar()
        header = ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(header, textvariable=self.summary, font=("Sans", 15, "bold")).pack(side="left")
        if self.paired:
            self.number = ttk.Combobox(header, values=[f"{n:02d}" for n in self.plan], width=5, state="readonly")
            self.number.pack(side="right")
            self.number.bind("<<ComboboxSelected>>", self.jump)
            ttk.Label(header, text="选择编号").pack(side="right", padx=6)
            self.bar = ttk.Progressbar(outer, maximum=len(trials))
            self.bar.pack(fill="x", pady=(6, 2))
        self.quotas = tk.StringVar()
        ttk.Label(outer, textvariable=self.quotas).pack(anchor="w", pady=(4, 0))
        table = ttk.Frame(outer)
        table.pack(fill="both", expand=True, pady=8)
        columns = ("编号", "状态", "颜色", "重量档", "松爪 X (mm)", "推距 (mm)", "实测质量 (g)")
        if self.paired:
            columns += ("格号", "用途")
        self.tree = ttk.Treeview(table, columns=columns, show="headings", selectmode="browse", height=13)
        for col, width in zip(columns, (55, 160, 70, 72, 118, 100, 110, 68, 65)):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=width, anchor="center", stretch=True)
        scroll = ttk.Scrollbar(table, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.tag_configure("done", foreground="#276344")
        self.tree.tag_configure("retry", foreground="#9c4512")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        self.title = tk.StringVar()
        selection = ttk.Frame(outer)
        selection.pack(fill="x", pady=(2, 4))
        if self.paired:
            self.swatch = tk.Label(selection, width=3)
            self.swatch.pack(side="left", padx=(0, 8))
        ttk.Label(selection, textvariable=self.title, font=("Sans", 13, "bold")).pack(side="left")
        hint = ("按编号选行，选择实际取盒的左侧或右侧盒座。点位随计划锁定，重量档由人工核对。"
                if self.paired else "选择待采行可更换编号、颜色和重量档。核对实物后，可调整本条参数。")
        ttk.Label(outer, text=hint).pack(anchor="w")
        fields = ttk.Frame(outer)
        fields.pack(fill="x", pady=8)
        self.side = tk.StringVar(value="右侧" if side == "right" else "左侧")
        self.preferred_side = self.side.get()
        self.x, self.push, self.mass = (tk.StringVar() for _ in range(3))
        self.inputs = []
        for col, (text, var) in enumerate((("盒座", self.side), ("松爪 X (mm)", self.x),
                                           ("推距 (mm)", self.push), ("实测总质量 (g，可空)", self.mass))):
            ttk.Label(fields, text=text).grid(row=0, column=col, sticky="w")
            widget = (ttk.Combobox(fields, textvariable=var, values=list(SIDES), width=8, state="readonly")
                      if var is self.side else ttk.Entry(fields, textvariable=var, width=16))
            widget.grid(row=1, column=col, padx=(0, 10))
            self.inputs.append(widget)
        initial = "等待确认。请将所选盒子放入对应盒座，清出白桌目标区。"
        if self.paired:
            self.inputs[0].bind("<<ComboboxSelected>>", self.select_side)
            initial = ("仅计算轨迹，不连接设备，不写采集数据。" if preview else
                       "空爪在 P5 时先回零，其他起点直接 MoveJ 到 P0。请确认手已离开、路径净空。")
        self.status = tk.StringVar(value=initial)
        ttk.Label(outer, textvariable=self.status, wraplength=720).pack(anchor="w", pady=(0, 8))
        actions = ttk.Frame(outer)
        actions.pack(fill="x")
        if self.release:
            self.release_button = ttk.Button(actions, text="已托稳盒子 · Enter 松爪",
                                             state="disabled", command=self.start_release)
            self.release_button.pack(side="left", padx=(0, 10), ipady=8)
            # No global Enter shortcut: editing mass or picking a row must never open the jaw.
            self.release_button.bind("<Return>", self.start_release)
            self.release_button.bind("<KP_Enter>", self.start_release)
            self.release_button.bind("<space>", self.stop)
        self.start_button = ttk.Button(actions, text="盒子已就位、手已离开 · 开始本条", command=self.start)
        self.start_button.bind("<space>", self.stop)
        if self.paired:
            self.start_button.configure(text="离线预检所选编号" if preview else "空爪、所选盒座就位、手已离开 · 开始本组")
        self.start_button.pack(side="left", fill="x", expand=True, ipady=8)
        self.home_button = ttk.Button(actions, text="仅回零", command=self.start_home)
        if not self.paired:
            self.home_button.pack(side="left", fill="x", expand=True, padx=(10, 0), ipady=8)
        self.stop_button = tk.Button(actions, text="急停 · 原位保持使能", bg="#a42224", fg="white",
                                     activebackground="#86171a", font=("Sans", 14, "bold"), command=self.stop)
        self.stop_button.pack(side="left", fill="x", expand=True, padx=(10, 0), ipady=3)
        if preview:
            self.stop_button.configure(text="取消预检")
        self.stop_button.bind("<ButtonPress-1>", self.stop)
        root.bind("<Escape>", self.stop)
        root.bind("<space>", self.stop)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh(preferred, initial=True)
        if mass is not None and self.selected is not None and self.selected not in self.progress:
            self.mass.set(str(mass))
        if self.starting:
            self.status.set("正在接管 B 臂 CAN，仅保持当前位置，等待点击「开始本组」。")
            self.run_worker(startup)
        self.root.after(50, self.poll)

    def jump(self, *_):
        if self.worker is None:
            key = str(int(self.number.get()))
            self.tree.selection_set(key)
            self.tree.see(key)
            self.on_select()

    def refresh(self, preferred=None, *, initial=False):
        self.progress = self.read_progress()
        pending = []
        done = retry = 0
        for n, plan in self.plan.items():
            attempt = self.progress.get(n)
            row = attempt.trial if attempt else plan
            tag = ""
            if attempt and attempt.complete:
                done += 1
                tag = "done"
            elif n:
                pending.append(n)
                if attempt:
                    retry += 1
                    tag = "retry"
            values = (n or "自由", attempt.status if attempt else "待采", COLORS[row["color"]],
                      WEIGHTS[row["weight_tier"]], row["x_mm"], row["push_mm"],
                      attempt.mass_g if attempt and attempt.mass_g is not None else "—")
            if self.paired:
                values += (row["cell"], "验证" if row["split"] == "validation" else "训练")
            if self.tree.exists(str(n)):
                self.tree.item(str(n), values=values, tags=(tag,))
            else:
                self.tree.insert("", "end", iid=str(n), values=values, tags=(tag,))
        targets = Counter((p["color"], p["weight_tier"]) for p in self.plan.values() if p["trial"])
        saved = Counter((a.trial["color"], a.trial["weight_tier"]) for n, a in self.progress.items()
                        if a.complete and n in self.plan)
        groups = []
        for color in ("red", "yellow", "green"):
            counts = "  ".join(f"{WEIGHTS[w]} {saved[color,w]}/{targets[color,w]}"
                               for w in ("light", "medium", "heavy"))
            groups.append(f"{COLORS[color]}盒   {counts}")
        self.quotas.set("     |     ".join(groups))
        self.summary.set(f"{self.heading}    已采 {done} / {done + len(pending)}    待采 {len(pending)}（含待重采 {retry}）")
        if self.paired:
            self.bar.configure(value=done)
        selected = preferred if preferred in pending or (preferred == 0 and 0 in self.plan) else next(iter(pending), None)
        if self.paired and initial and preferred in self.plan:
            selected = preferred
        self.selected = None
        if selected is not None:
            self.tree.selection_set(str(selected))
            self.tree.see(str(selected))
            self.on_select()
        else:
            self.tree.selection_remove(*self.tree.selection())
            self.title.set("采集计划已完成")
            if self.paired:
                self.swatch.configure(bg=self.root.cget("background"))
                self.number.set("")
            self.enable_inputs(False)

    def enable_inputs(self, enabled):
        if self.paired:
            self.number.configure(state="readonly")
        for i, w in enumerate(self.inputs):
            readonly = i == 0 or (self.paired and i < 3)
            w.configure(state=("readonly" if readonly else "normal") if enabled else "disabled")
        self.start_button.configure(state="normal" if enabled and self.handover is None else "disabled")

    def select_side(self, *_):
        if self.worker is None and self.selected is not None:
            self.preferred_side = self.side.get()
            self.pair_title("所选组", self.plan[self.selected])

    def pair_title(self, state, row):
        self.title.set(f"{state}   #{row['trial']:02d}    {self.side.get()}盒座 · {COLORS[row['color']]}盒"
                       f" · {WEIGHTS[row['weight_tier']]}载    {row['cell']}")

    def on_select(self, *_):
        selection = self.tree.selection()
        if not selection:
            return
        n = int(selection[0])
        if self.worker is not None:
            if self.selected is None:
                self.tree.selection_remove(*selection)
            elif self.selected != n:
                self.tree.selection_set(str(self.selected))
            return
        if n == self.selected:
            return
        self.selected = n
        previous = self.progress.get(n)
        row = previous.trial if previous else self.plan[n]
        complete = bool(previous and previous.complete)
        action = "已采配置" if complete else "下一条"
        if previous:
            self.side.set("右侧" if previous.side == "right" else "左侧")
        elif self.paired:
            self.side.set(self.preferred_side)
        if self.paired:
            self.number.set(f"{n:02d}")
            self.swatch.configure(bg={"red":"#c43537", "green":"#16845d", "yellow":"#e5b41b"}[row["color"]])
            self.pair_title("已配对" if complete else "所选组", row)
        else:
            self.title.set(f"{action}   #{n or '自由'}   {COLORS[row['color']]}盒 · {WEIGHTS[row['weight_tier']]}")
        self.x.set(str(row["x_mm"]))
        self.push.set(str(row["push_mm"]))
        self.mass.set(str(previous.mass_g) if previous and previous.mass_g is not None else "")
        self.enable_inputs(not complete)

    def start(self):
        if self.worker is not None or self.selected is None or self.closing or self.handover is not None:
            return
        n = self.selected
        if n in self.progress and self.progress[n].complete:
            return
        try:
            x, push, grams = numeric_config(self.x.get(), self.push.get(), self.mass.get(), self.bounds)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        trial = dict(self.plan[n], x_mm=x, push_mm=push)
        side = SIDES[self.side.get()]
        if self.paired and trial != self.plan[n]:
            self.status.set("编号配置已变化，请重新选择计划点位。")
            return
        self.tree.set(str(n), "状态", "执行中")
        if self.paired:
            self.preferred_side = self.side.get()
            self.pair_title("执行中", trial)
        else:
            self.title.set(f"执行中   #{n or '自由'}   {COLORS[trial['color']]}盒 · {WEIGHTS[trial['weight_tier']]}")
        self.status.set("正在预检前往 P0、放盒和取盒至 P5 的完整路径" if self.paired else "正在离线预检本条放盒与回零轨迹")
        self.run_worker(lambda control: self.collect(trial, side, grams, control, self.messages.put))

    def start_release(self, *_):
        if self.worker is None and self.handover is not None and not self.closing:
            self.releasing = True
            self.status.set("正在核对 B 臂 P5 停稳状态并松爪。请托稳盒子，避开夹爪开合范围。")
            self.run_worker(lambda control: self.release(self.handover, control))
        return "break"

    def start_home(self):
        if self.paired or self.worker is not None or self.closing:
            return
        if not messagebox.askokcancel("仅回零", "请确认夹爪为空，已退出盒座和白桌，"
                                      "腕部、线缆及回零路径周围无遮挡，手已离开。", parent=self.root):
            return
        self.homing = True
        self.status.set("正在核对桌外回零路径及关节反馈")
        self.run_worker(self.home)

    def run_worker(self, action):
        self.enable_inputs(False)
        if self.paired:
            self.number.configure(state="disabled")
        if self.release_button:
            self.release_button.state(["disabled"])
        self.home_button.state(["disabled"])
        self.control = control = ExpertStop()
        self.outcome = Future()
        self.root.attributes("-topmost", True)
        self.stop_button.focus_set()

        def run():
            try:
                self.outcome.set_result(action(control))
            except BaseException as exc:
                self.outcome.set_exception(exc)
        self.worker = Thread(target=run, name="expert-collection")
        self.worker.start()

    def stop(self, *_):
        if self.worker is not None and not self.control.requested.is_set():
            self.control.requested.set()
            if self.releasing:
                self.status.set("已请求停止。已发出的松爪指令无法撤回，请托稳盒子并检查夹爪。")
            else:
                self.status.set("已请求取消，等待预检结束" if self.preview else "已请求急停，正在核对保持反馈")
            self.root.update_idletasks()
            self.control.request()
        return "break"

    def close(self):
        self.closing = True
        if self.worker is None:
            self.root.quit()
        else:
            self.stop()

    def poll(self):
        if self.interrupted:
            self.interrupted = False
            self.close()
        if self.worker is not None:
            try:
                while True:
                    message = self.messages.get_nowait()
                    if not self.control.requested.is_set():
                        self.status.set(message)
            except Empty:
                pass
            if not self.worker.is_alive():
                self.worker.join()
                previous = self.selected
                try:
                    result = self.outcome.result()
                    if self.releasing:
                        self.control.check()
                        self.handover = None
                        status = ("P5 已松爪。请将下一盒放入所选盒座，确认手已离开、路径净空后点击「开始本组」。"
                                  if previous is not None else "全部配对已保存，P5 已松爪，请取走盒子。")
                    elif self.starting:
                        self.control.check()
                        status = result
                    elif self.homing:
                        status = "六轴已回零并停稳。"
                    elif self.paired and self.preview:
                        status = f"#{previous:02d} 离线预检通过。未连接设备，采集进度不变。"
                    elif self.paired:
                        status = f"#{previous:02d} 已配对，机械臂停在 P5，录制已结束。"
                        if self.release:
                            self.handover = result
                            status += "请托稳盒子，避开夹爪开合范围，按 Enter 松爪。"
                    else:
                        status = "放盒已采，六轴回零完成。" if result == "success" else "盒子颜色不符，已回零，本条待重采。"
                except ExpertStopped:
                    if self.starting:
                        status = "CAN 接管已停止，未启动采集。"
                    elif self.releasing:
                        status = "松爪确认已停止。已发出的指令无法撤回，请托稳盒子并核对现场。"
                    else:
                        status = "回零已停止。" if self.homing else "本条已停止。请核对机械臂起点和夹爪，再准备下一条。"
                except Exception as exc:
                    if self.starting:
                        status = f"CAN 预接管未完成。{exc}。排除问题后点击「开始本组」会重新接管。"
                    elif self.releasing:
                        status = f"松爪未确认。{exc}。请托稳盒子并检查现场，确认后可点击松爪按钮重试。"
                    else:
                        status = f"回零未完成。{exc}" if self.homing else f"本条未正常结束，请核对现场。{exc}"
                    print(f"{self.heading} · {type(exc).__name__} · {status}", flush=True)
                if self.control.report is not None:
                    status += (" 已确认六轴使能并停稳。" if self.control.report["confirmed"]
                               else " 原位保持未确认，请立即检查现场。")
                self.root.attributes("-topmost", False)
                self.worker = self.control = None
                self.status.set(status)
                self.home_button.state(["!disabled"])
                if self.handover is not None:
                    self.release_button.state(["!disabled"])
                if self.starting or self.homing or self.releasing:
                    self.starting = self.homing = self.releasing = False
                    attempt = self.progress.get(previous)
                    self.enable_inputs(previous is not None and not (attempt and attempt.complete))
                else:
                    self.refresh(previous)
                    if self.handover is not None:
                        self.release_button.focus_set()
                if self.closing:
                    self.root.quit()
                    return
        self.root.after(50, self.poll)


def open_session(trials, directory, preferred, side, mass, bounds, collect, home, **options):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("请从图形桌面打开常驻采集面板") from exc
    panel = PlacementPanel(root, trials, directory, preferred, side, mass, bounds, collect, home, **options)
    def interrupt(*_):
        panel.interrupted = True
    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        root.mainloop()
    finally:
        if panel.worker is not None:
            panel.control.request()
            panel.worker.join()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        root.destroy()
