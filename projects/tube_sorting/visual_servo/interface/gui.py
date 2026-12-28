"""Operator UI using the same services as the CLI, with shared preview frames."""

import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog

from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.types import TaskRequest
from ..slot_teaching.service import SlotStore
from ..slot_teaching.session import TeachingSession
from tube_sorting.common.recording.paths import recording_root
from tube_sorting.common.recording.storage import dumps


class Application:
    def __init__(self, root, config, *, backend="simulation"):
        self.root, self.config = root, config
        root.title("Piper V4 — 按槽位记录竖直放置")
        root.geometry(f"{config['interface']['width']}x{config['interface']['height']}")
        self.events = queue.Queue()
        self.frames = {}
        self.frame_lock = threading.Lock()
        self.cancel = threading.Event()
        self.busy = False
        self.teaching = None
        self.hardware = None
        self.cameras = None
        self.backend = tk.StringVar(value=backend)
        self.source = tk.StringVar(value="E3")
        self.target = tk.StringVar(value="C4")
        self.width = tk.StringVar(value="")
        self.rack = tk.StringVar(value="")
        self.tool = tk.StringVar(value="")
        self.status = tk.StringVar(value="就绪 · 0.195 m 对准 / 16 mm 下降 / 3 px / TAPIR")
        self.category = tk.StringVar(value="all")
        controls = ttk.Frame(root, padding=10); controls.pack(fill="x")
        ttk.Label(controls, text="运行后端").grid(row=0, column=0)
        ttk.Combobox(controls, textvariable=self.backend, values=["simulation", "physical"], state="readonly", width=12).grid(row=0, column=1)
        for col, label, value in [(2,"源槽",self.source),(4,"目标槽",self.target)]:
            ttk.Label(controls, text=label).grid(row=0, column=col)
            ttk.Entry(controls, textvariable=value, width=8).grid(row=0, column=col+1)
        ttk.Button(controls, text="开始抓放", command=self.run).grid(row=1, column=0, pady=8)
        ttk.Button(controls, text="停止", command=self.stop).grid(row=1, column=1)
        ttk.Button(controls, text="查看槽记录", command=self.show_records).grid(row=1, column=2)
        ttk.Button(controls, text="准备路径", command=self.prepare).grid(row=1, column=3)
        ttk.Button(controls, text="查看可用路径", command=self.show_routes).grid(row=1, column=4)
        ttk.Label(controls, textvariable=self.status).grid(row=2, column=0, columnspan=6, sticky="w")
        teach = ttk.LabelFrame(root, text="空夹爪示教 · 人工对准后保存", padding=10); teach.pack(fill="x", padx=10)
        for col, label, value in [(0,"槽净宽 mm",self.width),(2,"架体 ID",self.rack),(4,"工具 ID",self.tool)]:
            ttk.Label(teach, text=label).grid(row=0, column=col)
            ttk.Entry(teach, textvariable=value, width=12).grid(row=0, column=col+1)
        ttk.Button(teach, text="接近并张开", command=self.begin_teach).grid(row=1, column=0)
        for col, label, dx, dy in [(1,"X−",-1,0),(2,"X+",1,0),(3,"Y−",0,-1),(4,"Y+",0,1)]:
            ttk.Button(teach, text=label, command=lambda x=dx,y=dy:self.jog(x,y)).grid(row=1, column=col)
        ttk.Button(teach, text="保存反馈点位", command=self.save_teach).grid(row=2, column=0)
        ttk.Button(teach, text="结束示教连接", command=self.end_teach).grid(row=2, column=1)
        previews = ttk.Frame(root); previews.pack(fill="x", padx=10, pady=5)
        self.preview_labels = {}
        for role in ["wrist", "side"]:
            label = ttk.Label(previews, text=f"{role} 预览"); label.pack(side="left", expand=True)
            self.preview_labels[role] = label
        results = ttk.LabelFrame(root, text="结果与失败分类", padding=8); results.pack(fill="both", expand=True, padx=10)
        ttk.Combobox(results, textvariable=self.category, values=["all","recognition","servo","grasp","placement","motion","hardware","operator","unknown"], state="readonly").pack(anchor="w")
        ttk.Button(results, text="刷新结果", command=self.show_results).pack(anchor="w")
        ttk.Button(results, text="查看所选任务图像", command=self.show_result_images).pack(anchor="w")
        self.result_list = tk.Listbox(results, height=8); self.result_list.pack(fill="x")
        self.result_list.bind("<<ListboxSelect>>", self.select_result)
        self.result_paths = []
        self.log = tk.Text(results, height=14, wrap="word"); self.log.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(50, self.poll)

    def submit(self, function):
        if self.busy:
            self.events.put(("log", "已有动作正在执行")); return
        self.busy = True
        self.cancel.clear()
        self.status.set("执行中")
        def worker():
            try:
                result = function()
                self.events.put(("done", result))
            except Exception as error:
                self.events.put(("error", f"{type(error).__name__}: {error}"))
        threading.Thread(target=worker, daemon=True, name="v4-ui-task").start()

    def receive_frame(self, frame):
        with self.frame_lock:
            self.frames[frame.role] = frame

    def run(self):
        if self.teaching is not None:
            self.events.put(("log", "请先结束示教连接")); return
        try:
            request = TaskRequest(self.source.get(), self.target.get())
        except ValueError as error:
            self.events.put(("log", str(error))); return
        backend = self.backend.get()
        def action():
            if backend == "physical":
                from .runtime import physical_run
                path = physical_run(self.config, request, self.cancel, self.receive_frame, self.receive_phase)
            else:
                from .cli import simulation_run
                path = simulation_run(self.config, request, self.cancel, self.receive_frame, self.receive_phase)
            return (path/"summary.json").read_text()
        self.submit(action)

    def receive_phase(self, phase):
        labels = {"OBSERVE":"源盒定位", "GRASP":"视觉对准与抓取", "TRANSFER":"高位运输",
                  "PLACE":"按记录放置", "PRESS":"按压动作执行中", "FINISH":"动作序列完成；实物结果未复核"}
        self.events.put(("phase", labels.get(phase, phase)))

    def stop(self):
        self.cancel.set()
        self.status.set("已请求停止；不会自动回源重试")
        if not self.busy and self.teaching is not None:
            self.end_teach()

    def begin_teach(self):
        slot, backend = self.target.get(), self.backend.get()
        try:
            width = float(self.width.get())/1000
        except ValueError:
            self.events.put(("log", "请填写实测槽净宽（mm）")); return
        def action():
            if self.teaching is not None:
                raise ValueError("请先保存或结束当前示教，再接近另一个槽")
            session = TeachingSession(self.config, backend, self.cancel, on_frame=self.receive_frame)
            self.teaching = session
            session.start(slot, width)
            return "已接近；使用 XY 点动对准，随后保存实际反馈"
        self.submit(action)

    def jog(self, x, y):
        if self.teaching is None:
            return
        step = self.config["teaching"]["step_m"]
        self.submit(lambda: self.teaching.jog(x*step, y*step))

    def save_teach(self):
        if self.teaching is None:
            return
        rack, tool = self.rack.get(), self.tool.get()
        if not rack or not tool:
            self.events.put(("log", "请填写架体和工具 ID")); return
        self.submit(lambda: dumps(self.teaching.save(rack_id=rack, tool_id=tool)))

    def end_teach(self):
        def action():
            if self.teaching is not None:
                self.teaching.close()
            self.teaching = None
            return "示教连接已关闭"
        self.submit(action)

    def prepare(self):
        backend, slot = self.backend.get(), self.target.get()
        def action():
            from tube_sorting.common.pressing.service import load_profile
            from tube_sorting.common.motion.preparation import prepare_route
            if backend == "physical":
                from tube_sorting.common.kinematics.model import PiperModel
                model = PiperModel(self.config)
                path = self.config["teaching"]["records_path"]
            else:
                from .cli import simulation_config
                from tube_sorting.common.hardware.simulation import SimulatedHardware
                config = simulation_config(self.config)
                model = SimulatedHardware(config)
                path = "data/simulation/slot_teaching.json"
            if backend == "physical":
                config = self.config
            record = SlotStore(self.config.path(path)).get(2, slot, backend=backend)
            route = prepare_route(model, config, record, load_profile(config))
            return f"路径已生成：{route['route_id']}，{len(route['segments'])} 段"
        self.submit(action)

    def show_routes(self):
        from .cli import simulation_config
        from tube_sorting.common.motion.service import RouteStore
        from tube_sorting.common.pressing.service import load_profile
        config = self.config if self.backend.get() == "physical" else simulation_config(self.config)
        try:
            path = config.path(config["teaching"]["records_path"])
            records = json.loads(path.read_text()) if path.exists() else {"records":{}}
            store = RouteStore(config.path(config["transport"]["routes_path"]))
            current = store.availability(records, load_profile(config), backend=self.backend.get(),
                                         config_hash=config.route_fingerprint)
            self.events.put(("log", dumps({"当前点位和工具对应的路径":current})))
        except (OSError, ValueError, RuntimeError) as error:
            self.events.put(("log", str(error)))

    def show_records(self):
        path = self.config.path(self.config["teaching"]["records_path"] if self.backend.get() == "physical" else "data/simulation/slot_teaching.json")
        self.events.put(("log", path.read_text() if path.exists() else "尚无记录"))

    def show_results(self):
        self.result_list.delete(0, "end"); self.result_paths.clear()
        roots = {recording_root(self.config, mode) for mode in ("physical", "simulation")}
        roots.add(self.config.path(self.config["recording"]["root"]))  # historical runs
        reports = (path for root in roots for path in root.glob("*/summary.json"))
        for path in sorted(reports, key=lambda p: p.parent.name, reverse=True):
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            failure = data.get("primary_failure") or data.get("physical_failure") or {}
            if self.category.get() not in {"all", failure.get("category")}:
                continue
            self.result_paths.append(path)
            self.result_list.insert("end", f"{data['task_id']} · {data['execution_status']} · {failure.get('code', '')}")

    def select_result(self, event=None):
        selected = self.result_list.curselection()
        if selected:
            self.events.put(("log", self.result_paths[selected[0]].read_text()))

    def show_result_images(self):
        selected = self.result_list.curselection()
        if not selected:
            return
        from PIL import Image, ImageTk
        directory = self.result_paths[selected[0]].parent
        files = sorted((directory/"assets").glob("*.jpg"))
        if not files:
            self.events.put(("log", "该任务未保存图像")); return
        window = tk.Toplevel(self.root)
        window.title(directory.name)
        name = ttk.Label(window); name.pack()
        label = ttk.Label(window); label.pack()
        index = [0]
        def show(delta=0):
            index[0] = (index[0]+delta) % len(files)
            with Image.open(files[index[0]]) as raw:
                pixels = raw.copy()
            pixels.thumbnail((900, 675))
            label.image = ImageTk.PhotoImage(pixels)
            label.configure(image=label.image)
            name.configure(text=f"{index[0]+1}/{len(files)} · {files[index[0]].name}")
        ttk.Button(window, text="上一张", command=lambda:show(-1)).pack(side="left")
        ttk.Button(window, text="下一张", command=lambda:show(1)).pack(side="right")
        show()

    def poll(self):
        while True:
            try:
                kind, message = self.events.get_nowait()
            except queue.Empty:
                break
            if kind in {"done", "error"}:
                self.busy = False
                if self.teaching is not None and self.teaching.closed:
                    self.teaching = None
                self.status.set("操作结束；实物结果按记录显示" if kind == "done" else "执行失败，查看详情")
            elif kind == "phase":
                self.status.set(message)
            self.log.insert("end", str(message)+"\n"); self.log.see("end")
        with self.frame_lock:
            frames = self.frames.copy(); self.frames.clear()
        if frames:
            import cv2
            from PIL import Image, ImageTk
            for role, frame in frames.items():
                image = Image.fromarray(cv2.cvtColor(frame.color, cv2.COLOR_BGR2RGB))
                image.thumbnail((500, 375))
                photo = ImageTk.PhotoImage(image)
                label = self.preview_labels[role]; label.configure(image=photo); label.image = photo
        self.root.after(50, self.poll)

    def close(self):
        if self.busy:
            self.stop(); return
        if self.teaching is not None:
            self.end_teach(); return
        self.root.destroy()


def _ppo_gui():
    # Console entry points may be invoked from outside the project checkout.
    import sys
    from tube_sorting.common.workflow.config import DEFAULT_ROOT

    if str(DEFAULT_ROOT) not in sys.path:
        sys.path.insert(0, str(DEFAULT_ROOT))
    from ppo import gui
    return gui


def launch(config, *, teach_slot=None, backend="simulation"):
    if teach_slot is None:
        return _ppo_gui().launch(config, backend=backend)
    root = tk.Tk()
    application = Application(root, config, backend=backend)
    if teach_slot:
        application.target.set(teach_slot)
    root.mainloop()


def main(argv=None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--legacy"]:
        from .cycle_gui import main as legacy_main
        return legacy_main(args[1:])
    return _ppo_gui().main(args)
