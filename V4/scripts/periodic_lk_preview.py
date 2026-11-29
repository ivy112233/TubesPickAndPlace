"""Main-thread display for the independent experiment; never owns camera or CAN."""

import threading
import time

import cv2
import numpy as np


class PreviewState:
    """Callbacks only exchange immutable frame references and small status values."""

    def __init__(self, setpoint):
        self.lock = threading.Lock()
        self.setpoint = np.asarray(setpoint)
        self.live = self.matched = None
        self.phase_name = "startup"
        self.mode = "raw"
        self.counts = {"submitted": 0, "applied": 0, "busy_skipped": 0, "rejected": 0}
        self.detection_ms = self.correction_px = None
        self.detector_busy = False

    def receive(self, sample):
        with self.lock:
            self.live = sample

    def phase(self, name):
        if not name:
            return
        mode = ("tracking" if name.startswith(("predicted_lk", "tracked_movej", "keep_preopened"))
                or name == "tracking_seed_capture" else
                "servo" if name.startswith(("grasp prealign", "grasp fine", "measured_mouth", "aligned_hold")) else "raw")
        with self.lock:
            if mode != self.mode or (name.startswith("grasp fine") and not self.phase_name.startswith("grasp fine")):
                self.matched = None
            self.mode, self.phase_name = mode, name

    def result(self, frame, result):
        with self.lock:
            # Late LK callbacks after handoff must not replace the servo view.
            if self.mode == "tracking":
                self.matched = (frame, result, "lk")

    def evidence(self, **values):
        frame = values.get("measured_frame")
        diagnostics = values.get("measured_diagnostics")
        if frame is not None and diagnostics is not None:
            with self.lock:
                self.matched = (frame, {"center_px": diagnostics["center_px"], "measurement": diagnostics}, "servo")

    def event(self, kind, **values):
        with self.lock:
            if kind == "detection_submitted":
                self.counts["submitted"] += 1
                self.detector_busy = True
            elif kind == "detection_busy_skipped":
                self.counts["busy_skipped"] += 1
            elif kind in ("correction_applied", "detection_rejected", "correction_rejected", "detection_discarded_on_close"):
                self.detector_busy = False
                if kind == "correction_applied":
                    self.counts["applied"] += 1
                    self.correction_px = values["current_correction_px"]
                elif kind != "detection_discarded_on_close":
                    self.counts["rejected"] += 1
            if "detection_ms" in values:
                self.detection_ms = values["detection_ms"]

    def snapshot(self):
        with self.lock:
            return {"live": self.live, "matched": self.matched, "phase": self.phase_name,
                    "counts": dict(self.counts), "detection_ms": self.detection_ms,
                    "correction_px": self.correction_px, "detector_busy": self.detector_busy}

    def render(self, now=None):
        state = self.snapshot()
        now = time.monotonic() if now is None else now
        matched, live = state["matched"], state["live"]
        if matched:
            frame, result, mode = matched
            image, number, timestamp = frame.color.copy(), frame.number, frame.captured_at
        elif live is not None:
            image, number, timestamp = live.color.copy(), live.source_frame_number, live.timestamp
            result, mode = {}, "raw"
        else:
            return None, "等待相机图像…"
        center = result.get("center_px")
        ellipse = result.get("flow_ellipse", result.get("measurement", {}))
        if ellipse.get("ellipse_axes_px") is not None:
            cv2.ellipse(image, (tuple(ellipse["center_px"]), tuple(ellipse["ellipse_axes_px"]),
                               ellipse["ellipse_angle_deg"]), (0, 255, 0) if mode == "servo" else (255, 255, 0), 1)
        for point in result.get("current_points_px", result.get("to_points_px", [])):
            cv2.circle(image, tuple(np.rint(point).astype(int)), 2, (0, 255, 255), -1)
        if center is not None:
            cv2.drawMarker(image, tuple(np.rint(center).astype(int)), (0, 255, 0) if mode == "servo" else (255, 255, 0), cv2.MARKER_CROSS, 12, 1)
        cv2.drawMarker(image, tuple(np.rint(self.setpoint).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 12, 1)
        canvas = np.full((480, 960, 3), 20, np.uint8)
        canvas[:, :640] = image
        if center is not None:
            x, y = np.rint(center).astype(int)
            padded = cv2.copyMakeBorder(image, 112, 112, 112, 112, cv2.BORDER_CONSTANT)
            patch = padded[y+56:y+168, x+56:x+168]
            canvas[60:340, 660:940] = cv2.resize(patch, (280, 280), interpolation=cv2.INTER_NEAREST)
        age_ms = 1000*(now-timestamp)
        lines = (f'{mode.upper()} | HW {number}', f'image age: {age_ms:.0f}ms',
                 f'active points: {len(result.get("current_points_px", result.get("to_points_px", [])))}',
                 'zoom is display only', 'Q / Esc / Close: cancel')
        for j, line in enumerate(lines):
            cv2.putText(canvas, line, (650, 20 if j == 0 else 360+23*(j-1)), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1)
        counts = state["counts"]
        ms = "—" if state["detection_ms"] is None else f'{state["detection_ms"]:.0f}ms'
        correction = "—" if state["correction_px"] is None else f'{state["correction_px"]:.2f}px'
        label = {"lk": "与跟踪结果同一帧的图像", "servo": "静止管口实测图（测量间保持原帧）", "raw": "实时原图，未叠加旧测量"}[mode]
        description = (f'{state["phase"]} | {label} | 帧{number}，图像年龄{age_ms:.0f}ms\n'
                       f'检测{"忙" if state["detector_busy"] else "空闲"}：提交{counts["submitted"]}、采用{counts["applied"]}、忙时跳过{counts["busy_skipped"]}、拒绝{counts["rejected"]}；'
                       f'最近检测{ms}，最近纠偏{correction}\n青色=LK中心/椭圆；黄色=圆环点；绿色=伺服实测管口；紫色=伺服目标')
        return canvas, description


def run_with_preview(runner, state, cancel, *, slot, kwargs):
    """Create display before hardware; UI stays on the main thread throughout cleanup."""
    import tkinter as tk
    from PIL import Image, ImageTk

    try:
        window = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError("无法打开实时预览窗口；请在桌面终端运行，或显式使用 --no-preview") from error
    window.title(f"盒1 {slot} | 预测LK＋周期管口检测 | Q/Esc停止")
    label = tk.Label(window)
    label.pack()
    text = tk.StringVar(value="初始化…")
    tk.Label(window, textvariable=text, justify="left", wraplength=960).pack()
    done = threading.Event()
    results, errors = [], []

    def work():
        try:
            results.append(runner(**kwargs, cancel_event=cancel, preview=state))
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    def stop(event=None):
        cancel.set()
        if done.is_set():
            window.destroy()
        else:
            text.set("已请求停止，等待保持机械臂和释放设备…")

    def finish(event=None):
        if done.is_set():
            window.destroy()

    def tick():
        if cancel.is_set() and done.is_set():
            window.destroy()
            return
        image, description = state.render()
        if image is not None:
            label.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            label.configure(image=label.photo)
        if done.is_set():
            outcome = results[0]["status"] if results else str(errors[0])
            description += f"\n运行结束：{outcome}；机械臂流程已退出，Enter/Q/关闭窗口结束查看"
        if not cancel.is_set():
            text.set(description)
        window.after(33, tick)

    worker = threading.Thread(target=work, name="periodic-lk-experiment", daemon=True)
    window.protocol("WM_DELETE_WINDOW", stop)
    window.bind("<Return>", finish)
    for key in ("q", "Q", "<Escape>"):
        window.bind(key, stop)
    worker.start()
    try:
        window.after(0, tick)
        window.mainloop()
    finally:
        cancel.set()
        while not done.wait(.05):
            try:
                window.update()
            except tk.TclError:
                pass
        worker.join()
        try:
            window.destroy()
        except tk.TclError:
            pass
    if errors:
        raise errors[0]
    return results[0]
