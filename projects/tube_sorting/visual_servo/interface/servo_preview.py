"""Main-thread Tk preview while the guarded motion workflow runs in a worker."""

import threading
import time

import cv2
import numpy as np

from tube_sorting.common.workflow.errors import ExecutionCancelled


class PreviewState:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.info = {"phase": "startup", "slot": "", "detection": "not measured"}

    def on_frame(self, frame):
        with self.lock:
            self.frame = frame

    def update(self, **values):
        with self.lock:
            self.info.update(values)

    def render(self):
        with self.lock:
            frame, info = self.frame, dict(self.info)
        if frame is None:
            return None, info
        image = frame.color.copy()
        for key, color in (("gripper_center_uv", (0, 255, 255)),
                           ("desired_uv", (0, 0, 255))):
            if info.get(key) is not None:
                cv2.drawMarker(image, tuple(np.rint(info[key]).astype(int)), color, cv2.MARKER_CROSS, 20, 2)
        # Detection coordinates belong to the last stationary sample, not every
        # moving live frame. Mark their age and draw them in a separate color.
        if info.get("endpoints_uv") is not None:
            ends = np.rint(info["endpoints_uv"]).astype(int)
            cv2.line(image, tuple(ends[0]), tuple(ends[1]), (255, 255, 0), 2)
        if info.get("midpoint_uv") is not None:
            point = tuple(np.rint(info["midpoint_uv"]).astype(int))
            cv2.drawMarker(image, point, (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
            if "desired_uv" in info:
                cv2.line(image, point, tuple(np.rint(info["desired_uv"]).astype(int)), (0, 255, 0), 1)
        lines = [f"BOX2 {info.get('slot')} | {info['phase']}",
                 f"Detection: {info.get('detection')} | step {info.get('index', '-')}",
                 f"Error px: {info.get('error_uv', '-')} | command XY mm: {info.get('delta_mm', '-')}",
                 f"Speed: {info.get('speed_percent', '-')}% | no response: {info.get('no_response', 0)}",
                 f"Last flange XYZ mm: {info.get('flange_xyz_mm', '-')} | gripper mm: {info.get('gripper_width_mm', '-')}"]
        if "measured_at" in info:
            lines.append(f"GREEN = last stationary sample ({time.monotonic() - info['measured_at']:.1f}s ago), not live detection")
        lines.append("Yellow=gripper  Red=desired | Q / Esc / close = STOP")
        if info.get("operator_waiting"):
            lines.append("MANUAL ASSEMBLY: gripper 15 mm | Press ENTER when ready")
        for index, line in enumerate(lines):
            y = 20 + index * 19
            cv2.putText(image, line, (7, y), cv2.FONT_HERSHEY_SIMPLEX, .40, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, line, (7, y), cv2.FONT_HERSHEY_SIMPLEX, .40, (255, 255, 255), 1, cv2.LINE_AA)
        return image, info


def run_with_preview(runner, config, settings, slot, output, *, observe_only=False,
                     coarse_only=False, devices_class=None):
    import tkinter as tk
    from PIL import Image, ImageTk
    from tube_sorting.common.hardware.slot_approach import SlotApproachDevices

    device_type = devices_class or SlotApproachDevices

    window = tk.Tk()
    window.title(f"V4 {slot} 放置伺服实时画面 — Q/Esc 停止")
    label = tk.Label(window)
    label.pack()
    status = tk.StringVar(value="连接设备中…")
    tk.Label(window, textvariable=status, wraplength=640).pack()
    state, cancel, done = PreviewState(), threading.Event(), threading.Event()
    confirmation = threading.Event()
    state.update(slot=slot)
    result, errors = [], []

    def factory(config, settings):
        return device_type(config, settings, on_frame=state.on_frame,
                           on_status=state.update, cancel_event=cancel,
                           confirmation_event=confirmation)

    def work():
        try:
            kwargs = {"devices_factory": factory, "observe_only": observe_only, "replay_observation": None}
            if coarse_only:
                kwargs["coarse_only"] = True
            result.append(runner(config, settings, slot, output, **kwargs))
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    def stop(event=None):
        cancel.set()
        status.set("已请求停止；等待工作线程退出及设备释放…")

    def confirm(event=None):
        with state.lock:
            if state.info.get("operator_waiting") and not cancel.is_set():
                confirmation.set()

    def tick():
        if done.is_set():
            window.destroy()
            return
        image, info = state.render()
        if image is not None:
            label.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            label.configure(image=label.photo)
        if not cancel.is_set():
            status.set("已到观察位、开爪15 mm；等待人工装配夹爪，完成后在此窗口按Enter继续。"
                       if info.get("operator_waiting") else
                       f"阶段：{info['phase']}；绿十字是最近一次停稳采图结果，运动时不代表实时检测。")
        window.after(33, tick)

    window.protocol("WM_DELETE_WINDOW", stop)
    for key in ("<Escape>", "q", "Q"):
        window.bind(key, stop)
    for key in ("<Return>", "<KP_Enter>"):
        window.bind(key, confirm)
    worker = threading.Thread(target=work, name="v4-slot-workflow", daemon=True)
    worker.start()
    try:
        window.after(0, tick)
        window.mainloop()
    finally:
        cancel.set()
        # Do not return and abandon an active command or close its devices.
        while not done.wait(.1):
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
    return result[0]
