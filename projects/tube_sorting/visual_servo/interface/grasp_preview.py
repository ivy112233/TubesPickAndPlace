"""Exact-frame mouth overlays while the single-owner grasp workflow runs."""

import threading
import time

import cv2

from tube_sorting.common.vision.grasp.rim import draw_measurement


def run_with_preview(runner, config, settings, slot, output, **kwargs):
    """Run Tk on the main thread; window close requests cancellation and waits."""
    import tkinter as tk
    from PIL import Image, ImageTk
    from tube_sorting.common.hardware.grasp_only import GraspDevices

    window = tk.Tk()
    window.title(f"V4 盒1 {slot} 抓取 — Q/Esc 停止")
    label = tk.Label(window)
    label.pack()
    text = tk.StringVar(value="初始化设备…")
    tk.Label(window, textvariable=text, wraplength=640).pack()
    lock, cancel, done = threading.Lock(), threading.Event(), threading.Event()
    state = {"phase": "startup"}
    results, errors = [], []

    def on_frame(frame):
        with lock:
            state["live"] = frame

    def on_status(**values):
        with lock:
            # A workflow transition invalidates the previous overlay display;
            # measured coordinates are never painted onto a newer RGB image.
            if "phase" in values and "measured_frame" not in values:
                state.pop("measured_frame", None)
                state.pop("measured_diagnostics", None)
            state.update(values)

    def factory(config, settings):
        return GraspDevices(config, settings, on_frame=on_frame, on_status=on_status,
                            cancel_event=cancel)

    def work():
        try:
            results.append(runner(config, settings, slot, output, devices_factory=factory, **kwargs))
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    def stop(event=None):
        cancel.set()
        if done.is_set():
            window.destroy()
            return
        text.set("已请求停止，正在保持机械臂并释放设备…")

    def tick():
        with lock:
            current = dict(state)
        review = ((kwargs.get("project_only") or kwargs.get("tracking_only"))
                  and not cancel.is_set() and results
                  and (results[0].get("status") == "completed"
                       or current.get("tracking_failure_review")))
        if done.is_set() and not review:
            window.destroy()
            return
        frame = current.get("measured_frame")
        if frame is not None:
            image = draw_measurement(frame, current["measured_diagnostics"],
                                     settings["grasp"]["setpoint_px"])
            tracking_name = ("V1.6光流" if current["measured_diagnostics"].get("tracking", {}).get("backend")
                             == "v1_6_optical_flow" else "TAPIR")
            age_ms = max(0., time.monotonic() - frame.captured_at) * 1000
            description = (f"帧{frame.number} · 图像年龄{age_ms:.0f}ms · "
                           f"绿十字=识别中心；黄菱形={tracking_name}预测；紫=椭圆；红=期望像素")
            if current["measured_diagnostics"].get("center_semantics") == "tapir_prediction":
                next_stage = ("仅跟踪，无椭圆检测/XY伺服" if kwargs.get("tracking_only")
                              else "粗接近跟踪；到位后检测中心并进入XY视觉伺服")
                description = (f"帧{frame.number} · 图像年龄{age_ms:.0f}ms · "
                               f"黄十字={tracking_name}跟踪中心（预测）；{next_stage}")
                if current.get("final_tracking_review"):
                    description = (f"最终帧{frame.number} · 黄十字={tracking_name}跟踪目标中心；"
                                   "到位后冻结原图；Enter/Q/Esc关闭")
            if current["measured_diagnostics"].get("center_semantics") == "geometric_projection":
                description = "青十字=架体系Z=15mm试管顶部中心投影，使用到位后实测法兰位姿；冻结原图；Enter关闭"
            if current["measured_diagnostics"].get("center_semantics") == "mouth_projection_seed":
                identifiers = current["measured_diagnostics"].get("seed_pose_marker_ids", [4, 3])
                marker_label = "+".join(f"ID{identifier}" for identifier in identifiers)
                height = current["measured_diagnostics"]["rack_z_m"] * 1000
                description = f"黄十字=ArUco {marker_label}求解的Z={height:g}mm试管顶部中心投影，作为跟踪初始化先验"
            if current["measured_diagnostics"].get("center_semantics") == "tapir_failure":
                description = "跟踪失败帧：绿=内点；橙=可见点；红=低置信度；右/左侧放大图与逐点分数；Enter关闭"
        elif current.get("live") is not None:
            image = current["live"].color.copy()
            description = "实时原图，尚无当前中心测量"
        else:
            image, description = None, "等待相机"
        if image is not None:
            label.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            label.configure(image=label.photo)
        if not cancel.is_set():
            text.set(f"盒1 {slot} · {current['phase']} · {description}；Q/Esc/关闭停止")
        window.after(33, tick)

    window.protocol("WM_DELETE_WINDOW", stop)
    def finish_review(event=None):
        if done.is_set():
            window.destroy()
    window.bind("<Return>", finish_review)
    for key in ("q", "Q", "<Escape>"):
        window.bind(key, stop)
    worker = threading.Thread(target=work, name="v4-grasp-workflow", daemon=True)
    worker.start()
    try:
        window.after(0, tick)
        window.mainloop()
    finally:
        cancel.set()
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
    return results[0]
