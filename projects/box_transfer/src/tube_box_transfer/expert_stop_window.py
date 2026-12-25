"""Keep the operator's stop control responsive while the expert runs."""
from concurrent.futures import Future
import signal
from threading import Thread
import tkinter as tk
from tkinter import messagebox

from .hardware.expert_stop import ExpertStopped


def run_with_stop_button(control, run, *, confirm_label=None, confirm_status=None):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("无法打开停止按钮，请从图形桌面启动实机专家脚本") from exc
    root.title("Piper X · 专家轨迹")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    status = tk.StringVar(value="运行期间可随时点击，或按空格 / Esc")
    result = Future()

    def stop(*_):
        if not control.requested.is_set():
            control.requested.set()
            status.set("正在停止轨迹并检查六轴反馈…")
            root.update_idletasks()
            control.request()
        return "break"

    button = tk.Button(root, text="停止并保持", font=("Sans", 24, "bold"),
                       bg="#a42224", activebackground="#83191b",
                       fg="white", activeforeground="white", padx=36, pady=18, command=stop)
    button.pack(fill="x", padx=16, pady=(16, 6))
    tk.Label(root, textvariable=status).pack(padx=16, pady=(0, 12))
    button.bind("<ButtonPress-1>", stop)
    root.bind("<space>", stop)
    root.bind("<Escape>", stop)
    root.protocol("WM_DELETE_WINDOW", stop)

    def work():
        try:
            result.set_result(run())
        except BaseException as exc:
            result.set_exception(exc)

    worker = Thread(target=work, name="expert-motion")

    def start():
        if worker.ident is None and not control.requested.is_set():
            confirm.configure(state="disabled")
            status.set("正在执行，可随时停止并保持")
            worker.start()

    if confirm_label:
        status.set(confirm_status or "确认夹爪为空、手已离开、腕部及线缆周围无遮挡。回零后再准备第 1 条。")
        confirm = tk.Button(root, text=confirm_label, command=start, font=("Sans", 14))
        confirm.bind("<space>", stop)
        confirm.pack(fill="x", padx=16, pady=(0, 12))

    pending_signal = False
    def interrupt(signum, frame):
        nonlocal pending_signal
        pending_signal = True

    def poll():
        if pending_signal:
            stop()
        if not worker.is_alive() and (result.done() or control.requested.is_set()):
            if confirm_label and result.done():
                exc = result.exception()
                if exc is not None and not isinstance(exc, ExpertStopped):
                    messagebox.showerror("专家轨迹未完成", str(exc), parent=root)
            root.quit()
        else:
            root.after(25, poll)

    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        root.wait_visibility(button)
        if pending_signal:
            stop()
        control.check()
        if not confirm_label:
            worker.start()
        root.after(25, poll)
        root.mainloop()
    finally:
        try:
            if worker.is_alive():
                control.request()
                worker.join()
        finally:
            root.destroy()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    if worker.ident is None:
        control.check()
    value = result.result()
    control.check()
    return value
