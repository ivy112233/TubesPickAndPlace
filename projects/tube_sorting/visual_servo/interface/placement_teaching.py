"""Slot-selected physical parallax teaching UI, separate from future servo workflows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import signal

from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance
from tube_sorting.common.workflow.config import Config
from ..workflow.placement_teaching import check_center_conditions, run_teaching
from tube_sorting.common.workflow.slot_approach_common import load_settings
from tube_sorting.common.workflow.types import slot_indices
from .pixel_calibration import CalibrationWindow, load_center, save_calibration


class PlacementTeachingWindow(CalibrationWindow):
    """One outstanding step at a time; freeze a verified pair before clicking."""

    XY_KEYS = {"a": (0, -1), "d": (0, 1), "w": (1, 1), "s": (1, -1)}

    def __init__(self, config, devices, teaching, center, center_path, slot):
        self.devices, self.teaching, self.slot = devices, teaching, slot
        self.grasp = getattr(teaching, "mode", "placement") == "grasp"
        self.central = getattr(teaching, "mode", "") == "central_placement"
        self.with_tube = hasattr(teaching, "tube_phase")
        self.assembly = hasattr(teaching, "stage")
        if self.central:
            settings = teaching.settings
            self.capture_context = {"flange_z_m": settings["target_flange_z_m"],
                                    "flange_rpy_rad": settings["target_flange_rpy_rad"],
                                    "gripper_width_m": settings["gripper_width_m"]}
        else:
            self.capture_context = teaching.capture_context(center) if self.assembly or self.grasp else center["context"]
        self.pending = self.task_kind = self.paired_frame = None
        self.saved_profiles = []
        self.closing = False
        self.held = set()
        self.release_jobs = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="placement-teaching")
        super().__init__(config, "placement_parallax", devices.camera, center, center_path,
                         physical_teaching=True, context_override=self.capture_context if self.assembly or self.grasp or self.central else None,
                         feature="pale_mouth_rim_ellipse" if self.grasp else "lower_boundary_midpoint",
                         automatic_boundary=self.central)
        self.window.title(f"盒 {'1' if self.grasp else '2'} {slot} {'抓取' if self.grasp else '放置'}视差：固定 Z/RPY 的手动 XY 示教")
        self.tk.Label(self.window, text=(f"目标 {slot} | D/A = 基座 ±X，W/S = 基座 ±Y | "
                                        f"半径 {teaching.max_offset_m * 1000:g} mm\n" +
                                        ("G 夹管 → T 确认夹稳 → WASD 微调 → O 张爪 → 取走空管 → 空格检测 → 勾选并 Enter 保存"
                                         if self.with_tube else
                                         "对准后 O 开30mm；Z 降到193mm并冻结，随后点击/确认，Enter保存；Q退出"
                                         if self.assembly else
                                         "空格冻结并自动检测下边界；R 重拍；确认后 Enter 保存，Q 退出"
                                         if self.central else
                                         "单按一步，长按不连发；空格采静止配对图后点击；R 恢复取景；Q 退出")),
                      wraplength=660).pack()
        row = self.tk.Frame(self.window)
        row.pack()
        self.tk.Label(row, text="XY 单步 (mm)：").pack(side="left")
        self.step_value = self.tk.StringVar(value=f"{teaching.step_m * 1000:g}")
        self.step_input = self.tk.Spinbox(row, from_=.1, to=5., increment=.1,
                                          textvariable=self.step_value, width=7)
        self.step_input.pack(side="left")
        self.tk.Button(row, text="应用步长", command=self.apply_step).pack(side="left")
        self.active_step = self.tk.StringVar(value=f"当前 {teaching.step_m * 1000:g} mm")
        self.tk.Label(row, textvariable=self.active_step).pack(side="left")
        self.window.bind("<KeyRelease>", self.release)
        self.window.bind("<FocusOut>", self.focus_out)
        if self.grasp or self.central:
            self.jog_feedback = self.tk.StringVar(value="每次只发一步，等待反馈后再操作")
            self.tk.Label(self.window, textvariable=self.jog_feedback, wraplength=660,
                          fg="#16456b").pack(before=self.canvas)
            controls = self.tk.Frame(self.window)
            controls.pack(before=self.canvas, fill="x", pady=3)
            self.jog_buttons = {}
            for key, (axis, sign) in self.XY_KEYS.items():
                label = f"{key.upper()}  {'XY'[axis]}{'+' if sign > 0 else '-'}"
                button = self.tk.Button(controls, text=label, takefocus=False,
                                        command=lambda k=key: self.jog(k))
                button.pack(side="left", padx=2)
                self.jog_buttons[key] = button
            self.jog_state = self.tk.Label(controls, anchor="w")
            self.jog_state.pack(side="left", padx=5)
            if self.with_tube:
                self.tube_buttons = {}
                for key, label in (("g", "G 夹管"), ("t", "T 确认夹稳"), ("o", "O 张爪")):
                    button = self.tk.Button(row, text=label, takefocus=False,
                                            command=lambda k=key: self.jog(k))
                    button.pack(side="left", padx=2)
                    self.tube_buttons[key] = button
                self.jog_feedback.set("先用可移除支托固定空管。退出或故障不会自动松爪。")
            self.canvas.bind("<FocusIn>", self.update_jog_state)
            self.canvas.bind("<FocusOut>", self.update_jog_state)
            self.window.after_idle(self.canvas.focus_set)
            self.update_jog_state()
            print("试管辅助示教，G 夹管，T 确认夹稳，WASD 微调，O 张爪，移除后空格检测。"
                  if self.with_tube else "请点击示教窗口的实时画面，再按 WASD 或点方向按钮微调。空格冻结，R 恢复。", flush=True)
        self.window.after(25, self.poll)

    def update_jog_state(self, event=None):
        if not (self.grasp or self.central) or self.closed or self.closing:
            return
        locked = self.pending is not None or self.frozen
        if self.with_tube:
            phase = self.teaching.tube_phase
            for key, button in self.tube_buttons.items():
                allowed = key in {"loading": "g", "gripped": "to", "xy": "o", "release_only": "o"}.get(phase, "")
                button.configure(state="normal" if allowed and not locked else "disabled")
            locked = locked or phase != "xy"
        for button in self.jog_buttons.values():
            button.configure(state="disabled" if locked else "normal")
        if self.pending is not None:
            message = "等待停稳反馈，不排队" if self.task_kind == "move" else "处理中，等待完成"
        elif self.with_tube:
            message = {"loading": "支托好空管后按 G", "gripped": "确认悬空按 T，放弃按 O",
                       "xy": "WASD 对准，支托好后按 O", "released": "XY 已锁定，移除空管后空格检测",
                       "release_only": "开度异常，仅可支托后 O 张爪",
                       "aborted": "未确认夹稳，按 Q 退出"}.get(phase, "等待夹爪")
            if self.frozen:
                message = "XY 已锁定，R 仅重拍"
        elif self.frozen:
            message = "已冻结，XY 锁定。按 R 恢复微调"
        elif self.window.focus_get() is self.canvas:
            message = f"实时 · WASD 每次 {self.teaching.step_m * 1000:g} mm · 空格冻结"
        else:
            message = "点击实时画面启用 WASD，或点方向按钮"
        self.jog_state.configure(text=message, fg="#985000" if locked else "#116247")

    def apply_step(self):
        if self.pending is not None or self.closing:
            self.status.set("当前操作未结束，不能修改步长")
            return
        try:
            self.teaching.set_step_mm(self.step_value.get())
            value = self.teaching.step_m * 1000
            self.active_step.set(f"当前 {value:g} mm")
            self.status.set(f"下一次 XY 单步为 {value:g} mm；修改步长未发送运动")
            if self.grasp or self.central:
                self.jog_feedback.set(f"步长已设为 {value:g} mm，未发送运动")
                self.canvas.focus_set()
                self.update_jog_state()
        except (ValueError, TypeError) as error:
            self.status.set(f"步长未修改：{error}")

    def focus_out(self, event):
        if event.widget is self.window:
            self.held.clear()

    def release(self, event):
        key = event.keysym.lower()
        # Tk/X11 autorepeat emits synthetic release/press pairs. Delay release
        # so the repeat press cancels it without becoming another physical step.
        if key in self.release_jobs:
            self.window.after_cancel(self.release_jobs.pop(key))
        self.release_jobs[key] = self.window.after(70, lambda: self.clear_key(key))

    def clear_key(self, key):
        self.release_jobs.pop(key, None)
        self.held.discard(key)

    def key(self, event):
        if isinstance(event.widget, (self.tk.Entry, self.tk.Spinbox)):
            return
        key = event.keysym.lower()
        actions = {"o", "z"} if self.assembly else set()
        if self.with_tube:
            actions = {"g", "t", "o"}
        if key not in self.XY_KEYS and key not in actions:
            return super().key(event)
        if key in self.release_jobs:
            self.window.after_cancel(self.release_jobs.pop(key))
        if key in self.held:
            return
        self.held.add(key)
        self.jog(key)

    def tube_action(self, key: str):
        from tkinter import messagebox

        phase = self.teaching.tube_phase
        if key == "g" and phase == "loading":
            prompt = "空管已竖直支托，手和支托均在夹指闭合范围外？确认后闭爪至 5.5 mm，设定 1.5 N。"
            kind, action = "grip_tube", self.teaching.grip_tube
        elif key == "t" and phase == "gripped":
            prompt = "确认空管已夹稳、支托已移开、管底悬空且微调路径无干涉？确认后允许 WASD。"
            kind, action = "confirm_grip", self.teaching.confirm_grip
        elif key == "o" and phase in ("gripped", "xy", "release_only"):
            prompt = ("确认已对准并支托好空管？" if phase == "xy" else "放弃示教，已支托好空管？")
            prompt += "确认后原位张爪至 40 mm，锁定 XY。"
            kind, action = "release_tube", self.teaching.release_tube
        else:
            self.status.set("当前阶段不允许此操作，请按窗口提示操作")
            return
        if messagebox.askokcancel(f"盒 2 {self.slot} 试管辅助示教", prompt,
                                  parent=self.window, default="cancel"):
            self.canvas.focus_set()
            self.submit(kind, action)

    def jog(self, key: str):
        """Keyboard and mouse share the same single-step and phase guards."""
        if self.pending is not None or self.frozen or self.closing:
            self.status.set("当前忙碌或图像已冻结，不接受移动；R 恢复实时取景")
            return
        if self.with_tube and (key in ("g", "t", "o") or self.teaching.tube_phase != "xy"):
            self.tube_action(key)
            return
        if self.assembly:
            stage = self.teaching.stage
            if key == "o":
                if stage != "xy":
                    self.status.set("开爪已完成；按Z下降并采图")
                    return
                self.submit("open", self.teaching.open_for_capture)
                return
            if key == "z":
                if stage != "opened":
                    self.status.set("请先完成XY对准，按O开到30mm后再按Z")
                    return
                self.submit("descend", self.teaching.descend_and_freeze)
                return
            if stage != "xy":
                self.status.set("已结束XY调整；开爪后仅允许Z下降，下降后仅允许点选保存")
                return
        if self.grasp or self.central:
            self.canvas.focus_set()
        self.point, self.paired_frame = None, None
        self.confirm.set(False)
        self.submit("move", self.teaching.move, *self.XY_KEYS[key])

    def submit(self, kind, function, *args):
        if self.pending is not None or self.closing:
            return
        self.task_kind = kind
        self.pending = self.pool.submit(function, *args)
        if (self.grasp or self.central) and kind == "move":
            self.jog_feedback.set("已请求单步微调，正在核对实际 XY 位移…")
        self.update_jog_state()
        self.status.set({"move": "执行单步 XY 微调…", "open": "等待停稳，开爪到30mm…",
                         "grip_tube": "正在夹管…", "confirm_grip": "核对夹爪反馈…",
                         "release_tube": "记录持管位姿，原位张爪…",
                         "descend": "固定XY/RPY下降到193mm，等待静止配对采图…"}.get(
                             kind, "等待停稳，采集图像与实际法兰反馈…"))

    def show_grasp_step(self, result: dict):
        if "actual_xy_delta_m" not in result:
            text = result.get("reason", "单步指令已发送，未核实位移")
        else:
            axis, sign = result["axis"], result["sign"]
            dx, dy = result["actual_xy_delta_m"]
            text = (f"指令 {'XY'[axis]} {sign * result['command_distance_m'] * 1000:+g} mm，"
                    f"实测 ΔX {dx * 1000:+.3f}，ΔY {dy * 1000:+.3f} mm")
            if result.get("next_same_direction_m") is not None:
                text += f"。位移不足，再按同向最多 {result['next_same_direction_m'] * 1000:.2f} mm"
            elif not result["responded"]:
                text += ("。已达补偿上限，暂停同向指令" if "next_same_direction_m" in result
                         else "。方向反馈异常，请检查实际位置")
        self.status.set(text)
        self.jog_feedback.set(text)
        print(f"示教微调 {text}", flush=True)

    def poll(self):
        if self.closed:
            return
        if self.pending is not None and self.pending.done():
            kind, future = self.task_kind, self.pending
            self.pending = self.task_kind = None
            try:
                result = future.result()
                if not self.closing:
                    if kind in ("freeze", "descend"):
                        self.sample, self.camera, self.paired_frame = result
                        self.frozen = True
                        if self.central:
                            detection = self.teaching.observation["detection"]
                            self.point = detection["midpoint_uv"] if detection["status"] == "candidate" else None
                            self.confirm.set(False)
                        self.draw()
                        self.status.set("未找到可信下边界，按 R 重新取景" if self.central and self.point is None else
                                        "请核对黄线和绿十字，确认夹持轴已实际对准目标槽，再勾选并按 Enter" if self.central else
                                        "静止配对图已冻结；请点击目标管口中心附近，确认夹持轴实际对准后 Enter 保存"
                                        if getattr(self, "grasp", False) else
                                        "静止配对图已冻结；请点击所选目标槽的下边界中点，确认对准后 Enter 保存")
                    elif kind == "grip_tube":
                        hint = ("开度异常，请支托好试管并按 O 放弃本次示教"
                                if self.teaching.tube_phase == "release_only" else "目视确认夹持和净空后按 T")
                        self.status.set(f"实测开度 {result*1000:.2f} mm，{hint}")
                    elif kind == "confirm_grip":
                        self.status.set("已启用 WASD，观察管底对准目标槽，重新支托好试管后按 O")
                    elif kind == "release_tube":
                        self.jog_feedback.set("已张爪，XY 锁定")
                        self.status.set("取走试管和支托，保持目标槽为空，再按空格检测" if result == "released"
                                        else "已放弃示教，按 Q 退出")
                    elif kind == "open":
                        self.status.set("已开爪30mm；按Z竖直降到193mm并冻结图像。XY调整已锁定")
                    elif self.grasp or self.central:
                        self.show_grasp_step(result)
                    else:
                        self.status.set("指令已发送（不等待到位）；可继续单步调整，实际对准并停稳后按空格" if result["moved"] else result["reason"])
                    self.update_jog_state()
            except (Exception, KeyboardInterrupt) as error:
                if not self.closing:
                    self.error = error
                    self.close()
        if self.closing and self.pending is None:
            super().close()
            return
        self.window.after(25, self.poll)

    def tick(self):
        if self.closed or self.closing:
            return
        try:
            self.devices.guard.raise_if_failed()
        except Exception as error:
            self.error = error
            self.close()
            return
        if self.task_kind in ("freeze", "open", "descend"):
            self.window.after(25, self.tick)
        else:
            super().tick()

    def toggle(self):
        if self.pending is not None or self.closing:
            return
        if self.with_tube and self.teaching.tube_phase != "released":
            self.status.set("仅在持管对准、原位张爪并取走试管后允许检测")
            return
        if self.assembly and self.teaching.stage != "capture":
            self.status.set("请先XY对准，再O开爪、Z下降；下降后才能冻结和点击")
            return
        if self.frozen:
            self.resume()
        else:
            self.frozen = True
            self.submit("freeze", self.teaching.freeze_pair)

    def resume(self):
        if self.pending is not None or self.closing:
            return
        self.paired_frame = None
        super().resume()
        if self.grasp or self.central:
            self.jog_feedback.set("仅恢复取景，XY 保持锁定" if self.with_tube else "已恢复实时微调，等待下一步")
            self.canvas.focus_set()
            self.update_jog_state()

    def draw(self):
        super().draw()
        self.canvas.delete("detected_edge")
        if self.central and self.frozen and self.point is not None:
            left, right = self.teaching.observation["detection"]["endpoints_uv"]
            self.canvas.create_line(*left, *right, fill="yellow", width=2, tags="detected_edge")

    def click(self, event):
        # A deliberate image click should take keyboard focus even if the
        # window manager hasn't activated this top-level window yet.
        if self.canvas.winfo_viewable():
            self.canvas.focus_force()
        else:
            self.canvas.focus_set()
        if self.pending is not None or self.closing:
            return
        if self.with_tube:
            self.status.set("请按上方夹管及张爪提示操作。张爪后 R 仅重拍，XY 保持锁定。")
            return
        if self.central:
            self.status.set("下边界自动取点，按 R 恢复实时微调" if self.frozen else "WASD 单步微调，空格冻结并检测")
            return
        if self.assembly and self.teaching.stage != "capture":
            self.status.set("尚未下降到视觉伺服高度，不能选点；先O开爪、Z下降")
            return
        if self.paired_frame is None:
            if self.grasp:
                self.status.set("实时微调中，按 WASD 单步移动。对准后按空格冻结，再点击管口中心")
                return
            self.toggle()
            return
        super().click(event)

    def save(self):
        if self.assembly and self.teaching.stage != "capture":
            self.status.set("请完成O开爪、Z下降、静止图点选后再保存")
            return
        if (self.pending is not None or self.closing or self.point is None
                or self.paired_frame is None or not self.frozen):
            self.status.set("请先按空格冻结并核对下边界" if getattr(self, "central", False)
                            else "请先按空格采静止配对图，再点击目标特征")
            return
        if not self.confirm.get():
            self.status.set("请确认实际对准后勾选，再保存")
            return
        try:
            actual = self.teaching.checked_snapshot()
            frame = json.loads(Path(self.paired_frame).read_text())
            distance, angle = pose_distance(from_pose(actual.tcp_pose), frame["T_base_flange"])
            if distance > .0005 or angle > .01:
                raise ValueError("冻结后实际位姿发生变化；请 R 重新采图对准")
            if getattr(self, "central", False):
                path = self.teaching.save_reference(self.paired_frame)
                self.saved_profiles.append(path)
                print(f"已保存空爪示教参考 {self.point}，{path}", flush=True)
                self.close()
                return
            if getattr(self, "grasp", False):
                path = self.teaching.save_profile(
                    self.config, self.sample, self.camera, self.point, self.center,
                    self.center_path, self.paired_frame, self.slot)
                self.saved_profiles.append(path)
                self.status.set(f"保存成功：{path}；Q 退出并保持当前位置")
                return
            metadata = {"slot": self.slot, "box_id": 2, "aligned_frame": file_reference(self.paired_frame),
                        "source_run_directory": str(self.teaching.output),
                        "locked_flange_pose_m_rad": self.teaching.anchor.tolist(),
                        "xy_step_m": self.teaching.step_m, "max_xy_offset_m": self.teaching.max_offset_m,
                        "approach_target": file_reference(self.teaching.output / "target_pose.json"),
                        "rack_pose": file_reference(self.teaching.output / "rack_pose.json")}
            if self.assembly:
                metadata["stages"] = file_reference(self.teaching.output / "teaching_stages.json")
                metadata["coarse_alignment_flange_z_m"] = self.teaching.target["target_flange_pose_m_rad"][2]
            path = save_calibration(self.config, "placement_parallax", self.sample, self.camera,
                                    self.point, self.capture_context, center=self.center,
                                    center_path=self.center_path, teaching_metadata=metadata,
                                    allow_center_width_transfer=self.assembly and self.teaching.sequence.get(
                                        "reuse_center_at_changed_width", False))
            self.saved_profiles.append(path)
            self.status.set(f"保存成功：{path}；Q 退出并保持当前位置")
        except Exception as error:
            self.status.set(f"保存失败：{error}")

    def close(self):
        if self.closed:
            return
        self.closing = True
        self.held.clear()
        if self.pending is not None:
            self.devices.arm.cancel.set()
            self.status.set("停止接收按键，等待当前操作退出后释放设备…")
        else:
            super().close()

    def shutdown(self):
        """Never release the camera/CAN while a worker still owns an operation."""
        if self.pending is not None:
            self.devices.arm.cancel.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        if not self.closed:
            super().close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="共用GUI的抓取/放置对准视差示教；本命令会实际移动机械臂")
    parser.add_argument("slot", help="placement选盒2空槽；grasp选盒1有管槽，例如K10")
    parser.add_argument("--mode", choices=("placement", "grasp"), default="placement",
                        help="placement=原盒2放置示教（默认）；grasp=盒1抓取示教")
    parser.add_argument("--center", type=Path, help="夹爪中心版本；默认最近保存的标定")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--settings", type=Path, help="默认按mode选择placement_teaching.yaml或grasp_teaching.yaml")
    parser.add_argument("--step-mm", type=float, default=.5, help="单步 XY 毫米，0.1..5，默认0.5")
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    try:
        slot_indices(args.slot.upper())
        if args.mode == "grasp":
            from ..workflow.grasp_teaching import load_settings as load_grasp_teaching
            settings = load_grasp_teaching(config, args.settings)
        else:
            settings = load_settings(args.settings or config.path("config/placement_teaching.yaml"))
        center, path = load_center(args.center or config.path("data/calibration/image_servo/gripper_center_latest.json"))
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    try:
        if args.mode == "placement":
            check_center_conditions(center, settings)
        if not .1 <= args.step_mm <= 5.:
            raise ValueError("--step-mm 必须在 0.1..5 毫米之间")
    except ValueError as error:
        parser.error(str(error))
    previous = signal.getsignal(signal.SIGTERM)

    def terminated(signum, frame):
        raise KeyboardInterrupt("terminated")

    signal.signal(signal.SIGTERM, terminated)
    try:
        if args.mode == "grasp":
            from ..workflow.grasp_teaching import run_teaching as run_grasp_teaching
            result = run_grasp_teaching(config, settings, args.slot, center, path, step_m=args.step_mm / 1000)
        else:
            result = run_teaching(config, settings, args.slot, center, path, step_m=args.step_mm / 1000)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "completed" else 130 if result["status"] in ("cancelled", "interrupted") else 2
