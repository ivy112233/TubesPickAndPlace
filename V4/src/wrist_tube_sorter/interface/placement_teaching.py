"""Slot-selected physical parallax teaching UI, separate from future servo workflows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import signal

from ..calibration.records import file_reference
from ..calibration.transforms import from_pose, pose_distance
from ..workflow.config import Config
from ..workflow.placement_teaching import check_center_conditions, run_teaching
from ..workflow.slot_approach_common import load_settings
from ..workflow.types import slot_indices
from .pixel_calibration import CalibrationWindow, load_center, save_calibration


class PlacementTeachingWindow(CalibrationWindow):
    """One outstanding step at a time; freeze a verified pair before clicking."""

    def __init__(self, config, devices, teaching, center, center_path, slot):
        self.devices, self.teaching, self.slot = devices, teaching, slot
        self.grasp = getattr(teaching, "mode", "placement") == "grasp"
        self.assembly = hasattr(teaching, "stage")
        self.capture_context = teaching.capture_context(center) if self.assembly or self.grasp else center["context"]
        self.pending = self.task_kind = self.paired_frame = None
        self.saved_profiles = []
        self.closing = False
        self.held = set()
        self.release_jobs = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="placement-teaching")
        super().__init__(config, "placement_parallax", devices.camera, center, center_path,
                         physical_teaching=True, context_override=self.capture_context if self.assembly or self.grasp else None,
                         feature="pale_mouth_rim_ellipse" if self.grasp else "lower_boundary_midpoint")
        self.window.title(f"盒 {'1' if self.grasp else '2'} {slot} {'抓取' if self.grasp else '放置'}视差：固定 Z/RPY 的手动 XY 示教")
        self.tk.Label(self.window, text=(f"目标 {slot} | D/A = 基座 ±X，W/S = 基座 ±Y | "
                                        f"半径 {teaching.max_offset_m * 1000:g} mm\n" +
                                        ("对准后 O 开30mm；Z 降到193mm并冻结，随后点击/确认，Enter保存；Q退出"
                                         if self.assembly else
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
        self.window.after(25, self.poll)

    def apply_step(self):
        if self.pending is not None or self.closing:
            self.status.set("当前操作未结束，不能修改步长")
            return
        try:
            self.teaching.set_step_mm(self.step_value.get())
            value = self.teaching.step_m * 1000
            self.active_step.set(f"当前 {value:g} mm")
            self.status.set(f"下一次 XY 单步为 {value:g} mm；修改步长未发送运动")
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
        mapping = {"d": (0, 1), "a": (0, -1), "w": (1, 1), "s": (1, -1)}
        actions = {"o", "z"} if self.assembly else set()
        if key not in mapping and key not in actions:
            return super().key(event)
        if key in self.release_jobs:
            self.window.after_cancel(self.release_jobs.pop(key))
        if key in self.held:
            return
        self.held.add(key)
        if self.pending is not None or self.frozen or self.closing:
            self.status.set("当前忙碌或图像已冻结，不接受移动；R 恢复实时取景")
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
        self.point, self.paired_frame = None, None
        self.confirm.set(False)
        self.submit("move", self.teaching.move, *mapping[key])

    def submit(self, kind, function, *args):
        if self.pending is not None or self.closing:
            return
        self.task_kind = kind
        self.pending = self.pool.submit(function, *args)
        self.status.set({"move": "执行单步 XY 微调…", "open": "等待停稳，开爪到30mm…",
                         "descend": "固定XY/RPY下降到193mm，等待静止配对采图…"}.get(
                             kind, "等待停稳，采集图像与实际法兰反馈…"))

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
                        self.draw()
                        self.status.set("静止配对图已冻结；请点击目标管口中心附近，确认夹持轴实际对准后 Enter 保存"
                                        if getattr(self, "grasp", False) else
                                        "静止配对图已冻结；请点击所选目标槽的下边界中点，确认对准后 Enter 保存")
                    elif kind == "open":
                        self.status.set("已开爪30mm；按Z竖直降到193mm并冻结图像。XY调整已锁定")
                    else:
                        self.status.set("指令已发送（不等待到位）；可继续单步调整，实际对准并停稳后按空格" if result["moved"] else result["reason"])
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

    def click(self, event):
        self.canvas.focus_set()
        if self.pending is not None or self.closing:
            return
        if self.assembly and self.teaching.stage != "capture":
            self.status.set("尚未下降到视觉伺服高度，不能选点；先O开爪、Z下降")
            return
        if self.paired_frame is None:
            self.toggle()
            return
        super().click(event)

    def save(self):
        if self.assembly and self.teaching.stage != "capture":
            self.status.set("请完成O开爪、Z下降、静止图点选后再保存")
            return
        if (self.pending is not None or self.closing or self.point is None
                or self.paired_frame is None or not self.frozen):
            self.status.set("请先按空格采静止配对图，再点击目标特征")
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
