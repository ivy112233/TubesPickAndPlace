"""Camera-only interactive pixel references for fixed-pose placement alignment."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal

import cv2
import numpy as np

from ..calibration.records import camera_signature, checked_reference, file_reference
from ..observation.capture import color_intrinsics
from ..recording.paths import output_directory
from ..recording.storage import atomic_json
from ..workflow.config import Config
from ..workflow.slot_approach_common import load_settings


def pixel(value, camera):
    """Validate coordinates in native, unscaled color pixels."""
    value = np.asarray(value, float)
    if (value.shape != (2,) or not np.isfinite(value).all()
            or not 0 <= value[0] < camera["width"]
            or not 0 <= value[1] < camera["height"]):
        raise ValueError("Point must be inside the native color image")
    return value


def load_center(path):
    """Read an immutable center profile and check its recorded image evidence."""
    path = Path(path).resolve()
    record = json.loads(path.read_text())
    if record.get("kind") == "image_servo_latest":
        return load_center(checked_reference(record["profile"], path.parent))
    if record.get("kind") != "image_gripper_center" or record.get("schema_version") != 1:
        raise ValueError("Expected an image gripper-center calibration")
    camera = json.loads(checked_reference(record["camera"], path.parent).read_text())
    checked_reference(record["image"], path.parent)
    if camera_signature(camera) != record["camera_signature"]:
        raise ValueError("Center camera signature mismatch")
    pixel(record["gripper_center_uv"], camera)
    validate_context(record["context"])
    return record, path


def validate_context(context):
    """Reject unusable declared conditions before publishing a reusable profile."""
    z, rpy, width = context["flange_z_m"], context["flange_rpy_rad"], context["gripper_width_m"]
    if (not np.isfinite(z) or z <= 0 or np.asarray(rpy).shape != (3,)
            or not np.isfinite(rpy).all() or not np.isfinite(width)
            or not 0 <= width <= .07 or not context["target_plane_note"].strip()):
        raise ValueError("请填写有效的米制高度/开度、三维弧度 RPY 和平面说明")


def calibration_record(kind, camera, selected, context, *, center=None, feature="lower_boundary_midpoint",
                       allow_center_width_transfer=False):
    """Define the desired feature pixel and the sign of the taught offset explicitly."""
    selected = pixel(selected, camera)
    validate_context(context)
    record = {
        "kind": "image_gripper_center" if kind == "gripper_center" else "placement_parallax",
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pixel_coordinates": "raw_color_pixels", "camera_signature": camera_signature(camera),
        "image_size_wh": [camera["width"], camera["height"]],
        "context": context, "context_source": "operator_declared_not_robot_feedback",
        "motion_commands_sent": False, "method": "manual_click_on_frozen_frame",
        "validity": "Only for this camera mounting, stream, tool pose, jaw width and target plane/feature.",
    }
    if kind == "gripper_center":
        record["gripper_center_uv"] = selected.tolist()
    else:
        if center is None or center["camera_signature"] != record["camera_signature"]:
            raise ValueError("Current camera differs from the gripper-center calibration")
        if center["context"] != context:
            source = center["context"]
            if (not allow_center_width_transfer
                    or {k: v for k, v in source.items() if k != "gripper_width_m"}
                    != {k: v for k, v in context.items() if k != "gripper_width_m"}):
                raise ValueError("Pose/width/plane context differs from the center calibration")
            record.update(center_width_transfer_unverified=True,
                          original_center_context=source,
                          center_width_transfer_assumption="Symmetric jaw opening preserves the fixed gripping axis.")
        grip = pixel(center["gripper_center_uv"], camera)
        record.update(
            gripper_center_uv=grip.tolist(), target_feature=feature,
            aligned_target_feature_uv=selected.tolist(),
            target_minus_gripper_offset_uv=(selected - grip).tolist(),
            desired_target_feature_uv=selected.tolist(),
            servo_error_definition="detected_target_feature_uv - desired_target_feature_uv",
            operator_confirmed_physically_aligned=True,
            meaning="Empirical aligned-image offset; includes feature geometry and parallax, not pure optical parallax.",
        )
    return record


def save_calibration(config, kind, sample, camera, point, context, *, center=None,
                     center_path=None, feature="lower_boundary_midpoint", teaching_metadata=None,
                     allow_center_width_transfer=False):
    """Keep versioned profiles as inputs and per-session evidence under runs."""
    if sample.color.shape[:2] != (camera["height"], camera["width"]):
        raise ValueError("Saved frame dimensions differ from the color intrinsics")
    record = calibration_record(kind, camera, point, context, center=center, feature=feature,
                                allow_center_width_transfer=allow_center_width_transfer)
    label = kind if teaching_metadata is None else f"box2_{teaching_metadata['slot']}_{kind}"
    output = output_directory("runs", "calibration", root=config.root, label=label)
    output.mkdir(parents=True, exist_ok=False)
    image_path = output / "wrist_original.png"
    camera_path = output / "camera_intrinsics.json"
    if not cv2.imwrite(str(image_path), sample.color):
        raise OSError("Could not save original frame")
    atomic_json(camera_path, camera)
    overlay = sample.color.copy()
    cv2.drawMarker(overlay, tuple(np.rint(point).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 21, 2)
    if center is not None:
        cv2.drawMarker(overlay, tuple(np.rint(center["gripper_center_uv"]).astype(int)),
                       (0, 255, 255), cv2.MARKER_TILTED_CROSS, 17, 2)
        record["center_profile"] = file_reference(center_path)
    if not cv2.imwrite(str(output / "overlay.png"), overlay):
        raise OSError("Could not save overlay")
    record.update(image=file_reference(image_path), camera=file_reference(camera_path),
                  frame={"host_monotonic_s": sample.timestamp,
                         "source_frame_number": sample.source_frame_number,
                         "source_timestamp_ms": sample.source_timestamp_ms},
                  evidence_directory=str(output))
    if teaching_metadata is not None:
        record.update(teaching=teaching_metadata, motion_commands_sent=True,
                      method="guarded_manual_xy_teaching_then_frozen_frame_click")
    profile = config.path(f"data/calibration/image_servo/{kind}/{output.name}.json")
    atomic_json(profile, record)
    atomic_json(output / "calibration.json", record)
    atomic_json(config.path(f"data/calibration/image_servo/{kind}_latest.json"),
                {"kind": "image_servo_latest", "profile": file_reference(profile)})
    print(json.dumps({"profile": str(profile), "evidence": str(output),
                      "selected_uv": list(point)}, ensure_ascii=False), flush=True)
    return profile


class CalibrationWindow:
    """Native-size Tk canvas: clicks always refer to the displayed frozen sample."""

    def __init__(self, config, kind, driver, center=None, center_path=None,
                 feature="lower_boundary_midpoint", physical_teaching=False, context_override=None):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.tk, self.Image, self.ImageTk = tk, Image, ImageTk
        self.config, self.kind, self.driver = config, kind, driver
        self.center, self.center_path, self.feature = center, center_path, feature
        self.sample = self.camera = self.point = None
        self.frozen = self.closed = False
        self.error = None
        self.window = tk.Tk()
        self.window.title("D435 夹爪中心标定" if kind == "gripper_center" else "D435 放置对准视差示教")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        settings = config["camera"]
        tk.Label(self.window, text=("点击夹爪夹持中心（点击即冻结）" if kind == "gripper_center" else
                                   f"先实际对准目标槽，再点击目标特征：{feature}"), font=("sans", 13)).pack()
        tk.Label(self.window, text="空格：冻结/继续   R：重新实时取景并清除点   Enter：保存   Q/Esc：退出\n"
                                  "原始像素显示，不缩放；绿十字=本次选择，黄叉=已标定夹爪中心").pack()
        self.canvas = tk.Canvas(self.window, width=settings["width"], height=settings["height"],
                                highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.click)
        self.canvas_image = self.canvas.create_image(0, 0, anchor="nw")
        if center is None:
            approach = load_settings(config.path("config/slot_approach.yaml"))
            context = {"flange_z_m": approach["target_flange_z_m"],
                       "flange_rpy_rad": approach["target_flange_rpy_rad"],
                       "gripper_width_m": approach["gripper_width_m"],
                       "target_plane_note": "box2 grid upper surface"}
        else:
            context = center["context"]
        if context_override is not None:
            context = context_override
        condition_note = ("最终点选条件（按阶段读取实际反馈检查 Z/姿态/开度）：" if physical_teaching else
                          "适用条件（人工填写，不读取机械臂；更换高度/姿态/开度/平面需重新标定）：")
        tk.Label(self.window, text=condition_note).pack()
        self.context_entries = {}
        for key, value in context.items():
            row = tk.Frame(self.window)
            row.pack(fill="x")
            tk.Label(row, text=key, width=23, anchor="w").pack(side="left")
            entry = tk.Entry(row, width=60)
            entry.insert(0, json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value)
            entry.pack(side="left")
            if center is not None:
                entry.configure(state="readonly")
            self.context_entries[key] = entry
        self.confirm = tk.BooleanVar(value=False)
        message = ("确认当前实际姿态、开度和平面符合上面条件" if center is None or context_override is not None else
                   "确认与中心标定条件相同，夹爪夹持轴已实际对准目标槽；不是仅按粗预测到位")
        tk.Checkbutton(self.window, text=message, variable=self.confirm).pack()
        self.status = tk.StringVar(value="实时取景中；尚未保存")
        tk.Label(self.window, textvariable=self.status, wraplength=660).pack()
        buttons = tk.Frame(self.window)
        buttons.pack()
        for text, action in (("冻结/继续", self.toggle), ("重新取景", self.resume),
                             ("保存", self.save), ("退出", self.close)):
            tk.Button(buttons, text=text, command=action).pack(side="left", padx=6)
        self.window.bind("<space>", lambda event: self.toggle() if not isinstance(event.widget, (tk.Entry, tk.Spinbox)) else None)
        self.window.bind("<Return>", lambda event: self.save() if not isinstance(event.widget, tk.Spinbox) else None)
        self.window.bind("<Escape>", lambda event: self.close())
        self.window.bind("<KeyPress>", self.key)

    def key(self, event):
        if isinstance(event.widget, self.tk.Entry):
            return
        if event.keysym.lower() == "r":
            self.resume()
        elif event.keysym.lower() == "q":
            self.close()

    def resume(self):
        self.point, self.frozen = None, False
        self.confirm.set(False)
        self.status.set("实时取景中；未保存当前选择")

    def toggle(self):
        if self.frozen:
            self.resume()
        elif self.sample is not None:
            self.frozen = True
            self.status.set("已冻结；点击所需中心")

    def click(self, event):
        if self.sample is None:
            return
        self.point = pixel([event.x, event.y], self.camera).tolist()
        self.frozen = True
        self.status.set(f"已冻结当前帧，选择像素 {self.point}；确认适用条件后按 Enter 保存")
        self.draw()

    def draw(self):
        image = self.sample.color.copy()
        if self.center is not None:
            cv2.drawMarker(image, tuple(np.rint(self.center["gripper_center_uv"]).astype(int)),
                           (0, 255, 255), cv2.MARKER_TILTED_CROSS, 17, 2)
        if self.point is not None:
            cv2.drawMarker(image, tuple(np.rint(self.point).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 21, 2)
        self.photo = self.ImageTk.PhotoImage(self.Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        self.canvas.itemconfigure(self.canvas_image, image=self.photo)

    def tick(self):
        if self.closed:
            return
        try:
            if not self.frozen:
                self.sample = self.driver.capture()
                self.camera = color_intrinsics(self.driver, self.sample, self.config["camera"])
                if self.center is not None and camera_signature(self.camera) != self.center["camera_signature"]:
                    raise ValueError("当前相机/内参与夹爪中心标定不一致，请重新标定")
                self.draw()
        except Exception as error:
            self.error = error
            self.close()
            return
        self.window.after(25, self.tick)

    def save(self):
        if self.point is None or not self.frozen:
            self.status.set("请先在图像中点击选择并冻结画面")
            return
        if not self.confirm.get():
            self.status.set("请核对实际姿态/对准状态，并勾选确认后保存")
            return
        try:
            values = {key: entry.get() for key, entry in self.context_entries.items()}
            context = {key: json.loads(values[key]) for key in
                       ("flange_z_m", "flange_rpy_rad", "gripper_width_m")}
            context["target_plane_note"] = values["target_plane_note"].strip()
            validate_context(context)
            profile = save_calibration(self.config, self.kind, self.sample, self.camera,
                                       self.point, context, center=self.center,
                                       center_path=self.center_path, feature=self.feature)
            self.status.set(f"保存成功：{profile}；R 可继续采样，Q 退出")
        except Exception as error:
            self.status.set(f"保存失败：{error}")

    def close(self):
        if not self.closed:
            self.closed = True
            self.window.destroy()

    def run(self):
        self.window.after(0, self.tick)
        self.window.mainloop()
        if self.error is not None:
            raise self.error


def main(kind, argv=None):
    parser = argparse.ArgumentParser(description="D435 独立图像标定；仅相机，不连接 CAN 或移动机械臂")
    parser.add_argument("--config", type=Path, help="V4 run_profile.yaml")
    if kind == "placement_parallax":
        parser.add_argument("--center", type=Path, help="夹爪中心 JSON；默认最近一次保存的标定")
        parser.add_argument("--feature", choices=("lower_boundary_midpoint", "slot_center"),
                            default="lower_boundary_midpoint", help="本次点击的目标特征，后续检测必须一致")
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    center = center_path = None
    if kind == "placement_parallax":
        try:
            center, center_path = load_center(args.center or config.path(
                "data/calibration/image_servo/gripper_center_latest.json"))
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"夹爪中心标定不可用：{error}；请先运行 record_gripper_center.py，或用 --center 指定有效版本")
    from ..hardware.ownership import DeviceLease
    from ..hardware.realsense_driver import WristCamera

    lease = DeviceLease(config)
    driver = window = None
    previous = signal.getsignal(signal.SIGTERM)

    def terminated(signum, frame):
        raise KeyboardInterrupt("terminated")

    try:
        signal.signal(signal.SIGTERM, terminated)
        keys = ("serial", "width", "height", "fps", "warmup_frames", "start_attempts",
                "frame_timeout_ms", "start_retry_delay_s", "auto_exposure", "exposure", "gain")
        driver = WristCamera(**{k: config["camera"][k] for k in keys if k in config["camera"]},
                             expected_model="D435", role="wrist", with_depth=False)
        driver.start()
        window = CalibrationWindow(config, kind, driver, center, center_path,
                                   getattr(args, "feature", "lower_boundary_midpoint"))
        window.run()
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if window is not None:
                window.close()
        finally:
            try:
                if driver is not None:
                    driver.stop()
            finally:
                lease.close()
                signal.signal(signal.SIGTERM, previous)
    return 0
