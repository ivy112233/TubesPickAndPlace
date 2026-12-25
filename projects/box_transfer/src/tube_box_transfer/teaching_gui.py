import argparse
import math
import warnings
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from scipy.spatial.transform import Rotation

from .motion.teaching import DEFAULT_CAMERA_SIDE, Session, interpolate, load_trajectory

ROOT = Path(__file__).resolve().parents[2]


class Teacher:
    def __init__(
        self, win, arm=None, namespace="simulation", camera_side=DEFAULT_CAMERA_SIDE
    ):
        self.win, self.arm = win, arm
        mode = "piper_x" if arm else "simulation"
        self.session = Session(
            ROOT / "data/teaching" / mode,
            mode,
            "base_link" if arm else "sim_base",
            mode,
        )
        self.session.metadata["namespace"] = namespace
        self.camera_side = camera_side
        self.error = ""
        self.last_jog = None
        self.jog_count = 0
        self.playing = False
        win.title("试管盒点位示教 · " + mode)
        self.status = tk.StringVar(value="待机")
        self.name = tk.StringVar(value="point_01")
        bar = ttk.Frame(win)
        bar.pack()
        ttk.Entry(bar, textvariable=self.name, width=18).pack(side="left")
        for title, fn in [
            ("开始采点 / 调平", self.begin),
            ("确认保存", self.save),
            ("回放本次", self.play),
            ("打开轨迹", self.open),
            ("三维示例", self.demo),
        ]:
            ttk.Button(bar, text=title, command=lambda f=fn: self.action(f)).pack(
                side="left"
            )
        if arm:
            ttk.Button(
                bar, text="原位接管 CAN", command=lambda: self.action(self.take_control)
            ).pack(side="left")
            ttk.Button(bar, text="采用当前实测位置", command=self.accept_feedback).pack(
                side="left"
            )
            ttk.Button(
                bar, text="复核并返回待机", command=lambda: self.action(self.recheck)
            ).pack(side="left")
        steps = ttk.Frame(win)
        steps.pack(pady=4)
        self.point_to_point = tk.BooleanVar(value=False)
        if arm:
            ttk.Checkbutton(
                steps,
                text="微调用 MoveP 点到点（路径可弯曲）",
                variable=self.point_to_point,
            ).pack(side="left")

        self.translation_mm = tk.StringVar(value="1")
        self.rotation_deg = tk.StringVar(value="1")
        for label, variable in (
            ("平移距离 (mm)", self.translation_mm),
            ("旋转角度 (°)", self.rotation_deg),
        ):
            ttk.Label(steps, text=label).pack(side="left", padx=(8, 2))
            ttk.Entry(steps, width=7, textvariable=variable).pack(side="left")
        gripper = ttk.Frame(win)
        gripper.pack(pady=3)
        ttk.Label(gripper, text="夹爪目标开度 (0–100 mm)").pack(side="left")
        self.gripper_input = tk.StringVar()
        ttk.Entry(gripper, textvariable=self.gripper_input, width=7).pack(
            side="left", padx=4
        )
        ttk.Button(
            gripper, text="设置开度", command=lambda: self.action(self.set_gripper)
        ).pack(side="left")
        self.gripper_text = tk.StringVar(
            value="等待夹爪反馈" if arm else "模拟开度：未设置"
        )
        ttk.Label(gripper, textvariable=self.gripper_text, width=38).pack(
            side="left", padx=6
        )
        jog = ttk.Frame(win)
        jog.pack()
        for i, axis in enumerate(("X", "Y", "Z", "Rx", "Ry", "Rz")):
            for sign in (-1, 1):
                ttk.Button(
                    jog,
                    text=axis + ("+" if sign > 0 else "−"),
                    width=4,
                    command=lambda i=i, s=sign: self.action(lambda: self.jog(i, s)),
                ).pack(side="left")
        ttk.Label(
            win,
            text="基座坐标 · 点击轴按钮执行输入的距离或角度 · 左图 XY 俯视，右图 XZ 侧视",
        ).pack()
        feedback_panel = ttk.LabelFrame(
            win, text="实测 TCP · base_link" if arm else "模拟 TCP · sim_base"
        )
        feedback_panel.pack(fill="x", padx=8)
        self.feedback_text = tk.StringVar(value="等待 TCP 反馈" if arm else "")
        ttk.Label(
            feedback_panel, textvariable=self.feedback_text, justify="left", width=85
        ).pack(anchor="w", padx=8, pady=4)
        self.jog_feedback = tk.StringVar(value="尚无微调指令")
        ttk.Label(win, textvariable=self.jog_feedback).pack()
        self.canvas = tk.Canvas(win, width=740, height=310, bg="white")
        self.canvas.pack()
        ttk.Label(win, textvariable=self.status).pack()
        win.protocol("WM_DELETE_WINDOW", self.close)
        self.draw([], self.session.current)
        win.after(30, self.tick)

    def close(self):
        if self.arm:
            self.arm.close()
        self.win.destroy()

    def action(self, fn):
        try:
            if self.playing or (self.arm and self.arm.target):
                raise ValueError("请等待当前动作结束")
            fn()
        except Exception as exc:
            messagebox.showerror("示教", str(exc))

    def accept_feedback(self):
        try:
            if self.arm.accept_feedback():
                self.status.set("已结束本次跟踪，可继续微调或保存实测点")
        except ValueError as exc:
            messagebox.showerror("示教", str(exc))

    def set_gripper(self):
        try:
            width_mm = float(self.gripper_input.get())
        except ValueError:
            raise ValueError("请输入 0 至 100 之间的开度，单位 mm") from None
        if not 0 <= width_mm <= 100:
            raise ValueError("夹爪开度范围为 0 至 100 mm")
        if self.arm:
            if self.error:
                raise ValueError(self.error)
            self.arm.set_gripper_width(width_mm)
            self.status.set(f"已发送夹爪目标开度 {width_mm:g} mm")
        else:
            self.gripper_text.set(f"模拟开度 {width_mm:g} mm")

    def tick(self):
        point = None
        if self.arm:
            try:
                was_active = self.arm.target is not None
                self.arm.poll()
                if was_active and self.arm.target is None:
                    self.status.set("控制器空闲，可继续微调或记录实测点")
                elif self.arm.target is not None:
                    if self.arm.joints_still():
                        self.status.set(
                            "反馈持续静止；确认机械臂已停止后，可点“采用当前实测位置”"
                        )
                    else:
                        self.status.set("指令已发送，正在跟踪实测位置")

                point, age = self.arm.tcp_feedback()
                self.show_feedback(
                    point,
                    f"采样距今 {age*1000:.0f} ms · {self.arm.motion_block() or 'CAN 控制就绪'}",
                )
                if self.arm.joints and not self.error:
                    self.arm.observed()
            except Exception as exc:
                if point is None:
                    self.feedback_text.set(str(exc))
                if self.arm.target:
                    self.arm.target = None
                    self.session.adjusting = False
                    self.error = str(exc)
                    self.status.set(f"当前动作已中止 · {exc} · 停稳后可复核")
            try:
                self.gripper_text.set(f"实测开度 {self.arm.gripper_width_mm():.1f} mm")
            except ValueError as exc:
                self.gripper_text.set(str(exc))
            if point is not None and not self.playing:
                self.session.current = point
                self.draw(self.session.points, point)
        else:
            self.show_feedback(self.session.current, "模拟状态")
        self.win.after(50, self.tick)

    def show_feedback(self, point, freshness):
        # At pitch ±90° SciPy returns an equivalent Euler triplet with yaw zero.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Gimbal lock detected.*", category=UserWarning
            )
            roll, pitch, yaw = Rotation.from_quat(point.quat_xyzw).as_euler(
                "xyz", degrees=True
            )
        x, y, z = np.asarray(point.xyz_m) * 1000
        q = "  ".join(f"{v:+.4f}" for v in point.quat_xyzw)
        self.feedback_text.set(
            f"X {x:+.2f}    Y {y:+.2f}    Z {z:+.2f} mm      {freshness}\n"
            f"Roll {roll:+.2f}°    Pitch {pitch:+.2f}°    Yaw {yaw:+.2f}°\n"
            f"四元数 (x, y, z, w)    {q}"
        )

    def take_control(self):
        if not messagebox.askokcancel(
            "原位接管",
            "请确认已结束拖拽，机械臂静止，手已离开。发送保持当前六轴关节角的控制指令？",
        ):
            return
        # Refresh after the modal dialog before sampling the joint hold target.
        self.arm.poll()
        self.arm.take_control()
        self.status.set("已请求保持当前位姿，请查看实时控制模式反馈")

    def recheck(self):
        if not self.error:
            return
        block = self.arm.motion_block()
        if block or not self.arm.ready_for_next() or self.arm.arm_status.err_status:
            raise ValueError(block or "请等待控制器停稳且故障解除")
        self.session.current = self.arm.observed()
        self.error = ""
        self.status.set("已复核反馈，待机。需要时重新开始采点。")

    def actual(self):
        if self.error:
            raise ValueError(f"{self.error}。停稳后请点“复核并返回待机”。")
        return self.arm.observed() if self.arm else self.session.current

    def begin(self):
        self.last_jog = None
        self.jog_feedback.set("尚无微调指令")
        self.session.current = self.actual()
        self.session.begin(self.camera_side)
        if self.arm:
            try:
                self.arm.command(self.session.current, level_only=True)
            except Exception:
                self.session.adjusting = False
                raise
        self.draw(self.session.points, self.session.current)
        self.status.set("调平后可微调，再确认记录实测点")

    def jog(self, i, s):
        field = self.translation_mm if i < 3 else self.rotation_deg
        label = "平移距离 (mm)" if i < 3 else "旋转角度 (°)"
        try:
            magnitude = float(field.get())
        except ValueError:
            raise ValueError(f"{label}请输入正数") from None
        if not math.isfinite(magnitude) or magnitude <= 0:
            raise ValueError(f"{label}请输入有限正数")
        if i >= 3 and magnitude > 180:
            raise ValueError("单步旋转须在 180° 以内")
        step = magnitude / 1000 if i < 3 else math.radians(magnitude)
        start = self.actual()
        self.session.current = start
        self.session.jog(i, s * step)
        goal = self.session.current
        if self.arm:
            self.session.current = start
            self.arm.command(goal, point_to_point=self.point_to_point.get())
        self.jog_count += 1
        self.last_jog = start, goal, i, s * magnitude
        self.draw(self.session.points, self.session.current)

    def save(self):
        self.session.current = self.actual()
        self.session.confirm(self.name.get(), self.arm.feedback() if self.arm else None)
        self.name.set(f"point_{len(self.session.points)+1:02d}")
        self.status.set(
            f"已保存 {len(self.session.points)} 点 · 待机 · {self.session.path.name}"
        )
        self.draw(self.session.points, self.session.current)

    def draw(self, points, current):
        c = self.canvas
        c.delete("all")
        jog = self.last_jog if not self.playing else None
        bounds = [*points, current]
        if jog:
            start, goal, i, requested = jog
            bounds.extend([start, goal])
            axis_name = ("X", "Y", "Z", "Rx", "Ry", "Rz")[i]
            if i < 3:
                change = 1000 * (current.xyz_m[i] - start.xyz_m[i])
                unit = "mm"
            else:
                delta = (
                    Rotation.from_quat(current.quat_xyzw)
                    * Rotation.from_quat(start.quat_xyzw).inv()
                )
                change = math.degrees(delta.as_rotvec()[i - 3])
                unit = "°"
            self.jog_feedback.set(
                f"微调 #{self.jog_count} · {axis_name} 指令 {requested:+g} {unit} · "
                f"{'实测' if self.arm else '模拟'}变化 {change:+.2f} {unit}"
            )
        xyz = np.array([p.xyz_m for p in bounds])
        center = (xyz.max(0) + xyz.min(0)) / 2
        scale = 235 / max(0.06, float(np.ptp(xyz, axis=0).max()))
        rot = Rotation.from_quat(current.quat_xyzw).as_matrix()
        for pane, axis in enumerate((1, 2)):

            def xy(v):
                d = (np.array(v) - center) * scale
                return (185 + 370 * pane + d[0], 155 - d[axis])

            if jog and i < 3:
                sx, sy = xy(start.xyz_m)
                gx, gy = xy(goal.xyz_m)
                c.create_line(sx, sy, gx, gy, dash=(3, 2), fill="#68777c")
                c.create_oval(sx - 3, sy - 3, sx + 3, sy + 3, outline="#44545d")
                c.create_rectangle(gx - 4, gy - 4, gx + 4, gy + 4, outline="#bf6700")
            coords = [xy(p.xyz_m) for p in points]
            if len(coords) > 1:
                c.create_line(*coords, fill="#49768b")
            for i, (x, y) in enumerate(coords):
                c.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#49768b")
                c.create_text(x + 8, y - 10, text=str(i + 1))
            x, y = xy(current.xyz_m)
            for j, color in enumerate(("red", "green", "blue")):
                c.create_line(
                    x, y, x + 24 * rot[0, j], y - 24 * rot[axis, j], fill=color, width=3
                )
            c.create_text(24 + 370 * pane, 15, text=("XY", "XZ")[pane])
        c.create_text(
            370,
            295,
            text="TCP (mm)    " + "    ".join(f"{x*1000:.1f}" for x in current.xyz_m),
        )

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("轨迹", "*.json")])
        if path:
            self.play(*load_trajectory(Path(path)))

    def demo(self):
        from .joint_replay import ARM, Replay

        rows = [
            [0, 0, 0, 0, 0, 0, 0.06],
            [0.4, 0.5, -0.5, 0, 0.3, 0, 0.06],
            [0.4, 0.5, -0.5, 0, 0.3, 0, 0.01],
        ]
        Replay(
            self.win,
            [dict(joint_names=[*ARM, "gripper"], positions=r) for r in rows],
            ["示例起点", "示例接近", "示例闭合"],
            demo=True,
        )

    def play(self, points=None, samples=None):
        if points is None:
            samples = self.session.samples
        points = list(self.session.points if points is None else points)
        if not points:
            raise ValueError("请先采集点位")
        if samples and any(s is not None for s in samples):
            from .joint_replay import Replay

            Replay(self.win, samples, [p.name for p in points])
            return
        self.playing = True

        def frame(k):
            i, t = divmod(k, 25)
            p = (
                points[-1]
                if i >= len(points) - 1
                else interpolate(points[i], points[i + 1], t / 25)
            )
            self.draw(points, p)
            self.status.set("离线回放 · " + p.name)
            if k < 25 * (len(points) - 1):
                self.win.after(40, lambda: frame(k + 1))
            else:
                self.playing = False

        frame(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ros-namespace", help="连接独立运行的 Piper X 控制节点，例如 /box_arm"
    )
    parser.add_argument(
        "--camera-side",
        choices=("+y", "-y"),
        default=DEFAULT_CAMERA_SIDE,
        help="水平抓取的翻腕方向，默认 -y；另一方向用 --camera-side=+y",
    )
    args = parser.parse_args()
    win = tk.Tk()
    arm = None
    if args.ros_namespace:
        from .hardware.ros_arm import RosArm

        arm = RosArm(args.ros_namespace)
    Teacher(win, arm, args.ros_namespace or "simulation", args.camera_side)
    win.mainloop()
