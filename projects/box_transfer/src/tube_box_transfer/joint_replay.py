"""Offline forward kinematics and mesh playback for the repository's Piper X."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

DESCRIPTION = (
    Path(__file__).resolve().parents[3]
    / "teleop/src/agx_arm_ros/src/agx_arm_description"
)
URDF = DESCRIPTION / "agx_arm_urdf/piper_x/urdf/piper_x_with_gripper_description.urdf"
ARM = tuple(f"joint{i}" for i in range(1, 7))


def joint_frames(samples):
    frames = []
    for i, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"点 {i+1} 缺少关节反馈")
        names, values = sample["joint_names"], sample["positions"]
        if len(names) != len(values) or len(set(names)) != len(names):
            raise ValueError(f"点 {i+1} 关节反馈格式错误")
        row = dict(zip(names, values))
        if not all(name in row for name in ARM) or not np.isfinite(values).all():
            raise ValueError(f"点 {i+1} 缺少有效的六轴反馈")
        frames.append(row)
    if not frames:
        raise ValueError("没有关节反馈")
    measured_width = all("gripper" in row for row in frames)
    return (
        np.array(
            [
                [row[n] for n in ARM] + [row["gripper"] if measured_width else 0.0]
                for row in frames
            ]
        ),
        measured_width,
    )


def origin(element):
    transform = np.eye(4)
    if element is not None:
        transform[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
    return transform


class Model:
    def __init__(self):
        root = ET.parse(URDF).getroot()
        self.links = {}
        for link in root.findall("link"):
            geometry = link.find("collision/geometry/mesh")
            if geometry is not None:
                file = geometry.get("filename").removeprefix(
                    "package://agx_arm_description/"
                )
                self.links[link.get("name")] = (
                    DESCRIPTION / file,
                    origin(link.find("collision/origin")),
                )
        self.joints = []
        for j in root.findall("joint"):
            axis = j.find("axis")
            mimic = j.find("mimic")
            self.joints.append(
                (
                    j.find("parent").get("link"),
                    j.find("child").get("link"),
                    j.get("type"),
                    origin(j.find("origin")),
                    (
                        np.fromstring(axis.get("xyz"), sep=" ")
                        if axis is not None
                        else None
                    ),
                    j.get("name") if mimic is None else mimic.get("joint"),
                    1.0 if mimic is None else float(mimic.get("multiplier", "1")),
                    0.0 if mimic is None else float(mimic.get("offset", "0")),
                )
            )

    def transforms(self, positions):
        values = dict(zip((*ARM, "gripper"), positions))
        world = {"world": np.eye(4)}
        for parent, child, kind, base, axis, name, multiplier, offset in self.joints:
            t = world[parent] @ base
            if kind != "fixed":
                value = values[name] * multiplier + offset
                if kind == "revolute":
                    t[:3, :3] = (
                        t[:3, :3] @ Rotation.from_rotvec(axis * value).as_matrix()
                    )
                elif kind == "prismatic":
                    t[:3, 3] += t[:3, :3] @ (axis * value)
                else:
                    raise ValueError(f"未知 URDF 关节类型 {kind}")
            world[child] = t
        return world


class Replay:
    def __init__(self, owner, samples, labels, demo=False):
        import tkinter as tk
        from tkinter import ttk

        self.frames, width = joint_frames(samples)
        if len(labels) != len(self.frames):
            raise ValueError("点位与关节记录数量不匹配")
        self.labels = labels
        self.model = Model()
        try:
            import vtk
            from vtk.util.numpy_support import vtk_to_numpy
        except ImportError as exc:
            raise ValueError("三维回放需要 python3-vtk9 或 pip 安装 vtk") from exc
        self.matrix_type = vtk.vtkMatrix4x4
        self.to_numpy = vtk_to_numpy
        self.scene = vtk.vtkRenderer()
        self.scene.SetBackground(0.91, 0.94, 0.96)
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetMultiSamples(0)
        self.window.SetSize(680, 440)
        self.window.AddRenderer(self.scene)
        self.actors = {}
        for name, (path, _) in self.model.links.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            reader = vtk.vtkSTLReader()
            reader.SetFileName(str(path))
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(reader.GetOutputPort())
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            color = (
                (0.23, 0.31, 0.39)
                if "gripper" in name or name == "base_link"
                else (0.48, 0.62, 0.72)
            )
            actor.GetProperty().SetColor(*color)
            self.scene.AddActor(actor)
            self.actors[name] = actor
        self.capture = vtk.vtkWindowToImageFilter()
        self.capture.SetInput(self.window)
        self.capture.ReadFrontBufferOff()
        self.capture.ShouldRerenderOff()
        cam = self.scene.GetActiveCamera()
        cam.SetPosition(0.95, -1.35, 0.85)
        cam.SetFocalPoint(0.12, 0, 0.30)
        cam.SetViewUp(0, 0, 1)
        cam.ParallelProjectionOn()
        # Fit the full trajectory once; keep the camera still during playback.
        bounds = []
        for row in self.frames:
            self.pose(row)
            bounds.append(self.scene.ComputeVisiblePropBounds())
        bounds = np.array(bounds)
        fit = bounds.min(axis=0)
        fit[1::2] = bounds.max(axis=0)[1::2]
        self.scene.ResetCamera(fit)
        self.win = tk.Toplevel(owner)
        self.win.title("Piper X · 三维示例" if demo else "Piper X · 关节轨迹")
        self.win.transient(owner)
        self.win.grab_set()
        self.image = ttk.Label(self.win)
        self.image.pack()
        self.drag = None
        self.image.bind("<ButtonPress-1>", lambda e: setattr(self, "drag", (e.x, e.y)))
        self.image.bind("<B1-Motion>", self.orbit)
        self.frame = 0
        self.end = 20 * (len(labels) - 1)
        self.timer = None
        self.slider = tk.Scale(
            self.win,
            from_=0,
            to=self.end,
            orient="horizontal",
            showvalue=False,
            command=self.seek,
        )
        self.slider.pack(fill="x")
        self.label = tk.StringVar()
        ttk.Label(self.win, textvariable=self.label).pack()
        ttk.Label(
            self.win,
            text=(
                "夹爪按记录开度显示"
                if width
                else "缺少完整夹爪反馈 · 两指以闭合参考姿态显示"
            )
            + "   ·   拖动画面旋转视角",
        ).pack()
        ttk.Button(self.win, text="播放 / 暂停", command=self.toggle).pack()
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.render()
        if self.end:
            self.toggle()

    def pose(self, row):
        world = self.model.transforms(row)
        for name, actor in self.actors.items():
            matrix = world[name] @ self.model.links[name][1]
            transform = self.matrix_type()
            transform.DeepCopy(matrix.ravel())
            actor.SetUserMatrix(transform)

    def render(self):
        import tkinter as tk

        i, step = divmod(self.frame, 20)
        row = (
            self.frames[i]
            + (self.frames[min(i + 1, len(self.frames) - 1)] - self.frames[i])
            * step
            / 20
        )
        self.pose(row)
        self.scene.ResetCameraClippingRange()
        self.window.Render()
        self.capture.Modified()
        self.capture.Update()
        pixels = self.to_numpy(
            self.capture.GetOutput().GetPointData().GetScalars()
        ).reshape(440, 680, 3)
        self.photo = tk.PhotoImage(
            master=self.win,
            data=b"P6\n680 440\n255\n" + pixels[::-1].tobytes(),
            format="PPM",
        )
        self.image.configure(image=self.photo)
        self.label.set(
            f"{i+1}/{len(self.labels)} · {self.labels[i]} · 开度参考 {1000*row[-1]:.1f} mm"
        )

    def orbit(self, event):
        if self.drag:
            x, y = self.drag
            cam = self.scene.GetActiveCamera()
            cam.Azimuth((x - event.x) * 0.5)
            cam.Elevation((event.y - y) * 0.5)
            cam.OrthogonalizeViewUp()
            self.drag = (event.x, event.y)
            self.render()

    def seek(self, value):
        self.frame = int(float(value))
        self.render()

    def toggle(self):
        if self.timer is not None:
            self.win.after_cancel(self.timer)
            self.timer = None
        elif self.end:
            if self.frame == self.end:
                self.slider.set(0)
                self.frame = 0
            self.timer = self.win.after(50, self.advance)

    def advance(self):
        self.frame = min(self.frame + 1, self.end)
        self.slider.set(self.frame)
        self.timer = self.win.after(50, self.advance) if self.frame < self.end else None

    def close(self):
        if self.timer is not None:
            self.win.after_cancel(self.timer)
        self.window.Finalize()
        self.win.destroy()
