"""Offline TCP teaching. All positions refer to the tool centre, not the flange."""

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


DEFAULT_CAMERA_SIDE = "-y"


@dataclass(frozen=True)
class Point:
    name: str
    xyz_m: tuple
    quat_xyzw: tuple

    def __post_init__(self):
        if not self.name.strip() or len(self.xyz_m) != 3 or len(self.quat_xyzw) != 4:
            raise ValueError("点名称或维数无效")
        if not np.isfinite(self.xyz_m).all() or not math.isclose(
            np.linalg.norm(self.quat_xyzw), 1, abs_tol=1e-6
        ):
            raise ValueError("位姿无效")


def interpolate(a: Point, b: Point, t: float) -> Point:
    rot = Slerp([0, 1], Rotation.from_quat([a.quat_xyzw, b.quat_xyzw]))(t)
    xyz = (1 - t) * np.array(a.xyz_m) + t * np.array(b.xyz_m)
    return Point(b.name, tuple(xyz), tuple(rot.as_quat()))


class Session:
    def __init__(
        self,
        directory: Path,
        backend="simulation",
        frame="sim_base",
        tool="sim_gripper",
    ):
        self.metadata = dict(backend=backend, frame=frame, tool=tool)
        self.samples = []
        self.directory = directory
        self.path = directory / (
            datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex + ".json"
        )
        self.points: list[Point] = []
        self.current = Point("TCP", (0.3, 0.0, 0.25), (0.0, 0.0, 0.0, 1.0))
        self.adjusting = False

    def begin(self, camera_side=DEFAULT_CAMERA_SIDE):
        # With zero TCP angular offset the URDF finger travel is along flange X
        # and reach is along flange Z. Base +X is forward, +Y left, +Z up.
        if camera_side not in ("+y", "-y"):
            raise ValueError("camera_side must describe the flange +Y or -Y side")
        sign = 1 if camera_side == "+y" else -1
        axes = [[0, 0, 1], [0, sign, 0], [-sign, 0, 0]]
        q = Rotation.from_matrix(axes).as_quat()
        self.metadata.update(level_quat_xyzw=q.tolist(), camera_side_flange=camera_side)
        self.current = Point("TCP", self.current.xyz_m, tuple(q))
        self.adjusting = True

    def jog(self, axis: int, step: float):
        if not 0 <= axis < 6 or not math.isfinite(step):
            raise ValueError("无效步长")
        if axis < 3:
            xyz = list(self.current.xyz_m)
            xyz[axis] += step
            self.current = Point("TCP", tuple(xyz), self.current.quat_xyzw)
        else:
            delta = Rotation.from_rotvec(np.eye(3)[axis - 3] * step)
            q = delta * Rotation.from_quat(self.current.quat_xyzw)
            self.current = Point("TCP", self.current.xyz_m, tuple(q.as_quat()))

    def confirm(self, name: str, feedback=None):
        if not self.adjusting:
            raise ValueError("请先开始采点")
        point = Point(name.strip(), self.current.xyz_m, self.current.quat_xyzw)
        points = [*self.points, point]
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(
                    schema_version=1,
                    **self.metadata,
                    feedback=[*self.samples, feedback],
                    updated_at=datetime.now(timezone.utc).isoformat(),
                    points=[asdict(p) for p in points]
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
        tmp.replace(self.path)
        self.samples.append(feedback)
        self.points = points
        self.adjusting = False


def load_trajectory(path: Path):
    record = json.loads(path.read_text())
    if record["schema_version"] != 1 or record["backend"] not in (
        "simulation",
        "piper_x",
    ):
        raise ValueError("请选择本工具保存的轨迹")
    points = [Point(**row) for row in record["points"]]
    if not points:
        raise ValueError("轨迹没有点")
    return points, record.get("feedback")


def load_points(path: Path) -> list[Point]:
    return load_trajectory(path)[0]
