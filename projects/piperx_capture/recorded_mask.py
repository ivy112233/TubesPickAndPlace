"""Per-take D455 annotations. Never look up a mutable station calibration on replay."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .mask import Mask
from .mask_video import apply_labels
from .signals import FIELDS, FPS, NS, TOP
from .synchronization import VERSION


def source_id(raw):
    # Review changes the result and collection_trial attributes, not the paired streams.
    digest = hashlib.sha256(raw.attrs["calibration"].encode())
    keys = ["time_ns", "robot", f"{TOP}/time_ns", f"{TOP}/frame_number"]
    if raw.attrs.get("sync_version") == VERSION:
        keys.extend((f"{TOP}/robot", f"{TOP}/timing"))
    for key in keys:
        digest.update(raw[key][:].tobytes())
    return digest.hexdigest()


def paired_joints(raw, rows=slice(None)):
    """New files have exact D455 snapshot joints. Only legacy files need nearest-grid pairing."""
    stamps = raw[TOP]["time_ns"][:]
    if raw.attrs.get("sync_version") == VERSION:
        robot = raw[TOP]["robot"][:]
        if len(robot) != len(stamps):
            raise ValueError("D455 与逐帧关节长度不一致")
        return np.column_stack([robot[key] for key in FIELDS[9:15]])[rows]
    stamps = stamps[rows]
    grid, robot = raw["time_ns"][:], raw["robot"][:]
    if not len(grid) or len(grid) != len(robot) or np.any(np.diff(grid) <= 0):
        raise ValueError("D455 重标缺少有效关节时间轴")
    right = np.searchsorted(grid, stamps).clip(0, len(grid)-1)
    left = (right-1).clip(0)
    index = np.where(abs(grid[left]-stamps) <= abs(grid[right]-stamps), left, right)
    if np.any(abs(grid[index]-stamps) > (NS+FPS-1)//FPS):
        raise ValueError("D455 重标时相机与关节间隔超过一拍")
    return np.column_stack([robot[key] for key in FIELDS[9:15]])[index]


class RecordedMasks:
    """Use a single explicitly paired annotation for the GUI, CLI and training export."""
    def __init__(self, raw):
        self.original = raw[TOP]["mask"]
        self.config = json.loads(raw.attrs["calibration"])
        self.geometry = None
        path = Path(raw.filename).with_suffix(".d455.json")
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("format") != "piperx_d455_relabel_v1"
                or data.get("source_id") != source_id(raw)):
            raise ValueError("D455 重标文件与本条原片不匹配")
        self.joints = paired_joints(raw)
        simulated = bool(raw.attrs["sim"])
        try:
            self.config = apply_labels(self.config, [dict(joints_rad=q) for q in self.joints],
                                       data["labels"], simulated=simulated)
            self.geometry = Mask(self.config, simulated=simulated)
        except (TypeError, KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"D455 重标参数无效  {exc}") from exc

    def __getitem__(self, index):
        if self.geometry is None:
            return self.original[index]
        return self.geometry.stencil(self.joints[index])
