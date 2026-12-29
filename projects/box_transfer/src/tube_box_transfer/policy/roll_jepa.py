"""Deployment contract shared by the validation client and CUDA worker."""
from collections import deque
import hashlib

import numpy as np


HORIZON = 16
HISTORY = 17
CHECKSUMS = {
    "place": "0ddb55a5f7b0ff419cc4843bd52d59b81adceec6d6b31e4e7f864a2751ca87b3",
    "pick": "cd657ce032530501d787e0da8471946dd03126bb8859f81c776e7b023872d3ac",
}
E2_CHECKSUMS = {
    "place": "1010e8db2bed589da68838727ec7f5f16f7ec942e08ff1d5f9e1fd8589cb9ca4",
    "pick": "a1ee7bda0e93a6ef557c27f0f482f86696391fd0bf8a0a04abf04a78860de77f",
}
E3_C_CHECKSUMS = {
    "place": "07b60dd4872c25f44b684ae795e61096c1a24f2f1d79127074fafbd4cf262c1a",
    "pick": "ec4f5b4411a63ccfa09ffcfc29df239961377ccd90c111276df36f015beef588",
}
RELEASES = {
    "e0": ("roll-jepa", "output/roll_jepa/20261227_white_table", CHECKSUMS),
    "e2": ("roll-jepa-e2", "experiments/roll_jepa/e2_events_20261228/models", E2_CHECKSUMS),
    "e3-c": ("roll-jepa-e3-c", "experiments/roll_jepa/e3_history_20261228/models/E3-C", E3_C_CHECKSUMS),
}
POLICY_VERSIONS = {name: version for version, (name, _, _) in RELEASES.items()}


def _release(task, version):
    if version not in RELEASES or task not in CHECKSUMS:
        raise ValueError(f"未核验的 Roll-JEPA 任务或版本 {task}/{version}")
    return RELEASES[version]


def worker_kind(task, version="e0"):
    name, _, _ = _release(task, version)
    return ("pick-" if task == "pick" else "") + name


ROUTES = {worker_kind(task, version): (task, version) for version in RELEASES for task in CHECKSUMS}
TASKS = {kind: task for kind, (task, _) in ROUTES.items()}


def checkpoint(project, task, version="e0"):
    _, root, _ = _release(task, version)
    return project / root / task / "full50_42/policy.pt"


def verify_checkpoint(path, task, version="e0"):
    _, _, checksums = _release(task, version)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[task]:
        raise ValueError(f"Roll-JEPA {version.upper()} {task} 权重与已核验的 50 条全量模型不符")


class FeedbackHistory:
    """A preview is always tick zero. Never mix previews, goals or control runs."""

    def __init__(self):
        self.samples = deque(maxlen=HISTORY)
        self.last = None
        self.box = None

    def append(self, tick, state, box):
        if tick == 0:
            self.samples.clear()
            self.box = tuple(box)
        elif self.last is None or tick != self.last + 1:
            raise TimeoutError("Roll-JEPA 反馈历史不连续")
        elif tuple(box) != self.box:
            raise ValueError("Roll-JEPA 执行中目标框发生变化")
        self.last = tick
        self.samples.append(state.copy())
        return np.stack(self.samples)
