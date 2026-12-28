"""Deployment contract shared by the validation client and CUDA worker."""
from collections import deque
import hashlib

import numpy as np


TASKS = {"roll-jepa": "place", "pick-roll-jepa": "pick"}
HORIZON = 16
HISTORY = 17
CHECKSUMS = {
    "place": "0ddb55a5f7b0ff419cc4843bd52d59b81adceec6d6b31e4e7f864a2751ca87b3",
    "pick": "cd657ce032530501d787e0da8471946dd03126bb8859f81c776e7b023872d3ac",
}


def checkpoint(project, task):
    return project / "output/roll_jepa/20261227_white_table" / task / "full50_42/policy.pt"


def verify_checkpoint(path, task):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[task]:
        raise ValueError(f"Roll-JEPA {task} 权重与已核验的 50 条全量模型不符")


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
