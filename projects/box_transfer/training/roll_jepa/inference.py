"""Offline inference only. A prediction is not an executable motion."""
import json
from pathlib import Path

import numpy as np
import torch

from relative_tcp import SPEC
from train_placement import CAMERAS, SIZE, normalized_goal_center
from .inputs import HORIZON, LAGS, SpatialFeatures, context
from .model import Policy
from .prepare import SOURCES, sha256


class ReplayPolicy:
    def __init__(self, path, task, device="cpu"):
        path = Path(path)
        complete = json.loads(path.with_name("complete.json").read_text())
        if sha256(path) != complete["policy_sha256"]:
            raise ValueError("Policy checksum mismatch")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        if (cfg["task"] != task or cfg["audit_sha256"] != SOURCES[task][2]
                or cfg["action_spec"] != SPEC or cfg["horizon"] != HORIZON
                or tuple(cfg["lags"]) != LAGS or cfg["fps"] != 30):
            raise ValueError("Task, time grid or coordinate system mismatch")
        self.config = cfg
        self.device = torch.device(device)
        self.stats = {key: value.to(device) for key, value in ck["stats"].items()}
        self.backbone = SpatialFeatures()
        self.backbone.load_state_dict(ck["backbone"])
        self.backbone.to(device=device, memory_format=torch.channels_last).eval()
        self.policy = Policy()
        self.policy.load_state_dict(ck["policy"])
        self.policy.to(device).eval()

    @torch.inference_mode()
    def from_features(self, x, state):
        stats = self.stats
        state = (state.to(self.device) - stats["state_mean"]) / stats["state_std"]
        pred, z = self.policy(x.to(self.device), state)
        return pred * stats["action_std"] + stats["action_mean"], z

    @torch.inference_mode()
    def predict(self, rgb, history, goal_xyxy, source_size=(640, 480), *, raw=False):
        """Two marked ACT-format views, last <=17 feedback samples, fixed D455 box.

        Only the global view carries the green rectangle. Use one continuous
        trajectory, oldest to current, with six joint radians and jaw width (m).
        Returns 16 relative TCP targets in m / rad / m. By default only the
        width is bounded to the demonstration range. Use raw=True for auditing.
        """
        rgb = np.asarray(rgb)
        history = np.asarray(history, dtype=np.float32)
        if rgb.shape != (len(CAMERAS), SIZE[1], SIZE[0], 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected two 120x160 RGB uint8 images, D455 then wrist")
        if (history.ndim != 2 or history.shape[1] != 7 or not 1 <= len(history) <= max(LAGS)+1
                or not np.isfinite(history).all()):
            raise ValueError("Expected 1–17 finite consecutive qpos samples ending at the query")
        uv = normalized_goal_center(goal_xyxy, source_size)
        state = torch.from_numpy(context(history, uv)[-1:])
        x = self.backbone(torch.as_tensor(rgb, device=self.device))
        pred, _ = self.from_features(x.unsqueeze(0), state)
        result = pred[0].cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Non-finite chunk")
        if not raw:
            result[:, 6] = np.clip(result[:, 6], 0, .090)
        return result
