"""Identical observation processing for feature extraction and replay."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from tube_box_transfer.motion.relative_tcp import tcp_poses

HORIZON = 16
LAGS = (4, 16)
INPUT_DIM = 12 + 10 * len(LAGS)
WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
WEIGHTS_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


class SpatialFeatures(nn.Module):
    """One shared frozen ImageNet stem through layer3. Input is NHWC RGB uint8."""
    def __init__(self, weights=None):
        super().__init__()
        net = resnet18(weights=None)
        if weights is not None:
            net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.features = nn.Sequential(*list(net.children())[:7], nn.AvgPool2d(2))
        self.register_buffer("mean", torch.tensor([.485, .456, .406]))
        self.register_buffer("std", torch.tensor([.229, .224, .225]))
        self.requires_grad_(False).eval()

    def forward(self, rgb):
        x = (rgb.float() / 255 - self.mean) / self.std
        grid = self.features(x.permute(0, 3, 1, 2))
        return grid.flatten(2).transpose(1, 2).contiguous().half()


def context(qpos, uv):
    """One trajectory at 30 Hz. No pending command, time, or stage as input."""
    xyz, _ = tcp_poses(qpos[:, :6])
    state = np.column_stack((qpos, xyz))
    parts = [state, np.broadcast_to(uv, (len(state), 2))]
    for lag in LAGS:
        parts.append(state - state[np.maximum(np.arange(len(state)) - lag, 0)])
    return np.column_stack(parts).astype("f4")
