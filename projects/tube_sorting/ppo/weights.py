"""Validate and install one trusted Grid02 TorchScript actor without device I/O."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

from .grid_input import DIM
from .policy import ROOT, require

MODEL = ROOT / "weights/actor.pt"


def _verified(path: Path) -> tuple[bytes, str]:
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    require(sha == path.with_suffix(".sha256").read_text().strip(),
            "Grid02 权重校验失败，请通过 python -m ppo.weights <actor.pt> 安装可信权重")
    return data, sha


def identity(path: Path = MODEL) -> str:
    return _verified(path)[1]


def _decode(data: bytes):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    actor = torch.jit.load(BytesIO(data), map_location="cpu").eval()
    with torch.inference_mode():
        for phase in (0., .5, 1.):
            obs = torch.zeros(1, DIM, dtype=torch.float64)
            obs[0, 0] = phase
            raw = actor(obs)
            require(isinstance(raw, torch.Tensor) and raw.shape == (1, 7)
                    and torch.is_floating_point(raw) and torch.isfinite(raw).all().item(),
                    "Grid02 需要 [1,42] 输入和 [1,7] 有限浮点输出")
    # Never carry probe calls into the control session.
    return torch.jit.load(BytesIO(data), map_location="cpu").eval()


def load(path: Path = MODEL):
    data, _ = _verified(path)
    return _decode(data)


def preview(path: Path = MODEL) -> dict:
    """Replay saved Grid02 policy inputs only, never a motion authorization."""
    data, sha = _verified(path)
    report = _check_samples(data, sha)
    require(sha == identity(path), "自检期间权重已改变")
    return report


def _check_samples(data: bytes, sha: str) -> dict:
    actor = _decode(data)
    with np.load(ROOT / "reference/preview.npz", allow_pickle=False) as samples:
        obs, expected = samples["obs"], samples["raw"]
        baseline = str(samples["actor_sha"])
    require(obs.shape == (886, DIM) and expected.shape == (886, 7)
            and np.isfinite(obs).all() and np.isfinite(expected).all(), "自检样例损坏")
    with torch.inference_mode():
        actual = torch.cat([actor(row[None]).clone() for row in torch.from_numpy(obs)]).numpy()
    require(actual.shape == expected.shape and np.isfinite(actual).all(), "Grid02 样例输出无效")
    error = float(np.max(np.abs(actual - expected)))
    if sha == baseline:
        require(error <= 1e-9, "原版权重未复现样例输出")
    return dict(actor=sha, baseline=baseline, steps=len(obs), max_error=error)


def install(source: Path, path: Path = MODEL) -> str:
    data = source.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    _check_samples(data, sha)
    # Until both replacements finish, readers reject any mismatched pair.
    for target, payload in ((path, data), (path.with_suffix(".sha256"), (sha+"\n").encode())):
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(payload)
        try:
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    require(identity(path) == sha, "安装期间权重已改变")
    return sha


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="离线核对当前权重，或安装一份可信的 Grid02 TorchScript 权重")
    cli.add_argument("actor", type=Path, nargs="?")
    args = cli.parse_args()
    if args.actor:
        install(args.actor)
    else:
        load()
    print(f"Grid02 · 42 → 7 · {identity()} · 仅验证模型接口，未连接设备")
