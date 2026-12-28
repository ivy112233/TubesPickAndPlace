"""The frozen V5 A2 pair, with the same RGB front end and independent GRUs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .front import Front
from .inference import NumpyPolicy

ROOT = Path(__file__).resolve().parent
REFERENCE = json.loads((ROOT / "reference.json").read_bytes())
SEEDS = (213, 419, 731)
with (ROOT / "grid.csv").open(encoding="utf-8-sig") as stream:
    YAW = {r["slot"]: int(r["yaw_deg"]) for r in csv.DictReader(stream)}


def verify_assets(*, samples: bool) -> None:
    for rel, expected in REFERENCE["hashes"].items():
        if samples or not rel.startswith("samples/"):
            if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
                raise ValueError(f"V5 文件与冻结版本不一致 {rel}")


def station_rgb(wrist_bgr: np.ndarray, side_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Live.pair returns raw wrist BGR and already converted side RGB."""
    from ppo.vision import check_frame

    check_frame(wrist_bgr)
    check_frame(side_rgb)
    return cv2.cvtColor(wrist_bgr, cv2.COLOR_BGR2RGB), cv2.resize(
        side_rgb, (160, 120), interpolation=cv2.INTER_AREA
    )


class Pair:
    def __init__(self, seed: int):
        self.seed = seed
        self.front = [Front(i) for i in (0, 1)]
        self.net = [NumpyPolicy(ROOT / "models" / "a2" / f"{seed}_{i}.npz") for i in (0, 1)]
        self.reset()

    def reset(self) -> None:
        for actor in self.net:
            actor.start()
        self.part = 0

    def handoff(self) -> None:
        if self.part != 0:
            raise RuntimeError("同一订单只能交接一次")
        self.net[1].start()
        self.part = 1

    def step(self, wrist_rgb: np.ndarray, side_rgb: np.ndarray) -> np.ndarray:
        if wrist_rgb.dtype != np.uint8 or wrist_rgb.shape not in ((480, 640, 3), (320, 320, 3)):
            raise ValueError("Expected V5 wrist RGB")
        if side_rgb.dtype != np.uint8 or side_rgb.shape != (120, 160, 3):
            raise ValueError("Expected V5 side RGB")
        wrist, side = self.front[self.part](wrist_rgb, side_rgb)
        self.match = wrist[:, 10].copy()
        raw = self.net[self.part].predict(wrist, side)
        if raw.shape != (3,) or not np.isfinite(raw).all():
            raise FloatingPointError("Invalid relative XYZ")
        return raw.copy()
