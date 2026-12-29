"""Frozen dual-RGB inventory and independent recurrent policies. RGB inputs only."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .frozen.fine_tip import tip_net
from .frozen.near_actor import load_net
from .frozen.slot_mass import load_evidence
from .frozen.survey_net import LABELS

ROOT = Path(__file__).resolve().parent
PROFILE = json.loads((ROOT / "profile.json").read_bytes())
NETWORK = PROFILE["network"]
with (ROOT / "frozen/grid.csv").open(encoding="utf-8-sig") as stream:
    YAW = {r["slot"]: int(r["yaw_deg"]) for r in csv.DictReader(stream)}


def verify_assets() -> dict[str, str]:
    result = {}
    for name, expected in PROFILE["sha256_assets"].items():
        if hashlib.sha256((ROOT / "frozen" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen V10.2 input changed: {name}")
    for name, expected in PROFILE["actors"].items():
        result[name] = hashlib.sha256((ROOT / "models" / f"{name}.pt").read_bytes()).hexdigest()
        if result[name] != expected:
            raise ValueError(f"Checkpoint mismatch: {name}")
    return result


def slots(source: str, destination: str) -> tuple[str, str]:
    if source not in YAW or destination not in YAW or source[0] != "A" or destination[0] != "B":
        raise ValueError("只支持 A → B 中间 8×8 指定孔，行 BCDEFGHJ，列 2 至 9")
    return source, destination


def resize(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


def images(wrist: np.ndarray, side: np.ndarray, *, survey: bool) -> tuple[np.ndarray, np.ndarray]:
    if wrist.dtype != np.uint8 or side.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB")
    if side.shape == (480, 640, 3):
        side = resize(side, 160, 120)
    if side.shape != (120, 160, 3):
        raise ValueError("Expected original or 160 × 120 side RGB")
    if wrist.shape == (480, 640, 3):
        wrist = resize(wrist, 320, 240) if survey else wrist[144:464, 180:500]
    if wrist.shape != ((240 if survey else 320), 320, 3):
        raise ValueError("Unexpected wrist frame or crop")
    return wrist, side


def rotation(yaw_deg: int) -> np.ndarray:
    a = np.deg2rad(yaw_deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


@dataclass(frozen=True)
class Scene:
    pose: np.ndarray
    logits: np.ndarray
    xy_mm: np.ndarray

    def inventory(self) -> dict:
        return {rack: dict(zip(LABELS, (self.logits[i] > 0).tolist())) for i, rack in enumerate("AB")}

    def request(self, source: str, destination: str) -> Order:
        pair = slots(source, destination)
        ids = tuple(LABELS.index(n[1:]) for n in pair)
        return Order(self, pair, ids)


@dataclass(frozen=True)
class Order:
    scene: Scene
    pair: tuple[str, str]
    ids: tuple[int, int]

    @property
    def xy_mm(self) -> np.ndarray:
        return self.scene.xy_mm[[0, 1], self.ids].astype(float)

    @property
    def logits(self) -> np.ndarray:
        return self.scene.logits[[0, 1], self.ids]

    def check(self) -> None:
        if self.logits[0] <= 0:
            raise ValueError("predicted_empty_source")
        if self.logits[1] > 0:
            raise ValueError("predicted_occupied_destination")

    def memory(self, part: int, k: int, delta_local_mm: np.ndarray) -> np.ndarray:
        row, col = divmod(self.ids[part], 10)
        probs = torch.from_numpy(self.scene.logits[part]).sigmoid().numpy().reshape(10, 10)
        view = rotation(YAW[self.pair[part]])[:, 0]
        return np.r_[
            delta_local_mm,
            self.scene.pose[part, 2],
            view,
            np.eye(3)[k],
            probs[row - 1 : row + 2, col - 1 : col + 2].ravel(),
        ].astype(np.float32)


@dataclass(frozen=True)
class Prediction:
    raw_mm: np.ndarray
    recurrent_mm: np.ndarray
    model: str
    fine: str | None
    hidden_norm: float


class Policy:
    """Stateless weights. Each order owns the hidden state of its current stage."""

    def __init__(self):
        self.hashes = verify_assets()

        def path(key):
            return ROOT / "models" / (NETWORK[key] + ".pt")

        self.survey = load_evidence(path("survey"))
        self.actors = {}
        for key, part in (("pick", 0), ("place", 1), ("low", 1)):
            model, actual = load_net(path(key))
            if actual != part:
                raise ValueError(f"Invalid actor stage: {key}")
            self.actors[key] = model
        self.detail = [tip_net(path("pick_xy")), tip_net(path("place_xy"))]

    @torch.inference_mode()
    def locate(self, wrist: np.ndarray, side: np.ndarray) -> Scene:
        w, b = images(wrist, side, survey=True)
        pose, logits, _ = self.survey(torch.from_numpy(w)[None], torch.from_numpy(b)[None])
        xy = self.survey.coordinates(pose)
        scene = Scene(pose[0].numpy(), logits[0].numpy(), xy[0].numpy())
        if not all(np.isfinite(a).all() for a in (scene.pose, scene.logits, scene.xy_mm)):
            raise FloatingPointError("Nonfinite survey")
        return scene


class History:
    def __init__(self, policy: Policy, order: Order, *, low: bool = False):
        order.check()
        self.policy = policy
        self.order = order
        self.low = low
        self.reset()

    def reset(self) -> None:
        self.part = 0
        self.key = "pick"
        self.hidden = None

    def handoff(self) -> None:
        if self.part != 0:
            raise ValueError("Duplicate handoff")
        self.part = 1
        self.key = "low" if self.low else "place"
        self.hidden = None

    @torch.inference_mode()
    def step(self, wrist: np.ndarray, side: np.ndarray, k: int, memory: np.ndarray) -> Prediction:
        w, b = images(wrist, side, survey=False)

        def time_batch(a):
            return torch.from_numpy(a)[None, None]

        model = self.policy.actors[self.key]
        y, hidden = model(
            time_batch(resize(w, 160, 160)),
            time_batch(resize(b, 80, 60)),
            time_batch(memory),
            self.hidden,
        )
        base = y[0, 0].numpy().copy()
        raw = base.copy()
        fine = None
        if k in PROFILE["profile_levels"]:
            detail = np.ascontiguousarray(w[132:292, 84:244]) if self.part == 0 else resize(w, 160, 160)
            aux = torch.tensor([[k - 1, memory[2]]], dtype=torch.float32)
            xy = self.policy.detail[self.part](torch.from_numpy(detail)[None], aux)
            raw[:2] = xy[0].numpy()
            fine = NETWORK[("pick_xy", "place_xy")[self.part]]
        if not np.isfinite(raw).all() or not torch.isfinite(hidden).all():
            raise FloatingPointError("Nonfinite XYZ or GRU state")
        self.hidden = hidden
        return Prediction(raw, base, NETWORK[self.key], fine, float(hidden.norm()))
