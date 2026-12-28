"""V10 RGB registration compatible with the workcell geometry and held-tube check."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ppo import vision
from ppo.calibration import rgb
from ppo.policy import require

from .geometry import compensate, field_pose, wrist_pixels
from .policy import LABELS, ROOT, Policy, slots


@dataclass(frozen=True)
class SideReference:
    pair: tuple[str, str]
    uv: np.ndarray
    shift: np.ndarray


def side_reference(order) -> SideReference:
    # The existing held-tube detector projects the shaft along the calibrated D415 ray.
    # It expects a pixel displacement from the nominal cell and does not need tag corners.
    nominal = rgb.policy_xy_mm(order.pair)
    z = np.array([rgb.RIM, rgb.CELL])
    uv = rgb.project(np.c_[order.xy_mm * 0.001, z])
    origin = rgb.project(np.c_[nominal * 0.001, z])
    return SideReference(order.pair, uv, uv[0] - origin[0])


class Survey:
    """Consume a station-validated camera pair. Do not use the old marker-based register()."""

    station = True

    def __init__(self, checked: vision.Survey, policy: Policy):
        self.pair = slots(*checked.pair)
        self.camera = checked.camera
        self.hand = checked.hand
        self.geometry = checked.geometry
        self.present = {}
        self.poses = {}
        self.policy = policy
        self.calibration = json.loads((ROOT / "station_alignment.json").read_bytes())
        self.slots = {
            rack: np.asarray([self.geometry["racks"][box]["slots_m"][k] for k in LABELS])
            for rack, box in zip("AB", "12")
        }

    def register(self, image: np.ndarray, side: np.ndarray, flange, out: Path | None) -> dict:
        vision.check_frame(image)
        vision.check_frame(side)
        self.scene = self.policy.locate(image, side)
        self.order = self.scene.request(*self.pair)
        self.inventory = self.scene.inventory()
        self.marks = side_reference(self.order)
        self.camera_m = vision.rigid(flange) @ self.hand
        self.uncorrected = {}
        for part, rack in enumerate("AB"):
            self.present[rack] = self.scene.logits[part] > 0
            field = self.slots[rack]
            height = self.geometry["racks"][str(part + 1)]["tube_mouth_height_m"]
            raw = field_pose(
                self.scene,
                part,
                field,
                height,
                np.asarray(self.camera["matrix"]),
                self.camera_m,
                self.calibration["plane"],
            )
            self.uncorrected[rack] = raw
            self.poses[rack] = compensate(raw, field.mean(0), self.calibration["racks"][rack])
        if out is not None:
            vision.save_rgb(out / "survey_wrist.png", image)
            vision.save_rgb(out / "survey_side_original.png", side)
            from tube_sorting.common.recording.storage import atomic_json

            atomic_json(out / "inventory.json", self.inventory)
        return {
            "pair": self.pair,
            "method": "dual_rgb_v10",
            "query_logits": self.order.logits,
            "wrist_uv": [wrist_pixels(xy, i)[0] for i, xy in enumerate(self.order.xy_mm)],
            "side_uv": self.marks.uv,
            "poses": self.poses,
            "reference": self.calibration["record"],
        }

    def register_order(self, start, profile: dict):
        from ppo import live
        from ppo.policy_io import Registration

        self.order.check()
        require(self.order.pair == self.pair, "Scene/order mismatch")
        ref, checked = live.geometry(self, profile)
        return Registration(self, ref, start.pose), checked
