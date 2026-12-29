"""Read existing, paired station files without initializing a camera, CAN or driver."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from ppo import vision
from ppo.calibration.settings import GRID
from ppo.policy import require
from ppo.policy_io import Reading
from ppo.slots import locations
from ppo.vision import read

from .geometry import wrist_pixels
from .policy import Policy
from .survey import Survey


def rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def observation(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    return rgb(folder / "observation/wrist_original.png"), rgb(folder / "survey_side_original.png")


def read_start(folder: Path) -> Reading:
    s = read(folder / "start.json")
    return Reading(np.asarray(s["tcp"]), np.asarray(s["q"]), s["width_m"], 0.0)


def read_survey(folder: Path, pair: tuple, policy: Policy, frames=None) -> Survey:
    obs = folder / "observation"
    frame = read(obs / "frame.json")
    require(frame["quality"]["stationary"], "Observation must be stationary")
    d = GRID["side"]
    side = {
        "serial": d["serial"],
        "matrix": d["K"],
        "distortion": d["distortion"],
        "width": d["size"][0],
        "height": d["size"][1],
    }
    checked = vision.Survey(pair, read(obs / "camera_intrinsics.json"), side)
    survey = Survey(checked, policy)
    survey.register(*(observation(folder) if frames is None else frames), frame["T_base_flange"], None)
    return survey


def events(folder: Path) -> list[dict]:
    return [json.loads(row) for row in (folder / "live.jsonl").read_text().splitlines()]


def inspect_survey(folder: Path, pair: tuple, policy: Policy) -> dict:
    survey = read_survey(folder, pair, policy)
    order = survey.order
    return {
        "pair": pair,
        "images": folder.name,
        "inventory": survey.inventory,
        "logits": order.logits,
        "network_xy_mm": order.xy_mm,
        "side_uv": survey.marks.uv,
        "wrist_uv": [wrist_pixels(xy, i)[0] for i, xy in enumerate(order.xy_mm)],
        "slot_base_mm": 1000 * locations(survey, pair),
        "side_intrinsics_source": "station GRID file, archived serial not observed",
        "calibration_scope": survey.calibration["scope"],
        "ready_for_planning": bool(order.logits[0] > 0 and order.logits[1] <= 0),
        "poses": survey.poses,
        "plane_reference": survey.calibration["record"],
        "hardware_operated": False,
    }
