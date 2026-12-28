"""Use one registered image pair for both the GUI and the exact plan that is sent to the station."""

from __future__ import annotations

from copy import copy, deepcopy
from pathlib import Path

import numpy as np
from ppo import live
from ppo.calibration import rgb
from ppo.policy_io import Reading, ga
from v5_dual.preview import PlanOnly
from v5_dual.route import Route

from ..bridge import Handoff
from ..geometry import wrist_pixels
from ..policy import LABELS, YAW
from ..survey import Survey, side_reference


def select_order(survey: Survey, pair: tuple[str, str]) -> Survey:
    selected = copy(survey)
    selected.order = survey.scene.request(*pair)
    selected.order.check()
    selected.pair = selected.order.pair
    selected.marks = side_reference(selected.order)
    return selected


def overview(survey: Survey, folder: Path) -> dict:
    wrist, side = {}, {}
    for part, rack in enumerate("AB"):
        names = [name for name in YAW if name[0] == rack]
        requests = np.array([survey.scene.xy_mm[part, LABELS.index(name[1:])] for name in names])
        uv = wrist_pixels(requests, part)
        alt = rgb.project(np.c_[requests * 0.001, np.full(len(names), (rgb.RIM, rgb.CELL)[part])])
        wrist.update(zip(names, uv.round(3).tolist()))
        side.update(zip(names, alt.round(3).tolist()))
    return {
        "inventory": survey.inventory,
        "folder": str(folder.resolve()),
        "wrist": str((folder / "observation/wrist_original.png").resolve()),
        "side": str((folder / "survey_side_original.png").resolve()),
        "uv": [wrist, side],
        "yaw": YAW,
        "calibration": survey.calibration["record"],
    }


def high_pass(cfg, route: Route, capture=None) -> None:
    """Two empty sweeps at the existing carry height, returning through checked OBS3 each time."""
    for part, label in enumerate(("source_high", "target_high")):
        route.sweep(part, label, to_observation=False)
        if capture is not None:
            capture(label, route.current)
        route.sweep(part, "back_empty", to_observation=True)
        route.current = route.io.stationary(route.current)
        ga.verify_start(cfg, route.current.pose, route.current.q, route.current.width)


def prepare_order(
    survey: Survey, pair: tuple[str, str], start: Reading, cfg=None, profile=None
) -> tuple[Handoff, dict]:
    if cfg is None:
        cfg, _, profile = live.settings()
    current = select_order(survey, pair)
    handoff = Handoff.prepare(cfg, current, start, profile)
    p = handoff.plan
    planned = handoff.preview
    report = {
        "pair": pair,
        "yaw": [YAW[k] for k in pair],
        "grip": round(planned["nominal_close_z_mm"], 3),
        "descent_z": round(planned["descent_goal_z_mm"], 3),
        "release": round(float(planned["release_m"][2]) * 1000, 3),
        "place_goal": round(planned["place_goal_z_mm"], 3),
        "high": round(float(p.planes.flange_m[1, 1]) * 1000, 3),
        "align": round(p.reg.align_m * 1000, 3),
        "lift": round(float(planned["press"][0]["end_pose"][2]) * 1000, 3),
        "press": round(float(planned["press"][1]["end_pose"][2]) * 1000, 3),
        "carry": round(p.reg.carry_m * 1000, 3),
        "low": bool(p.planes.low),
        "ticks": int(planned["motion"]["ticks"]),
        "base_xy_mm": (p.reg.centres * 1000).round(3).tolist(),
        "logits": current.order.logits.tolist(),
    }
    if YAW[pair[1]] and p.reg is not p.place.grid:
        grid = p.place.grid.centres[1]
        report["place_grid_xy_mm"] = (1000 * grid).round(3).tolist()
        report["turned_bias_mm"] = (1000 * (p.reg.centres[1] - grid)).round(3).tolist()
    return handoff, report


def high_preview(handoff: Handoff) -> dict:
    p = handoff.plan
    io = PlanOnly(handoff.start.width, p.profile)
    route = Route(handoff.cfg, deepcopy(p.reg), handoff.start, io)
    high_pass(handoff.cfg, route)
    return {"segments": io.segments, "motion": route.report(), "hardware_operated": False}
