"""Diagnostics of existing release/withdrawal feedback. No press is issued."""

from pathlib import Path

import numpy as np
from ppo.policy_io import tool_xyz
from ppo.vision import read
from tube_sorting.common.workflow import central_auto
from tube_sorting.common.workflow import central_insert as insert

from .archive import events


def assess(folder: Path) -> dict:
    io = read(folder / "io.json")
    rows = events(folder)
    logged = {
        e["name"]: np.asarray(e["pose"])
        for e in rows
        if e["kind"] == "event" and e["name"] in ("release", "withdrawn")
    }
    info = {
        "kind": "recorded_press_only",
        "record": folder.name,
        "placement": io.get("placement"),
        "press_executed": io["press_executed"],
        "release_verified": io["release_verified"],
        "seating_verified": io["seating_verified"],
        "phases": [e["phase"] for e in rows if e["kind"] == "post_press"],
        "hardware_operated": False,
        "decision_sample_available": False,
    }
    if "release" not in logged:
        return info
    release = logged["release"]
    info.update(
        release_flange_mm=release[2] * 1000, station_shallow_reference_mm=insert.RELEASE_Z_M * 1000
    )
    if "withdrawn" in logged:
        raised = logged["withdrawn"]
        rise = raised[2] - release[2]
        info.update(
            rise_mm=rise * 1000,
            release_clearance_ok=rise >= insert.LIFT_CLEARANCE_M,
            lift_target_ok=abs(rise - insert.LIFT_COMMAND_M) <= central_auto.VERTICAL_Z_TOL_M,
            flange_xy_change_mm=1000 * np.linalg.norm(raised[:2] - release[:2]),
            tool_xy_change_mm=1000 * np.linalg.norm(tool_xyz(raised)[:2] - tool_xyz(release)[:2]),
        )
    if "verified_xy_m" in io:
        axis = np.asarray(io["verified_xy_m"])
        errors = {k: np.linalg.norm(tool_xyz(p)[:2] - axis) for k, p in logged.items()}
        info["axis_error_mm"] = {k: v * 1000 for k, v in errors.items()}
        info["old_ppo_xy_ok_at_event"] = {k: v <= insert.ARRIVAL_M for k, v in errors.items()}
    return info
