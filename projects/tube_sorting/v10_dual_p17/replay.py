"""Fixed-history diagnostics. A different decision never changes a recorded next frame."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from ppo import live
from ppo.policy_io import tool_xyz
from ppo.vision import read
from tube_sorting.common.recording.central_pick import CONTACT_MIN_N, CONTACT_SAMPLES
from v5_dual.route import turn
from v5_dual.servo import confirm_close, confirm_insert

from .archive import events, read_start, read_survey, rgb
from .capture import calibrated_review, needs_still_review, paired_capture, still_result
from .controller import prepare
from .frames import Planes
from .policy import History, Policy


def _corrected_stop(rows, views):
    """Only count exposures tagged for the stop after the logged K2 correction."""
    if len(views) < 2 or not views[-2].get("p1_extra_correction"):
        return None, None
    before, last = [
        i for i, e in enumerate(rows)
        if e["kind"] in ("v5_rgb", "v10_rgb") and e["part"] == 0 and e["k"] == 2
    ][-2:]
    if not any(e["kind"] == "correction" and e["stage"] == 0 and e["k"] == 2
               for e in rows[before + 1:last]):
        return None, None
    selected = calibrated_review(views[-1])
    if selected is None:
        return None, None
    tail = rows[last + 1:]
    if not (tail and tail[0]["kind"] == "pick_still_start"
            and tail[0].get("after_correction") and tail[0]["parent"] == selected["parent"]):
        return selected, None
    frames = []
    for e in tail[1:]:
        if e["kind"] not in ("rgb", "pick_still_frame", "pick_still_result"):
            break
        frames.append(e)
        if e["kind"] == "pick_still_result":
            break
    return selected, frames


def insertion_record(folder: Path, io: dict) -> dict | None:
    """Describe a recorded shallow force stop. Never fabricate post-hold packets."""
    path = folder / "pick_evidence/feedback.jsonl"
    if not path.is_file() or not io.get("destination_verified"):
        return None
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    descent = [r for r in rows if r["phase"] == "down_01"]
    if not descent:
        return None
    last = descent[-1]
    force = last["force_n"]
    if not (last["fresh"] and force is not None and -CONTACT_MIN_N < force < 0.):
        return None
    after = [r for r in rows if r["phase"] == "insert_hold"
             and r["captured_at"] > last["captured_at"] and r["fresh"]]
    return dict(index=len(descent), force_n=force, floor_n=CONTACT_MIN_N,
                width_m=last["width_m"], flange_z_m=last["flange_pose"][2],
                new_samples=len({r["gripper_source_s"] for r in after}), required=CONTACT_SAMPLES,
                review_state=io.get("insert_review", {}).get("state"), outcome=None)


def placement_review(rows):
    """Preserve recorded auto-placement events. A saved decision is not a dispatch."""
    auto = any(r["kind"] == "operator_continue" and r.get("action") == "place_auto" for r in rows)
    checked = next((r for r in reversed(rows) if r["kind"] == "place_recheck"), None)
    return dict(authorized=auto, recheck=checked)


def replay(folder: Path, policy: Policy) -> dict:
    rows = events(folder)
    decisions = [r for r in rows if r["kind"] in ("v5_rgb", "v10_rgb")]
    if not decisions:
        raise ValueError("No paired V5/V10 decisions. PPO images require separate phase analysis.")
    pair = tuple(read(folder / "config_snapshot.json")["pair"])
    survey = read_survey(folder, pair, policy)
    cfg, _, profile = live.settings()
    plan = prepare(cfg, survey, read_start(folder), profile)
    controller_planes = plan.planes.flange_m.copy()
    # Recorded P3 K1 was at 263.4 mm. Never feed it to the GRU as a new 274 mm frame.
    legacy = any(e["part"] == 1 and "place_rim" not in e for e in decisions)
    if legacy:
        grid = plan.place.grid
        plan = replace(plan, reg=grid, planes=Planes.station(grid, plan.profile, plan.planes.low))
    elif any(
        e.get("place_rim") and np.array_equal(
            e["place_rim"]["approach_xy_m"], e["place_rim"]["grid_xy_m"]
        )
        for e in decisions
    ):
        # Rebuild the memory used when this view was recorded before turned calibration.
        plan = replace(plan, reg=plan.place.grid)
    history = History(policy, plan.order, low=plan.planes.low)
    captures = {r["label"]: r for r in rows if r["kind"] == "rgb"}
    trace = []
    for e in decisions:
        part, k, label = e["part"], e["k"], e["label"]
        if part != history.part:
            if part != 1:
                raise ValueError("Unexpected reversal of stage")
            history.handoff()
        pose = np.asarray(e["pose"])
        frames = [rgb(folder / f"{label}_{name}.png") for name in ("wrist", "side")]
        if not part and k == 2:
            before_k2 = copy(history)
        x = plan.decision(history, pose, k, *frames)
        if k == 2:
            confirm = confirm_insert if part else confirm_close
            after = np.asarray(e.get("after_inference_pose", pose))
            x["confirmation_height_mm"] = plan.planes.height_mm(part, k, after)
            x["network_confirmation_only"] = confirm(x["raw_mm"], x["confirmation_height_mm"])
            x["frame_confirmation_only"] = confirm(x["control_mm"], x["confirmation_height_mm"])
            if not part and trace and trace[-1]["k"] == 1 and x["frame_confirmation_only"]:
                x["p1_extra_correction"] = bool(
                    trace[-1]["bounded_mm"][:2] @ x["bounded_mm"][:2] > 0
                )
        x.update(
            label=label,
            flange_pose_m_rad=pose,
            q_rad=e["q"],
            recorded_raw_mm=e["raw_mm"],
            recorded_stage=e["kind"],
            pair_time_difference_ms=captures[label]["separation_ms"],
        )
        if trace and part == trace[-1]["part"]:
            last = trace[-1]
            delta = tool_xyz(pose) - tool_xyz(np.asarray(last["flange_pose_m_rad"]))
            last["recorded_tcp_delta_mm"] = 1000 * delta
            last["recorded_local_delta_mm"] = 1000 * (turn(pair[part]).T @ delta)
        trace.append(x)
    views = [r for r in trace if not r["part"] and r["k"] == 2]
    paired = paired_capture(views)
    stills = []
    review = None
    # A later retry or its stills cannot supply exposures at the first stop.
    first = calibrated_review(views[0]) if views else None
    first_recorded = first is not None and len(views) == 1 and any(
        r["kind"] == "pick_still_start" and r.get("first_stop")
        and r["parent"] == first["parent"] for r in rows
    )
    corrected, post_rows = _corrected_stop(rows, views)
    correction_recorded = post_rows is not None
    review_rows = post_rows if correction_recorded else rows
    if first_recorded or correction_recorded or (corrected is None and needs_still_review(views, paired)):
        for e in review_rows:
            if e["kind"] != "pick_still_frame":
                continue
            label = e["label"]
            pose = np.asarray(e["pose"])
            frames = [rgb(folder / f"{label}_{name}.png") for name in ("wrist", "side")]
            decision = plan.decision(
                copy(before_k2), pose, 2, *frames, at_rest=True, bank_seed=first_recorded
            )
            after = np.asarray(e["after_inference_pose"])
            stills.append(
                dict(
                    label=label,
                    pose=pose,
                    after_inference_pose=after,
                    confirmation_height_mm=plan.planes.height_mm(0, 2, after),
                    **decision,
                )
            )
        stopped = next(
            (e["stopped_height_mm"] for e in review_rows if e["kind"] == "pick_still_result"), None
        )
        review = still_result(views, stills, stopped)
        review["stopped_height_mm"] = stopped
    counts = [sum(x["part"] == i for x in trace) for i in range(2)]
    result = read(folder / "result.json")
    source_io = read(folder / "io.json")
    used = {x["label"] for x in decisions}
    interrupted = [
        name for name in captures
        if name.startswith(("pick_", "place_")) and "_K" in name and name not in used
    ]
    auto = placement_review(rows)
    high = []
    for e in rows:
        if e["kind"] == "place_axis":
            observed = plan.place.measure(
                rgb(folder / (e["label"] + "_wrist.png")), np.asarray(e["pose"]), plan.reg
            )
            tip = tool_xyz(np.asarray(e["after_inference_pose"]))[:2]
            high.append(dict(label=e["label"], pose=e["pose"], observed=observed,
                             error_mm=float(np.linalg.norm(observed["xy_m"] - tip) * 1000)))
    return {
        "kind": "recorded_rgb_only",
        "record": folder.name,
        "pair": pair,
        "counts": counts,
        "predictions": trace,
        "paired_capture": paired,
        "first_review": (
            dict(first, recorded=first_recorded, fresh_count=len(stills) if first_recorded else 0)
            if first else None
        ),
        "correction_review": (
            dict(corrected, recorded=correction_recorded,
                 fresh_count=len(stills) if correction_recorded else 0)
            if corrected else None
        ),
        "still_review": review,
        "still_frames": stills,
        "nominal_planes_m": controller_planes,
        "history_planes_m": plan.planes.flange_m,
        "legacy_place_history": legacy,
        "axis_checks": high,
        "auto_place": auto,
        "alignment_wait_stop": bool(
            not auto["authorized"] and "aligned_view" in captures and rows[-1]["kind"] == "stationary_stop"
            and not any(e["kind"] == "operator_continue" and e["stage"] == "aligned" for e in rows)
            and not source_io.get("destination_verified") and not source_io.get("release_attempted")
        ),
        "stopped_high": bool(
            high and "高位未对准" in (result.get("error") or "")
            and not source_io.get("destination_verified")
            and source_io.get("release_attempted") is False
            and source_io.get("press_executed") is False
        ),
        "source_status": result["status"],
        "source_error": result.get("error"),
        "uncommitted_images": interrupted,
        "insertion": insertion_record(folder, source_io),
        "source_io": {
            k: v
            for k, v in source_io.items()
            if k in ("grip_attempted", "lift_confirmed", "loaded_obs3", "release_attempted",
                     "press_executed", "seating_verified", "place_axis_stop")
        },
        "hardware_operated": False,
        "closed_loop_outcome": None,
        "note": "Only the recorded controller moved. Predicted corrections are not physical errors.",
    }
