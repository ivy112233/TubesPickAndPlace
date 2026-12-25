"""Numbered paired runs have their own identifiers, separate from placement-only trials."""
from collections import Counter
import json
import math
from pathlib import Path

from .placement_session import Attempt, COLORS, SIDES, WEIGHTS


def load_cycle_plan(path):
    plan = json.loads(path.read_text())
    rows = plan["trials"]
    if (not plan["plan_id"] or plan["arm"] != "B" or plan["side"] not in SIDES.values()
            or plan["target_successful_pairs"] != 50
            or [r["trial"] for r in rows] != list(range(1, 51))):
        raise ValueError("需要 B 臂有效盒座 1–50 号配对计划")
    quotas = {(q["color"], q["weight_tier"]): q["pairs"] for q in plan["quotas"]}
    if Counter((r["color"], r["weight_tier"]) for r in rows) != quotas:
        raise ValueError("配对计划的颜色和重量配额不符")
    for row in rows:
        if (not row["color"] or row["color"] not in COLORS or not row["weight_tier"]
                or row["weight_tier"] not in WEIGHTS or not row["cell"]
                or not all(math.isfinite(row[k]) for k in ("x_mm", "push_mm"))):
            raise ValueError(f"第 {row['trial']} 组配置不完整")
    return plan


def _read(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def read_cycle_progress(place_root: Path, pick_root: Path, plan):
    """Only a single matched pair can fulfill a row. Never splice retries together."""
    latest = {}
    rows = {r["trial"]: r for r in plan["trials"]}
    for manifest in sorted(place_root.glob("*/episode.json")):
        place = manifest.parent
        pickup = pick_root / place.name
        first = _read(manifest)
        if first.get("cycle_plan_id") != plan["plan_id"]:
            continue
        sample = first.get("cycle_sample")
        if not isinstance(sample, dict):
            continue
        n = sample.get("trial")
        if n not in rows or (n in latest and latest[n].complete):
            continue
        row = rows[n]
        side = first.get("parameters", {}).get("side")
        if side not in SIDES.values():
            continue

        def matches(episode, task):
            return (episode.get("cycle_plan_id") == plan["plan_id"]
                    and episode.get("cycle_id") == place.name and episode.get("task") == task
                    and episode.get("cycle_sample") == row
                    and episode.get("parameters", {}).get("side") == side
                    and episode.get("cycle_trial", {}).get("x_m") == row["x_mm"] / 1000
                    and episode.get("push_mm") == row["push_mm"])

        if not matches(first, "place_on_table"):
            continue
        result = _read(place/"result.json")
        mark = _read(place/"placement_mark/bbox.json")
        second = _read(pickup/"episode.json")
        end = _read(pickup/"result.json")
        source = second.get("source", {})
        holding = second.get("handover", {}).get("holding")
        operator_monitored = second.get("table_pick_profile", {}).get("holding_check") == "operator"
        if result.get("outcome") == "color_mismatch" or result.get("box_color") not in (None, row["color"]):
            status = "待重采 · 颜色不符"
        elif not (result.get("outcome") == "success" and result.get("box_color") == row["color"]
                  and _read(place/"capture.json").get("complete") is True
                  and mark.get("camera") == "global_d455" and mark.get("frame_index") is not None
                  and mark["frame_index"] == result.get("settled_frame")):
            status = "待重采 · 放盒未完成"
        elif not (matches(second, "pick_from_table") and source.get("color") == row["color"]
                  and Path(source.get("placement", "")).name == place.name
                  and second.get("recording_start") == "pickup_start_settled"
                  and second.get("recording_end") == "handover_settled"
                  and holding == ("unknown" if operator_monitored else "held")
                  and end.get("outcome") == "success" and end.get("recording") == "complete"
                  and _read(pickup/"capture.json").get("complete") is True):
            status = "待重采 · 取盒未完成"
        else:
            status = "已配对"
        latest[n] = Attempt(row, status == "已配对", status, first.get("mass_g"), side)
    return latest
