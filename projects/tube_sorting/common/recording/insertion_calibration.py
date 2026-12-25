"""Fit J3 thresholds from human-labelled MoveJ trials and replay the same detector."""

import csv
import json
import math
from pathlib import Path

from .obstruction_monitor import KEYS, ObstructionMonitor
from .storage import fingerprint
from tube_sorting.common.calibration.camera.records import file_reference


def replay(rows, config, thresholds):
    """Use the online motion/persistence rules, including fresh-frame pauses."""
    monitor = ObstructionMonitor(config, announce=False)
    monitor.use_frozen_thresholds(thresholds)
    for row in rows:
        monitor.process(row)
    return monitor.first_alert, monitor.active_frames


def read_rows(path):
    """Reject bad source clocks instead of treating repeated frames as new data."""
    rows, previous = [], {}
    with path.open() as stream:
        for raw in csv.DictReader(stream):
            row = {"phase": raw["phase"]}
            fields = ("elapsed_s", "flange_z_m", "tcp_source_unix_s", "joint3_source_unix_s",
                      "j3_window_mean_diff_nm", "j3_fast_slow_diff_nm")
            row.update({k: float(raw[k]) for k in fields})
            row.update({k: int(raw[k]) for _, _, k in KEYS})
            host = float(raw["host_unix_s"])
            for field in ("tcp_source_unix_s", "joint3_source_unix_s"):
                stamp = row[field]
                if (not math.isfinite(stamp) or not -.02 <= host-stamp <= .25
                        or stamp < previous.get(field, stamp)):
                    raise ValueError("stale/regressed source timestamps")
                previous[field] = stamp
            if not math.isfinite(row["flange_z_m"]) or not math.isfinite(row["elapsed_s"]):
                raise ValueError("non-finite pose/time")
            for _, field, ready in KEYS:
                if row[ready] and not math.isfinite(row[field]):
                    raise ValueError("ready feature is not finite")
            rows.append(row)
    return rows


def calibrate(sessions):
    """Propose the lowest per-feature threshold with no normal replay triggers.

    These are calibration-set results, not held-out validation or physical labels.
    Failed, unconfirmed and old MoveL fragments never determine thresholds.
    """
    trials, excluded, protocol = [], [], None
    for source in dict.fromkeys(Path(p).resolve() for p in sessions):
        session = json.loads((source / "session.json").read_text())
        if session.get("collection_mode") != "torque_diagnostic":
            raise ValueError(f"Expected human-labelled torque session: {source}")
        for folder in sorted((source / "attempts").glob("attempt_*")):
            try:
                meta = json.loads((folder / "metadata.json").read_text())
                label = meta.get("operator_label")
                if (meta.get("status") != "completed" or not meta.get("condition_confirmed")
                        or label not in ("normal", "blocked")):
                    raise ValueError("not a completed human-confirmed trial")
                candidate = meta.get("obstruction_protocol")
                from tube_sorting.common.motion.insertion_movej import DEFAULTS
                if (not candidate or candidate.get("method") != DEFAULTS["method"]
                        or meta.get("descent_execution_method") != candidate["method"]):
                    raise ValueError("old/unknown motion method; MoveJ data required")
                if meta.get("record_end_reason") not in ("goal_reached", "operator_stop"):
                    raise ValueError("hardware/motion fault")
                if label == "normal" and meta["record_end_reason"] != "goal_reached":
                    raise ValueError("normal trial did not reach endpoint")
                rows = read_rows(folder / "samples.csv")
                _, active = replay(rows, candidate["monitor_config"],
                                   {name: 1e100 for name, _, _ in KEYS})
                if not active:
                    raise ValueError("no detector-ready descending frames")
            except (ValueError, OSError, KeyError) as error:
                excluded.append({"path": str(folder), "reason": str(error)})
                continue
            if protocol is not None and candidate != protocol:
                raise ValueError("Mixed motion/feature protocols; calibrate each configuration separately")
            protocol = candidate
            trials.append({"label": label, "rows": rows, "path": str(folder),
                           "metadata": file_reference(folder / "metadata.json"),
                           "samples": file_reference(folder / "samples.csv")})
    normal = [trial for trial in trials if trial["label"] == "normal"]
    blocked = [trial for trial in trials if trial["label"] == "blocked"]
    if not normal or not blocked:
        raise ValueError("Need both human-confirmed normal and blocked MoveJ trials; old data is not reused")
    config, thresholds = protocol["monitor_config"], {}
    for name, field, ready in KEYS:
        candidates = sorted({1e-12, *(max(1e-12, row[field]) for trial in normal
                                    for row in trial["rows"] if row["phase"] == "descending" and row[ready])})
        lo, hi = 0, len(candidates)-1
        while lo < hi:
            mid = (lo+hi)//2
            values = {key: candidates[mid] if key == name else 1e100 for key, _, _ in KEYS}
            triggered = any(replay(t["rows"], config, values)[0] is not None for t in normal)
            if triggered:
                lo = mid+1
            else:
                hi = mid
        thresholds[name] = candidates[lo]
    results = []
    for trial in trials:
        alert, active = replay(trial["rows"], config, thresholds)
        results.append({k: v for k, v in trial.items() if k != "rows"} |
                       {"triggered": alert is not None, "first_alert": alert, "active_frames": active})
    fp = sum(t["label"] == "normal" and t["triggered"] for t in results)
    tp = sum(t["label"] == "blocked" and t["triggered"] for t in results)
    return {"schema_version": 1, "kind": "insertion_obstruction_calibration",
            "status": "candidate", "protocol": protocol, "protocol_sha256": fingerprint(protocol),
            "thresholds_nm": thresholds, "trials": results, "excluded": excluded,
            "replay": {"normal_trials": len(normal), "blocked_trials": len(blocked),
                       "false_positives": fp, "true_positives": tp, "false_negatives": len(blocked)-tp},
            "meaning": "Threshold proposal and replay on calibration data; not held-out accuracy. Human labels remain authoritative."}


def load_profile(path, protocol):
    """Require an exact controller/feature match before applying saved thresholds."""
    profile = json.loads(Path(path).read_text())
    if (profile.get("kind") != "insertion_obstruction_calibration"
            or profile.get("protocol") != protocol
            or profile.get("protocol_sha256") != fingerprint(protocol)):
        raise ValueError("受阻标定与当前MoveJ控制/速度/配置不匹配，禁止混用旧数据")
    values = {name: float(profile["thresholds_nm"][name]) for name, _, _ in KEYS}
    if not all(math.isfinite(v) and v > 0 for v in values.values()):
        raise ValueError("Invalid obstruction calibration thresholds")
    return values
