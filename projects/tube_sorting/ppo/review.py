"""Read an existing stream log. Standard library only, no device access or writes."""
from __future__ import annotations

import argparse
import json
from math import dist
from pathlib import Path


def stats(values: list[float]) -> dict:
    if not values:
        return {}
    values = sorted(values)
    def quantile(q):
        p = (len(values)-1)*q
        i = int(p)
        return values[i] + (p-i)*(values[min(i+1, len(values)-1)] - values[i])
    return dict(n=len(values), median=round(quantile(.5), 4),
                p95=round(quantile(.95), 4), peak=round(values[-1], 4))


def read(folder: Path) -> dict:
    def report(name):
        path = folder / name
        return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}

    summary, io = report("complete.json"), report("io.json")
    pair = summary.get("pair") or report("operator.json").get("pair")
    out = dict(run=folder.name, pair=pair, status=summary.get("status", "incomplete"),
               actor=summary.get("actor"), simulated=report("mock.json").get("virtual_plant"),
               hold=summary.get("hold", report("failure_hold.json")), events={},
               jaw_requests=io.get("jaw_requests", []),
               release_verified=io.get("release_verified", False),
               seating_verified=io.get("seating_verified", False),
               press_executed=io.get("press_executed", False),
               operator_confirmed_seated=io.get("operator_confirmed_seated", False),
               press_retracted=io.get("press_retracted", False))
    failure = folder / "failure.txt"
    if failure.exists():
        out["status"] = "aborted"
        out["error"] = failure.read_text(encoding="utf8").strip().splitlines()[-1]
    file = folder / "live.jsonl"
    if not file.exists():
        if not failure.exists() and not summary:
            raise ValueError("No stream evidence in directory")
        out["hardware_opened"] = summary.get("hardware_opened")
        return out
    prev = None
    intervals, lags, sends, errors = [], [], [], []
    longest = {}
    previous_tick = None
    commands = decisions = pauses = 0
    before_insert = released = False
    with file.open(encoding="utf8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                out["truncated_at_line"] = i
                break
            kind = row["kind"]
            if kind == "policy":
                decisions += 1
                continue
            if kind == "insert_wait":
                prev = None  # feedback-only interval, no command queued
                continue
            if kind in ("fine", "fine_response"):
                prefix = "dest_" if pair and row.get("slot") == pair[1] else ""
                if kind == "fine":
                    out.setdefault(prefix + "fine_attempts", []).append(row["attempt"])
                    prev = None
                    pauses += 1
                else:
                    rounds = out.setdefault(prefix + "fine_rounds", [])
                    if row["responded"]:
                        rounds.append(row["attempt"])
                continue
            if kind == "dest_check":
                out.setdefault("dest_checks_m", []).append(row["residuals_m"])
                continue
            if kind == "source_check":
                out.setdefault("source_checks", []).append(row["residuals_px"])
                continue
            if kind == "approach" and row.get("accepted"):
                out.setdefault("moving_frames", []).append([row["slot"], row["k"]])
                continue
            if kind == "event":
                out["events"][row["name"]] = row["k"]
                before_insert |= row["name"] == "dest_verified"
                released |= row["name"] == "release"
                if not row["dry_projection"] and row["name"] not in ("initial_open", "withdrawn"):
                    prev = None  # exclude explicit camera/jaw/settling barriers
                    pauses += 1
                continue
            if kind != "command":
                continue
            commands += 1
            sent = row["issued_s"]
            sends.append(1000*(row["completed_s"] - sent))
            if prev is not None:
                delta = 1000*(sent - prev)
                intervals.append(delta)
                if delta > longest.get("ms", 0):
                    longest = dict(ms=round(delta, 3), k=row["k"], tick=commands,
                                   percent=row["percent"], boundary=row["k"] != previous_tick)
            prev, previous_tick = sent, row["k"]
            # This is command lead on the pre-dispatch sample, not settled accuracy.
            errors.append(1000*dist(row["pose"][:3], row["measured_pose"][:3]))
            if before_insert and not released and not row.get("simulated", False):
                lags.append(1000*abs(row["pose"][2]-row["measured_pose"][2]))
    out.update(commands=commands, decisions=decisions, planned_pauses_between_commands=pauses,
               active_interval_ms=stats(intervals), longest_active_interval=longest,
               intervals_over_two_ticks=sum(x > 2000/120 for x in intervals),
               send_ms=stats(sends), target_lead_mm=stats(errors))
    if io.get("jaw_requests") and lags:
        out["insert_z_lead_mm"] = stats(lags)
    for key in ("tracking", "tracking_stop", "lift_confirmed", "insert_waits",
                "destination_verified", "placement", "release_z_m"):
        if key in io:
            out[key] = io[key]
    if summary.get("pick_only"):
        out.update(pick_only=True, transfer_started=summary["transfer_started"],
                   held_width_m=summary["held_width_m"], held_force_n=summary["held_force_n"])
    return out


def main():
    p = argparse.ArgumentParser(description="只读分析连续控制日志，不会连接设备。")
    p.add_argument("run", type=Path, help="运行目录或 output/ppo 或 experiments/ppo 下的目录名")
    args = p.parse_args()
    folder = args.run
    if folder.parent == Path(".") and not folder.exists():
        project = Path(__file__).resolve().parents[1]
        candidates = [project / parent / folder for parent in ("output/ppo", "experiments/ppo", "ppo/runs")]
        folder = next((path for path in candidates if path.is_dir()), candidates[0])
    print(json.dumps(read(folder), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
