"""Where did the training-only APE rule actually assign weight?"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from relative_tcp import tcp_poses
from .e1_eval import command_window
from .keyframes import DESIGN, E0, PROTOCOL, folder
from .metrics import _sustained
from .prepare import SOURCES, manifest, sha256
from .train import split


def count_windows(weights, control, events, cfg):
    """No validation frames, no missing-history prefix, no clipped event windows."""
    history = cfg["history"]
    valid = slice(history, len(weights))
    if (weights.shape != control.shape or weights.ndim != 1
            or not np.isin(weights, [1, cfg["weight"]]).all()
            or not np.array_equal(np.sort(weights), np.sort(control))
            or not np.all(weights[:history] == 1) or not np.all(control[:history] == 1)):
        raise ValueError("Unexpected frame weights or shuffled histogram")
    windows = {"all": valid}
    for name, tick in events.items():
        tick = int(tick)
        if tick - 15 < history or tick + 15 > len(weights):
            raise ValueError("Truncated event window")
        windows[name] = slice(tick - 15, tick + 15)
    return [dict(event=name, start=s.start, end=s.stop, frames=s.stop - s.start,
                 at_event=None if name == "all" else int(weights[events[name]] > 1),
                 E1=int((weights[s] > 1).sum()), shuffle=int((control[s] > 1).sum()))
            for name, s in windows.items()]


def expert_reach_tick(expert_y_mm, start, stop):
    """Exploratory alignment to e1_eval's 2 mm crossing, distinct from the stage label."""
    crossing = _sustained(expert_y_mm[start-30:stop] > expert_y_mm[start-1] + 2.)
    if crossing is None:
        raise ValueError("Expert reach not observed")
    return start - 30 + crossing


def inspect(run, task, full):
    trials, held = split(task, full)
    source = folder(run, task, full)
    summary = json.loads((source / "summary.json").read_text())
    path = source / "frames.npz"
    cache = E0 / "cache" / task
    index = json.loads((cache / "manifest.json").read_text())
    if (summary["train_trials"] != trials or summary["validation_trials"] != held
            or summary["design_sha256"] != sha256(DESIGN) or summary["weights_sha256"] != sha256(path)
            or summary["manifest_sha256"] != sha256(cache / "manifest.json")):
        raise ValueError("Inconsistent frame weights or data split")
    rows = {r["trial"]: r for r in manifest(task)[1]}
    records = []
    with np.load(path) as data:
        for t in trials:
            episode = cache / f"{t:02d}.pt"
            if sha256(episode) != index["episodes"][t-1]["cache_sha256"]:
                raise ValueError("Unexpected training data")
            ep = torch.load(episode, weights_only=True, map_location="cpu", mmap=True)
            y = ep["y"].numpy()
            tick = command_window(task, rows[t], ep["time_ns"].numpy(), y)
            opened, closed = np.flatnonzero(np.diff(y[:, 0, 6] > .07)) + 1
            events = dict(push_end=tick, jaw=opened if task == "place" else closed)
            if task == "pick":
                stage = rows[t]["stage_ticks"]
                events["reach"] = stage["grasp"]
                tcp_y = tcp_poses(ep["qpos"].numpy()[:, :6])[0][:, 1]
                events["reach_2mm"] = expert_reach_tick(
                    1000 * (tcp_y + y[:, 0, 1]), stage["grasp"], stage["close_on_box"])
            if len(data[f"E1_{t}"]) != len(y):
                raise ValueError("Mismatched weight and action counts")
            local = count_windows(data[f"E1_{t}"], data[f"shuffle_{t}"], events, PROTOCOL["ape"])
            records.extend(dict(task=task, split=source.name, trial=t, **row) for row in local)
    result = {}
    for event in dict.fromkeys(r["event"] for r in records):
        block = [r for r in records if r["event"] == event]
        total = {k: sum(r[k] for r in block) for k in ("frames", "E1", "shuffle")}
        result[event] = dict(**total, trials=len(block), with_keyframe=sum(r["E1"] > 0 for r in block),
                             exactly_at_event=None if event == "all" else sum(
                                 data_row["at_event"] for data_row in block))
    if result["all"]["E1"] != result["all"]["frames"] * PROTOCOL["ape"]["percent"] // 100:
        raise ValueError("Global keyframe fraction mismatch")
    return records, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    rows, totals = [], {}
    for task in SOURCES:
        totals[task] = {}
        for full in (False, True):
            records, result = inspect(args.run, task, full)
            totals[task][records[0]["split"]] = result
            rows.extend(records)
            logger.info("%s | %s | push end %s", task, records[0]["split"], result["push_end"])
    report = json.dumps(totals, indent=2, allow_nan=False) + "\n"
    dest = args.run / "audit"
    dest.mkdir(exist_ok=False)
    with (dest / "windows.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest / "coverage.json").write_text(report)


if __name__ == "__main__":
    main()
