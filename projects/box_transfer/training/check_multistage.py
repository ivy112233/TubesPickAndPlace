"""Replace the D455 box in paired recordings, keeping the wrist and arm state fixed."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_multistage import load_stage, predict_ticks
from replay_placement_matrix import GOALS, TRACES, read_live
from train_multistage import BASELINE, CAMERAS, HORIZON, RUN, stage_path
from relative_tcp import tcp_poses
from tube_box_transfer.policy.multistage import EventFSM, StationTrialV2, push_progress


def compare(source, policies, ref=None, push_window=HORIZON):
    trace, original = TRACES[source]
    points = [(p.phase, p.tick) for p in read_live(source, trace, original)]
    history = list(read_live(source, trace, original, history_window=HORIZON))
    index = {p.tick: i for i, p in enumerate(history)}
    episode = dict(qpos=np.stack([p.qpos[-1] for p in history]))
    # The inference batch builder expects an action array to specify sequence length.
    episode["action"] = np.zeros_like(episode["qpos"])
    episode[CAMERAS[1]] = np.stack([p.wrist[-1] for p in history])
    frames = {key: np.stack([p.global_images[key][-1] for p in history]) for key in GOALS}
    for stage, axis in (("carry", 0), ("push", 1)):
        chosen = [(phase, t) for phase, t in points if (phase == "push") == (stage == "push")]
        ticks = sorted({j for _, t in chosen for j in range(max(0, t-HORIZON+1), t+1)})
        rows = np.array([index[j] for j in ticks])
        for name in ("baseline", stage):
            x = {}
            for key in GOALS:
                episode[CAMERAS[0]] = frames[key]
                if "push_progress_mean" in policies[name][1]:
                    goal = np.reshape(GOALS[key], (2, 2)).mean(0)
                    y = 1000*tcp_poses(episode["qpos"][rows, :6])[0][:, 1]
                    episode["push_progress"] = np.zeros((len(history), 2), dtype=np.float32)
                    episode["push_progress"][rows] = push_progress(
                        y, np.maximum.accumulate(y), EventFSM(ref, goal).end_y)
                x[key] = predict_ticks(policies[name], episode, rows)
            diff = (x["lower"]-x["upper"])[..., axis]*1000
            if name == "push" and push_window != HORIZON:
                diff = StationTrialV2.push_offsets(diff)
            for phase, tick in chosen:
                window = push_window if name == "push" else HORIZON
                origins = np.arange(max(0, tick-window+1), tick+1)
                ids = np.searchsorted(ticks, origins)
                # The measured anchor cancels separately at every query.
                delta = np.average(diff[ids, tick-origins], weights=np.exp(-.01*np.arange(len(ids))))
                yield dict(source=source, model="baseline" if name == "baseline" else "multistage",
                           phase=phase, tick=tick, ensemble_mm=float(delta),
                           step8_mm=float(diff[ids[-1], 7]), expected=int(delta > 0 if axis else delta < 0))


def check(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    protocol = json.loads((run/"protocol.json").read_text())
    report = json.loads((run/"results.json").read_text())
    progress = report.get("push_progress", False)
    ref = json.loads((run/"feedback.json").read_text())["reference"] if progress else None
    paths = {"baseline": BASELINE, **{s: stage_path(run, s, progress) for s in ("carry", "push")}}
    policies = {k: load_stage(path, k, protocol, progress) for k, path in paths.items()}
    rows = [r for s in ("red", "green") for r in compare(s, policies, ref, report.get("push_window", HORIZON))]
    with (run/"swaps.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name in ("baseline", "multistage"):
        for phase in ("early", "middle", "late", "push"):
            group = [r for r in rows if r["model"] == name and r["phase"] == phase]
            print(name, phase, sum(r["expected"] for r in group), "/", len(group),
                  "median mm", np.median([r["ensemble_mm"] for r in group]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    check(parser.parse_args().run)
