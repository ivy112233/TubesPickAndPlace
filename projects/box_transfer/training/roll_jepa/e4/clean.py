"""Exploratory, post-inspection sensitivity of E4-C to tracking before painting the prompt."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from ..e1_eval import measure
from ..e2.events import E0, load_weights
from ..evaluate import paired
from ..prepare import SOURCES, manifest, sha256
from ..train import SEEDS, dataset, split, training_config
from .cache import DESIGN, E2
from .data import replace
from .features import geometry, encode
from .policy import Replay
from .train import fit


def original_geometry(run, task, trial, digest):
    root = run/"clean/tracks"
    if sha256(root/"manifest.json") != digest:
        raise ValueError("Different raw tracks")
    path = root/task/f"{trial:02d}.npz"
    info = json.loads((root/"manifest.json").read_text())
    record, = [r for r in info["episodes"] if (r["task"],r["trial"]) == (task,trial)]
    if (sha256(path) != record["tracks_sha256"]
            or sha256(Path(__file__).with_name("clean_track.py")) != info["code_sha256"]):
        raise ValueError("Different tracker")
    with np.load(path) as f:
        if f["prompt"].tolist() != record["prompt"]:
            raise ValueError("Prompt changed")
        return geometry(task, f["prompt"], f["tracks"])


def train(run, task, logger):
    ids, held = split(task, False)
    base = run/"models/E4-C"/task
    common = training_config(4000, "roll_jepa.e4.clean")
    digest = sha256(run/"clean/tracks/manifest.json")
    data, stats = dataset(E0/"cache"/task, ids)
    replace(run, task, ids, data, stats)
    extra = np.concatenate([encode(original_geometry(run, task, t, digest), "E4-C") for t in ids])
    data["state"] = torch.cat([data["state"], torch.from_numpy(extra).cuda()], dim=1)
    data["weights"], events = load_weights(E2, task, False, data["valid"])
    for seed in SEEDS:
        name = f"roll_{seed}"
        cfg = json.loads((base/name/"protocol.json").read_text())
        if (cfg["events_sha256"] != events or cfg["train_trials"] != ids or cfg["validation_trials"] != held
                or cfg["seed"] != seed or cfg["experiment"] != "E4-C" or cfg["design_sha256"] != sha256(DESIGN)):
            raise ValueError("Unexpected reference")
        cfg.update(command=common["command"], clean_sha256=digest,
                   additional="Post-hoc E4-C, track raw before drawing the same prompt")
        cfg["code"].update({f"e4/{k}.py":sha256(DESIGN.with_name(k+".py")) for k in ("clean","clean_track")})
        fit(run/"clean/models"/task/name, data, stats, cfg, logger)


@torch.inference_mode()
def compare(run, logger):
    torch.set_num_threads(4)
    records, report = [], {}
    for task in SOURCES:
        _, rows, held = manifest(task)
        primary = "push_y_mae_mm" if task=="place" else "reach_abs_delay_frames"
        summary = report[task] = dict(primary=primary)
        for seed in SEEDS:
            model = Replay(run/"clean/models"/task/f"roll_{seed}/policy.pt", task)
            for t in held:
                ep = torch.load(E0/"cache"/task/f"{t:02d}.pt", weights_only=True, map_location="cpu")
                x, state = model.episode(run, t, ep)
                raw = model.from_features(x, state)[0].numpy()
                _, scores = measure(task, rows[t-1], ep, raw)
                records.append(dict(task=task, seed=seed, trial=t, **scores))
        with (run/"eval/per_trial.csv").open() as f:
            paired_rows = {(int(r["seed"]),int(r["trial"])): r for r in csv.DictReader(f)
                           if r["task"] == task and r["model"]=="E4-C"}
        for k in sorted({"push_y_mae_mm", primary, "jaw_abs_delay_frames","peak_abs_mm"}):
            a = np.array([r[k] for r in records if r["task"] == task], float).reshape(3,5)
            b = np.array([[paired_rows[s,t][k] or np.nan for t in held] for s in SEEDS], float)
            summary[k] = dict(clean=float(np.nanmean(a)) if np.isfinite(a).any() else None,
                              marked=float(np.nanmean(b)) if np.isfinite(b).any() else None,
                              clean_misses=int(np.isnan(a).sum()), marked_misses=int(np.isnan(b).sum()),
                              delta=paired(a,b) if np.isfinite(a+b).all() else None)
        logger.info("原片追踪 | %s | %s", task, summary[primary])
    with (run/"clean/predictions.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
    with (run/"clean/summary.json").open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    if args.score:
        compare(args.run, logger)
    else:
        for task in SOURCES:
            train(args.run, task, logger)


if __name__ == "__main__":
    main()
