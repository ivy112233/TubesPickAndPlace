"""Verify E2, phase folds, fixed-budget paired fits, and freeze a compact E3 run."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from common.diagnostics import configure_logging
from ..e2.events import E0, schedule
from ..prepare import PROJECT, SOURCES, sha256
from ..train import SEEDS, split
from .train import DESIGN, E2, GAP, LONG, PLAN, read_phase


def read(path):
    return json.loads(path.read_text())


def trace(path):
    return [{k: v for k, v in json.loads(line).items() if k != "seconds"}
            for line in path.read_text().splitlines()]


def phases(run, task, full):
    ids, held = split(task, full)
    suffix = "full50" if full else "train45"
    folder = run / "phase" / task
    meta = read(folder / f"{suffix}.json")
    if (meta["manifest_sha256"] != sha256(E0 / "cache" / task / "manifest.json")
            or sorted(t for f in meta["folds"] for t in f["held"]) != ids
            or any(sorted(f["fit"] + f["held"]) != ids for f in meta["folds"])):
        raise ValueError("Phase split leakage")
    events = read(schedule(E2, task, full))["episodes"]
    scores = {}
    with np.load(folder / f"{suffix}.npz", allow_pickle=False) as data:
        for r in events:
            v = data[str(r["trial"])]
            if len(v) != r["frames"]:
                raise ValueError("Phase score length mismatch")
            for event, t in r["events"].items():
                scores.setdefault(event, []).append(float(v[t-15:t+15].mean()))
    return dict(global_mean=meta["mean"], at_cuts=meta["mean_at_cuts"],
                window_means={key: float(np.mean(v)) for key, v in scores.items()})


def audit(run):
    previous = (E2 / "SHA256SUMS").read_text().splitlines()
    for line in previous:
        digest, name = line.split("  ", 1)
        if sha256(E2 / name) != digest:
            raise ValueError(f"E2 reference changed: {name}")
    audit = dict(E2_files=len(previous), design_sha256=sha256(DESIGN), phase={}, verified={},
                 predictors={})
    for task in SOURCES:
        audit["phase"][task] = {k: phases(run, task, k == "full50") for k in ("train45", "full50")}
        for label in PLAN["variants"]:
            for full in ([False] if label == "C-random" else [False,True]):
                ids, held = split(task, full)
                for seed in SEEDS[:1] if full else SEEDS:
                    name = "full50_42" if full else f"roll_{seed}"
                    root = run / "models" / label / task / name
                    cfg = read(root / "protocol.json")
                    lines = trace(root / "train.jsonl")
                    original = E2 / "models" / task / name
                    last = read(root / "complete.json")
                    bundle = torch.load(root / "policy.pt", weights_only=True, map_location="cpu")
                    predictor = torch.load(root / "predictor.pt", weights_only=True, map_location="cpu")
                    # JSON serializes the tuple of motion lags as a list.
                    if (json.loads(json.dumps(bundle["config"], allow_nan=False)) != cfg or cfg["steps"] != 4000
                            or not predictor or not bundle["policy"]
                            or any(not torch.isfinite(v).all()
                                   for m in (predictor, bundle["policy"]) for v in m.values())):
                        raise ValueError(f"Invalid checkpoint contents: {root}")
                    if ("recovery_script_sha256" in cfg and
                            cfg["recovery_script_sha256"] != sha256(run / "logs/restart_b.py")):
                        raise ValueError("Recovery script mismatch")
                    if (cfg["experiment"] != label or cfg["seed"] != seed or cfg["task"] != task
                            or cfg["train_trials"] != ids or cfg["validation_trials"] != held
                            or cfg["e2_sha256"] != sha256(original / "policy.pt")
                            or cfg["design_sha256"] != sha256(DESIGN)
                            or cfg["events_sha256"] != sha256(schedule(E2, task, full))
                            or last["policy_sha256"] != sha256(root / "policy.pt")
                            or any(sha256(DESIGN.parents[1] / key) != value for key,value in cfg["code"].items())
                            or [l["step"] for l in lines] != [1,100,*range(250,4001,250)]):
                        raise ValueError(f"Inconsistent E3 checkpoint: {root}")
                    if label in GAP:
                        _, offsets, digest = read_phase(run, task, full, ids, held,
                                                       seed if label == "C-random" else None)
                        if offsets != cfg["circular_offsets"] or digest != cfg["phase_sha256"]:
                            raise ValueError("Unmatched transition schedule")
                        before = trace(original / "train.jsonl")[0]
                        if any(not np.isclose(lines[0][k], before[k], rtol=1e-6, atol=1e-8)
                               for k in ("l1_now","l1_next","latent_std","mse_future")):
                            raise ValueError("First forward pass diverged from E2")
                    if label == "E3-A":
                        if bundle["policy"]["state.0.weight"][:, LONG:].count_nonzero():
                            raise ValueError("E3-A still uses long history")
                    if full:
                        for device in ("cuda", "cpu"):
                            timing = read(root.parents[1] / "report" / f"verify_{device}.json")[task]
                            if timing["sha256"] != last["policy_sha256"]:
                                raise ValueError("Latency report mismatch")
                    audit["verified"][f"{label}/{task}/{name}"] = last["policy_sha256"]
                    audit["predictors"][f"{label}/{task}/{name}"] = sha256(root / "predictor.pt")
    interrupted = run / "logs/interrupted_b_pick_43/train.jsonl"
    if interrupted.exists():
        old = trace(interrupted)
        if old != trace(run / "models/E3-B/pick/roll_43/train.jsonl")[:len(old)]:
            raise ValueError("Restart mismatch")
        audit["matching_restart_rows"] = len(old)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    logger = configure_logging("tube_box_transfer", color=False)
    if (run / "SHA256SUMS").exists() or sha256(run / "design.json") != sha256(DESIGN):
        parser.error("Run sealed or design changed")
    for name, expected in {"live/trace":13140,"eval/profiles":4500, "eval/per_trial":150,
                           "probes/per_trial":150,"goal_box/per_trial":10}.items():
        with (run / f"{name}.csv").open() as f:
            if len(list(csv.DictReader(f))) != expected:
                raise ValueError(f"Incomplete table: {name}")
    result = audit(run)
    with (run / "provenance.json").open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    files = [p for p in (PROJECT / "training/roll_jepa").rglob("*") if p.suffix in (".py",".json",".md")]
    files += list((PROJECT / "test").glob("test_roll_jepa*.py"))
    files += [PROJECT / p for p in ("training/train_placement.py", "training/relative_tcp.py",
                                     "src/tube_box_transfer/motion/relative_tcp.py")]
    with ZipFile(run / "source.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p,p.relative_to(PROJECT))
    paths = sorted(p for p in run.rglob("*") if p.is_file())
    with (run / "SHA256SUMS").open("x") as f:
        for p in paths:
            f.write(f"{sha256(p)}  {p.relative_to(run)}\n")
    logger.info("E3 | %d checkpoints and %d files verified", len(result["verified"]),len(paths))


if __name__ == "__main__":
    main()
