"""Exploratory input-response probes, isolated from training and primary scoring."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from common.diagnostics import configure_logging
from train_placement import normalized_goal_center
from ..e1_eval import command_window
from ..e2.events import E0, PLACEMENTS
from ..inference import ReplayPolicy
from ..prepare import PROJECT, manifest
from ..train import SEEDS
from .evaluate import MODELS
from .train import E2, HISTORY, LONG


def goal_probe(row, source, ep, tick):
    """Render exactly the dataset's two-stage resize. The unchanged frame must match bitwise."""
    video = PLACEMENTS / row["source"] / "global_d455.mp4"
    obs = PROJECT / "output/placement_policies/20261215_multistage_v4_visual/observations"
    with np.load(obs / f"{row['trial']}.npz") as stored:
        frames = stored["frame"]
    images, states = [], []
    cap = cv2.VideoCapture(str(video))
    try:
        current = -1
        with h5py.File(source, "r") as hf:
            for t in (tick-30, tick-15, tick):
                while current < frames[t]:
                    if not cap.grab():
                        raise ValueError("Incomplete D455 recording")
                    current += 1
                ok, raw = cap.retrieve()
                if not ok:
                    raise ValueError("Cannot decode D455")
                for direction in (-8, 0, 8):
                    box = np.array(row["goal_xyxy"]) + [direction, 0, direction, 0]
                    x, y, r, b = box.tolist()
                    marked = cv2.rectangle(raw.copy(), (x,y), (r-1,b-1), (0,255,0), 3)
                    rgb = cv2.cvtColor(cv2.resize(marked, (320,240), interpolation=cv2.INTER_AREA),
                                       cv2.COLOR_BGR2RGB)
                    if not direction and not np.array_equal(rgb, hf["observations/images/global_d455"][t]):
                        raise ValueError("Mismatched raw frame or goal box")
                    images.append(cv2.resize(rgb, (160,120), interpolation=cv2.INTER_AREA))
                    state = ep["state"][t].clone()
                    state[10:12] = torch.as_tensor(normalized_goal_center(box, row["source_size"]))
                    states.append(state)
    finally:
        cap.release()
    return torch.from_numpy(np.stack(images)), torch.stack(states)


def history_probe(model, features, states, label):
    """Ablate physical motion differences before normalization, leaving pose and goal unchanged."""
    def predict(s):
        return model.from_features(features, s)[0][:, [0,-1], 1].double().numpy()*1000
    original = predict(states)
    records = {}
    for start, name in ((LONG, "remove16"), (HISTORY, "remove_both")):
        changed = states.clone()
        changed[:, start:] = 0.
        modified = predict(changed)
        delta = abs(original - modified)
        if label == "E3-A" and start == LONG and np.max(delta) > 1e-7:
            raise ValueError("E3-A retained long-history dependence")
        records[name+"_first"] = float(delta[:, 0].mean())
        records[name+"_last"] = float(delta[:, 1].mean())
        records[name+"_last_signed"] = float(modified[:, 1].mean())
    return records


@torch.inference_mode()
def inspect(run, task):
    source, rows, held = manifest(task)
    data, results = {}, []
    for t in held:
        row = rows[t-1]
        ep = torch.load(E0 / "cache" / task / f"{t:02d}.pt", weights_only=True,
                        map_location="cpu", mmap=True)
        if task == "place":
            tick = command_window(task, row, ep["time_ns"].numpy(), ep["y"].numpy())
            images, states = goal_probe(row, source / "episodes" / row["hdf5"], ep, tick)
            base = ep["x"][[tick-30, tick-15, tick]].repeat_interleave(3, dim=0)
            extra = (images, states, base)
        else:
            tick = row["stage_ticks"]["grasp"]
            extra = None
        data[t] = (ep["x"][tick-15:tick+15].clone(), ep["state"][tick-15:tick+15].clone(), extra)
    for label in MODELS:
        root = E2 / "models" if label == "E2" else run / "models" / label
        for seed in SEEDS:
            model = ReplayPolicy(root / task / f"roll_{seed}" / "policy.pt", task, "cpu")
            cfg = model.config
            if cfg["experiment"] != label or cfg["seed"] != seed or cfg["validation_trials"] != held:
                raise ValueError("Unexpected probe model")
            for t, (x, state, extra) in data.items():
                rec = dict(task=task, model=label, trial=t, seed=seed)
                rec.update(history_probe(model, x, state, label))
                if extra is not None:
                    images, states, base = extra
                    features = base.clone()
                    features[:,0] = model.backbone(images)
                    y = model.from_features(features, states)[0][:, [0,-1], 1].double().numpy()*1000
                    for offset, (left, center, right) in zip((30, 15, 0), y.reshape(3, 3, 2)):
                        for j, step in enumerate(("first", "last")):
                            rec[f"goal_{offset}_{step}"] = float(left[j] - right[j])
                results.append(rec)
    return results


def aggregate(records):
    out = {}
    for task in ("place", "pick"):
        out[task] = {}
        for model in MODELS:
            rows = [r for r in records if r["model"] == model and r["task"] == task]
            trials = sorted(set(r["trial"] for r in rows))
            if len(trials) != 5 or len({(r["trial"],r["seed"]) for r in rows}) != 15:
                raise ValueError("Unexpected trial grid")
            keys = [k for k in rows[0] if k not in ("model","task","trial","seed")]
            out[task][model] = {k: float(np.median([np.mean([r[k] for r in rows if r["trial"] == t])
                                                    for t in trials])) for k in keys}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    records = inspect(run, "place") + inspect(run, "pick")
    results = aggregate(records)
    out = run / "probes"
    out.mkdir(exist_ok=False)
    with (out / "per_trial.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    logger.info("Held-out input sensitivity | %d records | %s", len(records), out)


if __name__ == "__main__":
    main()
