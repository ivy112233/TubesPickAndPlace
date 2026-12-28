"""Build an auditable, training-only command-time schedule for E2."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from ..e1_eval import command_window
from ..keyframes import chunk_weights
from ..metrics import PLACEMENTS
from ..prepare import PROJECT, SOURCES, manifest, sha256
from ..train import SEEDS, split

DESIGN = Path(__file__).with_name("design.json")
PLAN = json.loads(DESIGN.read_text())
E0, E1 = (PROJECT / PLAN[key] for key in ("E0", "E1"))
KERNEL = PLAN["kernel"]


def event_ticks(task, stages):
    """Use a time grid already aligned to commands."""
    return {label: int(stages[stage]) + offset
            for label, (stage, offset) in PLAN["centers"][task].items()}


def place_clock(path, times):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    stamps = [int(row["source_stamp_ns"]) for row in rows]
    names = [row["stage"] for row in rows]
    if (len(set(names)) != len(names) or np.any(np.diff(stamps) < 0)
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Ambiguous place stage timestamps")
    return dict(zip(names, np.searchsorted(times, stamps) - 1))


def weights(n, centers):
    """Non-overlapping raised-cosine shoulders. Reject invalid annotations."""
    p, r = KERNEL["plateau"], KERNEL["radius"]
    if not (len(centers) and centers[0] >= r and centers[-1] + r < n
            and np.all(np.diff(centers) >= 2 * r)):
        raise ValueError("Truncated, overlapping or unordered event windows")
    d = np.abs(np.arange(-r, r+1))
    phase = np.clip((d - p) / (r - p), 0., 1.)
    window = 1 + (KERNEL["peak"] - 1) * .5 * (1 + np.cos(np.pi * phase))
    out = np.ones(n, np.float32)
    for t in centers:
        out[t-r:t+r+1] = window
    return out


def random_centers(n, count, task, trial, seed):
    """Uniform over sorted legal center sets via compression of required gaps."""
    r = KERNEL["radius"]
    gap = 2 * r - 1
    rng = np.random.default_rng([PLAN["random_seed"], int(task == "pick"), trial, seed])
    choices = n - 2*r - (count - 1) * gap
    if choices < count:
        raise ValueError("Too few ticks for matched control")
    sample = np.sort(rng.choice(choices, size=count, replace=False))
    return (r + sample + np.arange(count)*gap).tolist()


def digest(w):
    return hashlib.sha256(w.astype("<f4", copy=False).tobytes()).hexdigest()


def annotate(task, row, ep, seeds):
    times, truth = ep["time_ns"].numpy(), ep["y"].numpy()
    n = len(times)
    if n != row["marked_training_frames"] or len(truth) != n:
        raise ValueError("Invalid episode length")
    if task == "place":
        path = PLACEMENTS / row["source"] / "stages.csv"
        stages = place_clock(path, times)
        source_sha = sha256(path)
    else:
        stages = row["stage_ticks"]
        source_sha = SOURCES[task][2]
    ticks = event_ticks(task, stages)
    opened, closed = np.flatnonzero(np.diff(truth[:, 0, 6] > .070)) + 1
    # A stage marker may precede its first width command by one tick. Keep the
    # original marker as the center and expose this difference in the audit.
    jaw_delay = int(opened - ticks["release"] if task == "place" else closed - ticks["close"])
    if (ticks["push_end"] != command_window(task, row, times, truth)
            or jaw_delay not in (0, 1)):
        raise ValueError(f"Command/event clock mismatch in {task} {row['trial']}")
    w = weights(n, list(ticks.values()))
    controls = {}
    for seed in seeds:
        centers = random_centers(n, len(ticks), task, row["trial"], seed)
        c = weights(n, centers)
        if not np.array_equal(np.sort(w), np.sort(c)):
            raise ValueError("Unexpected control weight distribution")
        controls[str(seed)] = dict(centers=centers, sha256=digest(c))
    return dict(trial=row["trial"], frames=n, annotation_sha256=source_sha,
                events=ticks, jaw_command_minus_stage=jaw_delay, sha256=digest(w), control=controls,
                peak_frames=int((w == KERNEL["peak"]).sum()), weight_sum=float(w.sum(dtype=float)))


def schedule(run, task, full):
    path = run / "events" / task / ("full50.json" if full else "train45.json")
    return path


def prepare(run, task, full):
    ids, held = split(task, full)
    cache = E0 / "cache" / task
    index = json.loads((cache / "manifest.json").read_text())
    rows = {row["trial"]: row for row in manifest(task)[1]}
    records = []
    for t in ids:
        path = cache / f"{t:02d}.pt"
        info = index["episodes"][t-1]
        if (info["trial"] != t or info["source"] != rows[t]["source"]
                or sha256(path) != info["cache_sha256"]):
            raise ValueError(f"Cache mismatch: {path}")
        ep = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        records.append(annotate(task, rows[t], ep, () if full else SEEDS))
    result = dict(task=task, train_trials=ids, validation_trials=held, design_sha256=sha256(DESIGN),
                  code_sha256=sha256(Path(__file__)), manifest_sha256=sha256(cache / "manifest.json"),
                  episodes=records)
    path = schedule(run, task, full)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return sum(r["frames"] for r in records), sum(r["peak_frames"] for r in records)


def load_weights(run, task, full, valid, control_seed=None):
    path = schedule(run, task, full)
    record = json.loads(path.read_text())
    ids, held = split(task, full)
    if (record["task"] != task or record["train_trials"] != ids or record["validation_trials"] != held
            or [r["trial"] for r in record["episodes"]] != ids
            or record["manifest_sha256"] != sha256(E0 / "cache" / task / "manifest.json")
            or record["design_sha256"] != sha256(DESIGN) or record["code_sha256"] != sha256(Path(__file__))):
        raise ValueError("Schedule provenance mismatch")
    chunks = []
    for row in record["episodes"]:
        item = row if control_seed is None else row["control"][str(control_seed)]
        centers = list(row["events"].values()) if control_seed is None else item["centers"]
        w = weights(row["frames"], centers)
        if digest(w) != item["sha256"]:
            raise ValueError("Changed event schedule")
        chunks.append(chunk_weights(torch.from_numpy(w)))
    values = torch.cat(chunks).to(valid.device)
    if not torch.equal(values > 0, valid):
        raise ValueError("Action masks and schedule disagree")
    return values, sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    args.run.mkdir(parents=True, exist_ok=False)
    (args.run / "design.json").write_bytes(DESIGN.read_bytes())
    (args.run / "logs").mkdir()
    for task in SOURCES:
        for full in (False, True):
            total, peak = prepare(args.run, task, full)
            logger.info("%s | full50=%s | %d / %d maximum-weight ticks", task, full, peak, total)


if __name__ == "__main__":
    main()
