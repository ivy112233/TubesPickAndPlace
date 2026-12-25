"""Prepare observation-only placement sequences. No ACT weights or action labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "output/placement_policies/20261211_1412"
VALID = (1, 18, 27, 35, 45)
TRAIN = tuple(i for i in range(1, 51) if i not in VALID)
CAMERAS = ("global_d455", "wrist_d435_1")
HZ = 10
STRIDE = 30 // HZ
EVENTS = ("carry", "open", "retreat_open", "close", "square", "open_for_push",
          "approach_face", "touch", "push", "clear", "wait_for_box_to_settle")


def records():
    audit = (BASE / "audit.json").read_bytes()
    rows = json.loads(audit)["episodes"]
    if sorted(r["trial"] for r in rows) != list(range(1, 51)):
        raise ValueError("Expected 50 distinct audited trials")
    return {r["trial"]: r for r in rows}, hashlib.sha256(audit).hexdigest()


def reference(row, times):
    """Read event annotations separately, only for evaluation or the supervised control."""
    with (PROJECT / "datasets/place_on_table" / row["source"] / "stages.csv").open() as f:
        events = [r for r in csv.DictReader(f) if r["stage"] != "P5_settled"]
    ticks = np.searchsorted(times, [int(e["source_stamp_ns"]) for e in events])
    if (tuple(r["stage"] for r in events) != EVENTS or ticks[0] != 0
            or ticks[-1] >= len(times) or np.any(np.diff(ticks) <= 0)):
        raise ValueError(f"Bad event alignment for trial {row['trial']}: {ticks}")
    return np.searchsorted(ticks[1:], np.arange(len(times)), side="right")


@torch.inference_mode()
def prepare(run):
    rows, digest = records()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = torch.nn.Identity()
    backbone.eval().to(device)
    mean = torch.tensor([.485, .456, .406], device=device)[:, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[:, None, None]

    def encode(images):
        blocks = []
        for start in range(0, len(images), STRIDE * 96):
            frames = np.stack([images[i] for i in range(start, min(start + STRIDE*96, len(images)), STRIDE)])
            x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2) / 255.
            blocks.append(backbone((x - mean) / std).cpu().numpy())
        return np.concatenate(blocks)

    cache = run / "observations"
    cache.mkdir(parents=True, exist_ok=True)
    for i, row in rows.items():
        path = cache / f"{i}.npz"
        if path.exists():
            with np.load(path) as data:
                if str(data["audit"]) != digest or data["hz"] != HZ:
                    raise ValueError("Incompatible cache")
            continue
        with h5py.File(BASE / "episodes" / row["hdf5"]) as f:
            times = f["time_ns"][::STRIDE]
            q = f["observations/qpos"][::STRIDE]
            if (np.any(abs(np.diff(times) - 1e9/HZ) > 1) or q.shape != (len(times), 7)
                    or not np.isfinite(q).all()):
                raise ValueError(f"Bad observations in trial {i}")
            visual = np.column_stack([encode(f["observations/images/" + cam]) for cam in CAMERAS])
            if visual.shape != (len(q), 1024) or not np.isfinite(visual).all():
                raise ValueError(f"Bad visual features in trial {i}")
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, q=q, visual=visual, times=times, audit=digest, hz=HZ)
            temp.replace(path)
            print(i, len(times), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    prepare(parser.parse_args().run)
