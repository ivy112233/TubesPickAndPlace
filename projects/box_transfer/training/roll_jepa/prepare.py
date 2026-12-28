"""Rebuild per-trial, label-independent visual features from the two ACT exports."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from common.diagnostics import configure_logging
from relative_tcp import add_relative_chunks
from train_placement import CAMERAS, normalized_goal_center, read_trial
from .inputs import HORIZON, SpatialFeatures, WEIGHTS, WEIGHTS_SHA, context

PROJECT = Path(__file__).resolve().parents[2]
SOURCES = {
    "place": ("placement_policies/20261211_1412", [1, 18, 27, 35, 45],
              "9dd159d34853b0bff61899327b70d452f6330c42c1783d17968190184220f8b1"),
    "pick": ("pick_policies/20261224_pick50", [6, 11, 27, 30, 36],
             "b3700fb4036054391f70a7d32d06d6c6a79dbedf60295f943a82cd42a5d9ae35"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(task):
    folder, held, expected = SOURCES[task]
    root = PROJECT / "output" / folder
    path = root / "audit.json"
    if sha256(path) != expected:
        raise ValueError(f"ACT audit changed: {path}")
    rows = json.loads(path.read_text())["episodes"]
    if (sorted(r["trial"] for r in rows) != list(range(1, 51))
            or len({r["source"] for r in rows}) != 50
            or len({r["hdf5"] for r in rows}) != 50):
        raise ValueError("Duplicate or missing episode")
    return root, rows, held


@torch.inference_mode()
def encode(net, path, row):
    n = row["marked_training_frames"]
    uv = normalized_goal_center(row["goal_xyxy"], row["source_size"])
    with h5py.File(path) as f:
        times = f["time_ns"][:]
        if (row["source"] != f.attrs["source_episode"] or len(times) != n
                or json.loads(f.attrs["collection_trial"])["trial"] != row["trial"]
                or not np.array_equal(row["goal_xyxy"], f.attrs["goal_bbox_xyxy_px"])
                or not np.array_equal(row["source_size"], f.attrs["goal_image_size_px"])
                or f.attrs["fps"] != 30 or not np.all(np.diff(times) > 0)):
            raise ValueError(f"ACT metadata mismatch: {path}")
    ep = read_trial(path)
    if any(ep[k].shape != (n, 7) or not np.isfinite(ep[k]).all() for k in ("qpos", "action")):
        raise ValueError(f"Invalid state/action: {path}")
    add_relative_chunks(ep, HORIZON)
    arrays = dict(state=context(ep["qpos"], uv), y=ep["relative_chunks"],
                  qpos=ep["qpos"], time_ns=times)
    rgb = torch.from_numpy(np.stack([ep[c] for c in CAMERAS], axis=1))
    tokens = torch.cat([net(batch.cuda()).cpu() for batch in rgb.flatten(0, 1).split(256)])
    if tokens.shape != (2*n, 20, 256) or not torch.isfinite(tokens).all():
        raise ValueError(f"Invalid visual features: {path}")
    return dict(x=tokens.view(n, 2, 20, 256), **{k: torch.from_numpy(v) for k, v in arrays.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    if sha256(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("Unexpected ResNet weights")
    net = SpatialFeatures(WEIGHTS).cuda().to(memory_format=torch.channels_last)
    for task in args.tasks:
        root, rows, held = manifest(task)
        out = args.run / "cache" / task
        out.mkdir(parents=True, exist_ok=False)
        logger.info("%s | %s | ACT %s | held out %s", task, out, root, held)
        records = []
        for row in rows:
            i = row["trial"]
            path = root / "episodes" / row["hdf5"]
            data = encode(net, path, row)
            dest = out / f"{i:02d}.pt"
            torch.save(data, dest)
            records.append(dict(trial=i, source=row["source"], frames=len(data["y"]),
                                file=row["hdf5"], hdf5_sha256=sha256(path), cache_sha256=sha256(dest),
                                action_sha256=hashlib.sha256(data["y"].numpy()).hexdigest()))
            if i % 5 == 0:
                logger.info("%s | %d/50 episodes cached", task, i)
        if len({r["action_sha256"] for r in records}) != 50:
            raise ValueError(f"{task}: duplicate trajectory")
        info = dict(source=SOURCES[task][0], audit_sha256=SOURCES[task][2], validation=held,
                    weights_sha256=WEIGHTS_SHA, inputs_sha256=sha256(Path(__file__).with_name("inputs.py")),
                    episodes=records)
        (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
