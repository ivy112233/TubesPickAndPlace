"""Train the ordinary, two-view, relative TCP ACT on the paired pick split."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from export_picks import SIZE, STAGES
from relative_tcp import add_relative_chunks
from train_placement import ACT, CAMERAS, train


def manifest(root):
    raw = (root/"audit.json").read_bytes()
    rows = json.loads(raw)["episodes"]
    train_ids, val_ids = [[r["trial"] for r in rows if r["split"] == s] for s in ("train", "validation")]
    if sorted(train_ids+val_ids) != list(range(1,51)) or val_ids != [6,11,27,30,36]:
        raise ValueError("Unexpected white-table pick split")
    return rows, train_ids, val_ids, hashlib.sha256(raw).hexdigest()


def read_pick(root, row):
    with h5py.File(root/"episodes"/row["hdf5"], "r") as f:
        n = row["marked_training_frames"]
        if (f.attrs["task"] != "pick_from_table" or f.attrs["source_episode"] != row["source"]
                or len(f["action"]) != n or not np.array_equal(row["goal_xyxy"], f.attrs["goal_bbox_xyxy_px"])
                or tuple(json.loads(f.attrs["stage_names"])) != STAGES):
            raise ValueError(row["trial"])
        ep = dict(qpos=f["observations/qpos"][:], action=f["action"][:], stage=f["stage_id"][:])
        for camera in CAMERAS:
            ep[camera] = f["observations/images/"+camera][:]
            if ep[camera].shape != (n, SIZE[1], SIZE[0], 3):
                raise ValueError(camera)
    add_relative_chunks(ep, ACT["num_queries"])
    return ep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    args = parser.parse_args()
    rows, ids, val, digest = manifest(args.run)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    print(torch.cuda.get_device_name(), "train", ids, "validation", val, flush=True)
    data = {}
    for row in rows:
        data[row["trial"]] = read_pick(args.run, row)
        if len(data)%10 == 0:
            print("aligned and anchored", len(data), flush=True)
    train("act", args.run, digest, data, ids, val, args.steps, 16,
          stage_spec=dict(task="pick_from_table", prompt="fixed_initial_d455_box", stages=list(STAGES)))


if __name__ == "__main__":
    main()
