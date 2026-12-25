"""Train the V2 push comparison with two continuous observations and no scripted stop."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from multistage_fsm import fit_references
from relative_tcp import tcp_poses
from train_multistage import (BASE, CAMERAS, SIZE, V2_NAME, V2_RUN, V2_STAGES,
                              audit_segments, stage_episode, stage_slice, stage_spec, train)
from tube_box_transfer.policy.multistage import EventFSM, push_progress


def train_progress(run, steps=3000, batch_size=16):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    protocol = json.loads((run/"protocol.json").read_text())
    digest, train_ids, val_ids, rows = audit_segments(V2_STAGES)
    if (protocol["name"] != V2_NAME or protocol["audit_sha256"] != digest
            or protocol["segments_sha256"] != hashlib.sha256(json.dumps(rows, indent=2).encode()).hexdigest()
            or rows != json.loads((run/"segments.json").read_text())):
        raise ValueError("V2 split changed")
    ref = fit_references(BASE/"episodes", rows, train_ids)
    folder = run/"push_progress"
    folder.mkdir()
    spec = stage_spec(protocol, "push", progress=True)
    info = dict(reference=ref, steps=steps, batch_size=batch_size, stage_spec=spec,
                sampling=protocol["event_sampling"], selection=protocol["push_selection"])
    (folder/"protocol.json").write_text(json.dumps(info, indent=2))
    data = {}
    for row in rows:
        ticks = row["phase_ticks"]
        part = stage_slice(ticks, "push", V2_STAGES)
        with h5py.File(BASE/"episodes"/row["hdf5"]) as f:
            goal = f.attrs["goal_bbox_xyxy_px"].reshape(2, 2).mean(0)
            ep = dict(qpos=f["observations/qpos"][:], action=f["action"][:])
            for camera in CAMERAS:
                # Decode only push inputs. Keep the aligned episode indices.
                images = np.empty((len(ep["qpos"]), SIZE[1], SIZE[0], 3), dtype=np.uint8)
                for i, frame in enumerate(f["observations/images/"+camera][part], part.start):
                    images[i] = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
                ep[camera] = images
        segment = stage_episode(ep, ticks, "push", V2_STAGES)
        y = 1000*tcp_poses(segment["qpos"][:, :6])[0][:, 1]
        segment["push_progress"] = push_progress(y, np.maximum.accumulate(y), EventFSM(ref, goal).end_y)
        data[row["trial"]] = segment
    train("act", folder, digest, data, train_ids, val_ids, steps, batch_size, stage_spec=spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=V2_RUN)
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    train_progress(args.run, args.steps)
