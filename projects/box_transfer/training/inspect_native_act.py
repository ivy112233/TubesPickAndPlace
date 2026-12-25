"""Score the deployed ACTs on held-out observations before any station postprocessing."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from ensemble_reset import reset_ensemble
from evaluate_multistage import load_stage, predict_ticks
from relative_tcp import tcp_poses
from train_multistage import (BASE, V2_NAME, V2_RUN, V2_STAGES, stage_episode,
                              stage_path, stage_slice)
from train_placement import read_trial
from tube_box_transfer.policy.multistage import push_progress


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def score(ep, pred, name, ticks):
    """Labels are only used for scoring. No feedback state machine or control gates."""
    raw = pred[:, 0]
    y = tcp_poses(ep["qpos"][:, :6])[0][:, 1]
    jaw = reset_ensemble(pred[:, :, 6])
    dy = reset_ensemble(y[:, None] + pred[:, :, 1]) - y
    truth = ep["relative_chunks"][:, 0]
    error = abs(raw-truth).mean(axis=0, dtype=np.float64)
    result = dict(ticks=len(raw), first_xyz_axis_mae_mm=error[:3].mean()*1000,
                  first_rot_axis_mae_deg=np.rad2deg(error[3:6]).mean(), first_jaw_mae_mm=error[6]*1000)
    if name == "carry":
        opened = first(truth[:, 6] >= .070)
        result.update(expert_open=opened, first_request=first(raw[:, 6] >= .070),
                      average_request=first(jaw >= .070), open_feedback=first(ep["qpos"][:, 6] >= .070))
    elif name == "reposition":
        result.update(initial_jaw_mm=float(raw[0, 6]*1000),
                      first_reopen=first(raw[:, 6] >= .035), expert_reopen=first(truth[:, 6] >= .035))
    else:
        turn = ticks["clear"]-ticks["push"]
        result.update(first_dy_at_clear_mm=float(raw[turn, 1]*1000),
                      average_dy_at_clear_mm=float(dy[turn]*1000),
                      last_step_dy_at_clear_mm=float(pred[turn, -1, 1]*1000))
    return result, jaw, dy


def inspect(run):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    protocol = json.loads((run/"protocol.json").read_text())
    selected = json.loads((run/"results.json").read_text())
    source = (run/"segments.json").read_bytes()
    if (protocol["name"] != V2_NAME or hashlib.sha256(source).hexdigest() != protocol["segments_sha256"]
            or hashlib.sha256((BASE/"audit.json").read_bytes()).hexdigest() != protocol["audit_sha256"]):
        raise ValueError("V2 data or boundaries differ")
    progress = selected["push_progress"]
    if progress:
        ref = json.loads((run/"push_progress/protocol.json").read_text())["reference"]
        if ref["train_trials"] != protocol["train_trials"]:
            raise ValueError("Unexpected push reference")
    models = {}
    for name in V2_STAGES:
        path = stage_path(run, name, progress)
        if hashlib.sha256(path.read_bytes()).hexdigest() != selected["checkpoint_sha256"][name]:
            raise ValueError(f"Unexpected {name} checkpoint")
        models[name] = load_stage(path, name, protocol, progress)
    results = {}
    with (run/"native_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["trial", "stage", "tick", "dx_m", "dy_m", "dz_m", "rx_rad", "ry_rad",
                         "rz_rad", "jaw_m", "average_jaw_m", "average_dy_m", "label_jaw_m", "label_dy_m"])
        for row in json.loads(source):
            i = row["trial"]
            if i not in protocol["validation_trials"]:
                continue
            path = BASE/"episodes"/row["hdf5"]
            full = read_trial(path)
            ticks = row["phase_ticks"]
            results[i] = {}
            for name, model in models.items():
                ep = stage_episode(full, ticks, name, V2_STAGES)
                part = stage_slice(ticks, name, V2_STAGES)
                if progress and name == "push":
                    with h5py.File(path) as h5:
                        goal = h5.attrs["goal_bbox_xyxy_px"].reshape(2, 2).mean(0)
                    end_y = np.r_[1., goal] @ np.asarray(ref["coef_mm"])[:, 1]
                    y = 1000*tcp_poses(ep["qpos"][:, :6])[0][:, 1]
                    ep["push_progress"] = push_progress(y, np.maximum.accumulate(y), end_y)
                pred = predict_ticks(model, ep, np.arange(len(ep["qpos"])))
                results[i][name], jaw, dy = score(ep, pred, name, ticks)
                for t, label in enumerate(ep["relative_chunks"][:, 0]):
                    writer.writerow([i, name, t+part.start, *pred[t, 0], jaw[t], dy[t], label[6], label[1]])
            print("Scored", i, flush=True)
    if sorted(results) != sorted(protocol["validation_trials"]):
        raise ValueError("Incomplete validation set")
    (run/"native_metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=V2_RUN)
    inspect(parser.parse_args().run)
