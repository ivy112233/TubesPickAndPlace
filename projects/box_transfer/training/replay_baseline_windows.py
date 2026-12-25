"""Replay sparse ACT queries on the same three held-out expert sequences."""
from collections import deque
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from placement_matrix import BASE, MATRIX
from train_placement import ACT, load_checkpoint, make_batch, predict, read_trial
from tube_box_transfer.motion.act_actions import ACTION_SPECS, BASELINE_WINDOWS, absolute_plan, ensemble_at
from tube_box_transfer.motion.relative_tcp import tcp_poses


def tcp(plan):
    if plan.shape[1] == 8:
        return plan
    xyz, quat = tcp_poses(plan[:, :6])
    return np.column_stack((xyz, quat, plan[:, 6]))


def replay(rep, episode, chunks):
    stride = BASELINE_WINDOWS[rep]
    plans, targets, counts = deque(), [], []
    for tick, state in enumerate(episode["qpos"]):
        if tick % stride == 0:
            plan = absolute_plan(rep, chunks[tick//stride], state[:6])
            plans.append((tick, plan))
        targets.append(ensemble_at(plans, tick))
        counts.append(len(plans))
    targets = np.stack(targets)
    predicted, expert = tcp(targets), tcp(episode["action"])
    position = 1000*np.linalg.norm(predicted[:, :3]-expert[:, :3], axis=1)
    angle = np.rad2deg((Rotation.from_quat(predicted[:, 3:7]).inv() *
                        Rotation.from_quat(expert[:, 3:7])).magnitude())
    jaw = 1000*np.abs(predicted[:, 7]-expert[:, 7])
    jump = 1000*np.linalg.norm(np.diff(predicted[:, :3], axis=0), axis=1)
    return dict(steps=len(targets), queries=len(chunks), overlap_ticks=counts.count(2),
                xyz_mean_mm=position.mean(), xyz_p95_mm=np.percentile(position, 95),
                rotation_mean_deg=angle.mean(), jaw_mae_mm=jaw.mean(),
                max_step_mm=jump.max()), targets


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    audit = (BASE/"audit.json").read_bytes()
    trials = (1, 18, 27)
    episodes = {e["trial"]: read_trial(BASE/"episodes"/e["hdf5"])
                for e in json.loads(audit)["episodes"] if e["trial"] in trials}
    manifest = json.loads((MATRIX/"checkpoints.json").read_text())
    rows = []
    for rep, stride in BASELINE_WINDOWS.items():
        row = manifest[rep+"_act"]
        path = MATRIX/row["checkpoint"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for {rep}")
        model, stats, meta = load_checkpoint(path)
        if (meta["kind"] != "act" or meta["config"] != ACT or meta["fps"] != 30
                or meta.get("action_representation", "absolute_joints") != rep
                or (rep in ACTION_SPECS and meta["action_spec"] != ACTION_SPECS[rep])
                or meta["audit_sha256"] != hashlib.sha256(audit).hexdigest()
                or not set(trials).issubset(meta["validation_trials"])
                or set(trials).intersection(meta["train_trials"])):
            raise ValueError(f"Invalid baseline or split for {rep}")
        for trial in trials:
            ep = episodes[trial]
            points = [(trial, t) for t in range(0, len(ep["action"]), stride)]
            chunks = np.concatenate([predict("act", model, make_batch(episodes, points[i:i+8], "act"),
                                             stats).cpu().numpy() for i in range(0, len(points), 8)])
            if chunks.shape != (len(points), 50, 7) or not np.isfinite(chunks).all():
                raise ValueError("Invalid ACT predictions")
            metrics, targets = replay(rep, ep, chunks)
            rows.append(dict(representation=rep, trial=trial, window=stride, **metrics, sha256=row["sha256"]))
            np.savez_compressed(out/f"{rep}_{trial}.npz", targets=targets, chunks=chunks,
                                qpos=ep["qpos"], expert=ep["action"])
            print(rep, trial, metrics, flush=True)
        del model, stats, meta
    with (out/"results.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
