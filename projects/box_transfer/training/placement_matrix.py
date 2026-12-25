"""Train the missing visual-goal-only configurations using the original audit and split."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from relative_tcp import add_relative_chunks, tcp_poses
from train_placement import ACT, DP, read_trial, train

ROOT = Path(__file__).resolve().parents[1] / "output/placement_policies"
BASE = ROOT / "20261211_1412"
MATRIX = ROOT / "action_matrix"
REL_ACT = ROOT / "20261211_194823_act_relative_tcp/act"
REPRESENTATIONS = ("absolute_joints", "relative_joints", "absolute_tcp", "relative_tcp")


# A fixed change of orientation coordinates keeps this workspace away from the
# principal rotation-vector cut at pi. It is independent of the query state.
ABSOLUTE_ORIGIN = Rotation.from_euler("x", -90, degrees=True)


def link_baselines(output):
    for rep, kind, source in (("absolute_joints", "act", BASE/"act"),
                              ("absolute_joints", "dp", BASE/"dp"),
                              ("relative_tcp", "act", REL_ACT)):
        link = output/rep/kind
        link.parent.mkdir(exist_ok=True, parents=True)
        if not link.exists():
            link.symlink_to(os.path.relpath(source, link.parent), target_is_directory=True)
        elif link.resolve() != source.resolve():
            raise ValueError(f"Unexpected baseline at {link}")


def prepare(episode, rep, kind):
    start, horizon = (0, ACT["num_queries"]) if kind == "act" else (-1, DP["horizon"])
    if rep == "relative_tcp":
        add_relative_chunks(episode, horizon, first_offset=start)
    elif rep == "absolute_tcp":
        action = episode["action"].copy()
        xyz, quat = tcp_poses(action[:, :6])
        action[:, :3] = xyz
        action[:, 3:6] = (ABSOLUTE_ORIGIN.inv() * Rotation.from_quat(quat)).as_rotvec()
        episode["action"] = action
        episode["action_spec"] = dict(translation="base_link XYZ metres", rotation="rotvec(R_base_fixed.inv() * R_target), radians",
                                      fixed_xyzw=ABSOLUTE_ORIGIN.as_quat().tolist(),
                                      gripper="absolute commanded width metres")
    elif rep == "relative_joints":
        action = episode["action"]
        index = np.arange(len(action))[:, None] + np.arange(start, start+horizon)
        chunks = action[np.clip(index, 0, len(action)-1)].copy()
        chunks[:, :, :6] -= episode["qpos"][:, None, :6]
        episode.update(relative_chunks=chunks, relative_first_offset=start,
                       action_spec=dict(joints="command minus measured qpos[t] radians, one fixed anchor per chunk",
                                        gripper="absolute commanded width metres"))
    episode["representation"] = rep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MATRIX)
    args = parser.parse_args()
    audit = (BASE/"audit.json").read_bytes()
    digest = hashlib.sha256(audit).hexdigest()
    baseline = torch.load(BASE/"act/best.pt", map_location="cpu", weights_only=True)
    records = json.loads(audit)["episodes"]
    train_ids, val_ids = baseline["train_trials"], baseline["validation_trials"]
    if (digest != baseline["audit_sha256"] or val_ids != [1, 18, 27, 35, 45]
            or sorted(train_ids+val_ids) != list(range(1, 51))
            or sorted(r["trial"] for r in records) != list(range(1, 51))):
        raise ValueError("Audit or split mismatch")
    del baseline
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    link_baselines(args.output)
    source = None
    for rep, kind in (("relative_tcp", "dp"), ("relative_joints", "act"), ("absolute_tcp", "act"),
                      ("relative_joints", "dp"), ("absolute_tcp", "dp")):
        dest = args.output / rep
        dest.mkdir(exist_ok=True, parents=True)
        stages = [(False, 4000), (True, 8000)] if kind == "dp" else [(False, 4000)]
        folders = [dest/kind/("refined" if refine else "") for refine, _ in stages]
        if all((d/"verified.json").is_file() for d in folders):
            selected = min(folders, key=lambda d: json.loads((d/"verified.json").read_text())["normalized_mae"])
            if (selected/"best.pt").is_file():
                continue
        if source is None:
            print("Loading 50 audited episodes", flush=True)
            source = {r["trial"]: read_trial(BASE/"episodes"/r["hdf5"]) for r in records}
        data = {i: e.copy() for i, e in source.items()}
        for ep in data.values():
            prepare(ep, rep, kind)
        for refine, steps in stages:
            stage = dest/kind/("refined" if refine else "")
            if (stage/"verified.json").is_file() and (stage/"best.pt").is_file():
                continue
            print(rep, kind, steps, flush=True)
            train(kind, dest, digest, data, train_ids, val_ids, steps, 16, refine)
        del data


if __name__ == "__main__":
    main()
