"""Matched replays of the original and joint-supervised relative TCP ACT."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from joint_goal_act import BASELINE, RUN
from placement_matrix import BASE, MATRIX
from replay_placement_matrix import GOALS, HELD, TRACES, read_expert, read_live, summarize
from relative_tcp import tcp_poses
from train_placement import CAMERAS, act_inputs, load_checkpoint, predict


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def obs_batch(obs, goal):
    batch = {"qpos": torch.as_tensor(obs.qpos[-1:], device="cuda")[None]}
    for cam, images in zip(CAMERAS, (obs.global_images[goal], obs.wrist)):
        batch[cam] = torch.as_tensor(images[-1:], device="cuda").permute(0,3,1,2)[None].float()/255
    return batch


@torch.inference_mode()
def score(path, observations, audit, joint):
    model, stats, meta = load_checkpoint(path)
    if (meta["action_representation"] != "relative_tcp" or meta["audit_sha256"] != audit
            or meta["validation_trials"] != HELD or bool(meta["config"].get("joint_goal")) != joint
            or meta["train_trials"] != sorted(set(range(1,51))-set(HELD))):
        raise ValueError("Mismatched checkpoint")
    rows = []
    for obs in observations:
        xyz, quat = tcp_poses(np.stack([obs.qpos[-1,:6],obs.reference[:6]]))
        reference = (xyz[1]-xyz[0])*1000
        relative_rotation = Rotation.from_quat(quat[0]).inv()*Rotation.from_quat(quat[1])
        for goal in obs.global_images:
            batch = obs_batch(obs,goal)
            if joint:
                normalized, target, gain, _ = model.outputs(*act_inputs(batch,stats))
                pred = (normalized*stats["action_std"]+stats["action_mean"])[0].cpu().numpy()
                values = ((target*stats["target_std"]+stats["target_mean"])*1000)[0].cpu().tolist()
                sensitivity = (gain[0,7]*stats["action_std"][:2]/stats["target_std"][[0,3]]).cpu().tolist()
            else:
                pred = predict("act",model,batch,stats)[0].cpu().numpy()
            if not np.isfinite(pred).all():
                raise ValueError("Invalid prediction")
            a = pred[7].astype(float)
            d = a[:3]*1000
            row = dict(source=obs.source, phase=obs.phase, tick=obs.tick, goal=goal,
                       original=obs.original, draw=0, dx_mm=d[0], dy_mm=d[1], dz_mm=d[2],
                       ref_dy_mm=reference[1], position_error_mm=np.linalg.norm(d-reference),
                       rotation_error_deg=np.rad2deg((relative_rotation.inv()*Rotation.from_rotvec(a[3:6])).magnitude()),
                       jaw_error_mm=1000*abs(a[6]-obs.reference[6]), first_dy_mm=1000*float(pred[0,1]),
                       dx_30_mm=1000*float(pred[29,0]), dy_30_mm=1000*float(pred[29,1]))
            if joint:
                row.update(release_x_mm=values[0],release_y_mm=values[1],release_z_mm=values[2],
                           push_mm=values[3], x_gain=sensitivity[0],y_gain=sensitivity[1])
            rows.append(row)
    return rows


def compare(rows, goals):
    summary = summarize(rows)
    for key, result in summary.items():
        source, phase = key.split("/")
        group = [r for r in rows if r["phase"]==phase and
                 (r["source"].startswith("trial_") if source=="heldout" else r["source"]==source)]
        if source=="heldout":
            if goals:
                errors = [np.abs(np.array([r[k] for k in ("release_x_mm","release_y_mm","release_z_mm","push_mm")])
                                 -goals[int(r["source"].split("_")[1])]) for r in group]
                result["target_mae_mm"] = np.mean(errors,axis=0).tolist()
            continue
        upper = [r for r in group if r["goal"]=="upper"]
        lower = [r for r in group if r["goal"]=="lower"]
        if [r["tick"] for r in upper] != [r["tick"] for r in lower]:
            raise ValueError("Unpaired goals")
        result["lower_minus_upper_x30_median_mm"] = np.median([b["dx_30_mm"]-a["dx_30_mm"] for a,b in zip(upper,lower)])
        if goals:
            for name, part in (("upper",upper),("lower",lower)):
                result[name+"_predicted_target_mm"] = np.median(
                    [[r[k] for k in ("release_x_mm","release_y_mm","release_z_mm","push_mm")] for r in part], axis=0).tolist()
            result["target_branch_only_x_mm"] = np.median(
                [a["x_gain"]*(b["release_x_mm"]-a["release_x_mm"]) for a,b in zip(upper,lower)])
    return summary


def main(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    out = run/"replay"
    out.mkdir(exist_ok=True)
    labels = json.loads((run/"labels.json").read_text())
    targets = {r["trial"]: np.array(r["target_m"])*1000 for r in labels}
    audit = (BASE/"audit.json").read_bytes()
    digest = hashlib.sha256(audit).hexdigest()
    observations = [s for source, (trace, goal) in TRACES.items() for s in read_live(source, trace, goal)]
    observations.extend(read_expert(json.loads(audit)["episodes"]))
    summary = dict(goals=GOALS,traces=TRACES,heldout=HELD,audit_sha256=digest)
    for name, path in (("baseline", BASELINE), ("joint", run/"act/best.pt")):
        rows = score(path, observations, digest, name=="joint")
        if len(rows) != 386:
            raise ValueError("Incomplete replay")
        if name=="baseline":
            with (MATRIX/"replay/relative_tcp_act.csv").open() as src:
                old = list(csv.DictReader(src))
            def key(r):
                return r["source"],int(r["tick"]),r["goal"]
            if [key(r) for r in old] != [key(r) for r in rows]:
                raise ValueError("Replay ordering changed")
            diff = max(abs(float(r[k])-o[k]) for r,o in zip(old,rows) for k in ("dx_mm","dy_mm","dz_mm"))
            if diff > .001:
                raise ValueError(f"Baseline replay drift {diff} mm")
            summary["maximum_baseline_difference_mm"] = diff
        write_csv(out/(name+".csv"), rows)
        summary[name] = dict(checkpoint=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             groups=compare(rows, targets if name=="joint" else None))
        print(name, len(rows), flush=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    main(parser.parse_args().run)
