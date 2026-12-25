"""Compare frozen V8-C with back_contact XYZ correction on identical observations."""
import argparse
import csv
import hashlib
import json
from contextlib import closing
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import torch

from ensemble_reset import reset_ensemble
from evaluate_picks import score
from placement_inference_worker import load_pick
from relative_tcp import tcp_poses
from train_pick_act import manifest, read_pick
from train_pick_v8c import PHASES, phases
from train_placement import CAMERAS, act_inputs, normalized_goal_center


def write_csv(path, columns):
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def infer(model, stats, states, images, uv):
    batch = dict(qpos=torch.as_tensor(states, device="cuda")[:, None],
                 goal_uv=torch.as_tensor(uv, device="cuda").expand(len(states), -1))
    for camera, frames in zip(CAMERAS, images):
        batch[camera] = torch.as_tensor(frames, device="cuda").permute(0, 3, 1, 2)[:, None].float()/255
    q, rgb = act_inputs(batch, stats)
    prediction, _, _, info = model.outputs(q, rgb)
    old, active, phase = info["parent"], info["contact_active"], info["phase"]
    if (not torch.isfinite(prediction).all() or not torch.equal(old[~active], prediction[~active])
            or not torch.equal(old[..., 3:], prediction[..., 3:])
            or (active & (phase != PHASES.index("back_contact"))).any()):
        raise ValueError("Nonfinite or out-of-phase contact correction")
    return [(a*stats["action_std"]+stats["action_mean"]).cpu().numpy() for a in (old, prediction)] + [
        phase[:, 0].cpu().numpy(), active[:, 0].cpu().numpy(), q[:, 8:].cpu().numpy()]


def validation(model, stats, ep, row, out):
    uv = normalized_goal_center(row["goal_xyxy"], row["source_size"])
    parts = []
    for i in range(0, len(ep["qpos"]), 96):
        s = slice(i, i+96)
        parts.append(infer(model, stats, ep["qpos"][s], [ep[c][s] for c in CAMERAS], uv))
    old, new, predicted, active, error = [np.concatenate(v) for v in zip(*parts)]
    phase = phases(ep["stage"])[:, 0]
    contact = phase == PHASES.index("back_contact")
    ticks = row["stage_ticks"]
    stop = ticks["push_out"]
    trace = dict(tick=np.arange(len(active)), expert=np.array(PHASES)[phase],
                 predicted=np.array(PHASES)[predicted], contact_active=active.astype(int),
                 expert_width_mm=ep["action"][:, 6]*1000.)
    result = dict(trial=row["trial"], frames=len(active), eligible=int(contact.sum()),
                  active=int((active & contact).sum()), outside=int((active & ~contact).sum()))
    for key, pred in (("v8c", old), ("v8c-xyz", new)):
        metrics, _ = score(pred, ep, phase, ticks, trace, key)
        delta = np.stack([trace[key+"_"+axis+"_error_mm"] for axis in "xyz"], axis=1)
        for axis, vals in zip("xyz", delta.T):
            metrics["descent_"+axis+"_mm"] = float(abs(vals[contact]).mean())
        metrics["descent_distance_mm"] = float(np.linalg.norm(delta[contact], axis=1).mean())
        metrics["last30_distance_mm"] = float(np.linalg.norm(delta[stop-30:stop], axis=1).mean())
        result[key] = metrics
    write_csv(out/f"trial_{row['trial']:02d}.csv", trace)
    return result


def replay(model, stats, folder, out, end_tick):
    meta = json.loads((folder/"result.json").read_text())
    if meta["policy"] != "v8c":
        raise ValueError("Expected an original V8-C recording")
    uv = normalized_goal_center(meta["goal_xyxy_px"], (640, 480))
    parts, saved, measured = [], [], []
    with closing(sqlite3.connect((folder/"act_trace.sqlite3").resolve().as_uri()+"?mode=ro", uri=True)) as db:
        query = "SELECT tick,qpos_f32,chunk_f32,d455_png,d435_png FROM ticks ORDER BY tick"
        for tick, state, chunk, *images in db.execute(query):
            if end_tick is not None and tick > end_tick:
                break
            if tick != len(parts):
                raise ValueError("Contiguous ticks required to reproduce the live ensemble")
            frames = []
            for blob in images:
                bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(rgb, (160,120), interpolation=cv2.INTER_AREA)[None])
            # D455 PNG in the recording already has the fixed green box.
            measured.append(np.frombuffer(state, "<f4").copy())
            saved.append(np.frombuffer(chunk,"<f4").reshape(50,7))
            parts.append(infer(model, stats, measured[-1][None], frames, uv))
    old, new, predicted, active, error = [np.concatenate(v) for v in zip(*parts)]
    diff = float(np.max(abs(old[..., :3]-np.stack(saved)[..., :3]))*1000)
    if diff > .01:
        raise ValueError(f"Original replay differs by {diff} mm")
    xyz = tcp_poses(np.stack(measured)[:, :6])[0]*1000
    trace = dict(tick=np.arange(len(parts)), phase=np.array(PHASES)[predicted], contact_active=active.astype(int))
    for j, axis in enumerate("xyz"):
        trace["observed_"+axis] = xyz[:, j]
        trace["remaining_"+axis] = error[:, j]
    below = active & (error[:, 2] >= 0)
    report = dict(source=folder.name, frames=len(parts), replay_difference_mm=diff,
                  contact_frames=int(active.sum()), below=int(below.sum()),
                  push_frames=int((predicted == PHASES.index("push_out")).sum()))
    for key, pred in (("v8c", old), ("v8c-xyz", new)):
        target = xyz[:, None] + pred[..., :3]*1000.
        d = np.stack([reset_ensemble(target[..., j]) for j in range(3)], axis=1)-xyz
        for j, axis in enumerate("xyz"):
            trace[key+"_ensemble_d"+axis+"_mm"] = d[:, j]
            trace[key+"_first_d"+axis+"_mm"] = pred[:, 0, j]*1000
        report[key] = dict(below_first_up=int((pred[below, 0, 2] > 0).sum()),
                           below_ensemble_up=int((d[below, 2] > 0).sum()),
                           below_first_negative_y=int((pred[below, 0, 1] < 0).sum()))
    write_csv(out/"real_replay.csv", trace)
    return report


@torch.inference_mode()
def evaluate(root, candidate, live, end_tick):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    rows, ids, val, digest = manifest(root)
    path, parent = candidate/"final.pt", root/"v8c/final.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    old = torch.load(parent, map_location="cpu", weights_only=True)
    parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()
    if (ck["audit_sha256"] != digest or ck["train_trials"] != ids or ck["validation_trials"] != val
            or ck["protocol"]["parent_sha256"] != parent_hash
            or not all(torch.equal(w, ck["weights"]["base."+k]) for k,w in old["weights"].items())
            or not all(torch.equal(w, ck["stats"][k]) for k,w in old["stats"].items())):
        raise ValueError("V8-C parent or audited split mismatch")
    del ck, old
    model, stats = load_pick("pick-v8c-xyz", path)
    out = candidate/"evaluation"
    out.mkdir(exist_ok=True)
    summary = {"validation": val, "audit_sha256":digest, "v8c_sha256":parent_hash,
               "v8c-xyz_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    if live:
        summary["open_loop"] = replay(model, stats, live, out, end_tick)
        print(summary["open_loop"], flush=True)
    results = []
    for row in rows:
        if row["trial"] not in val:
            continue
        r = validation(model, stats, read_pick(root, row), row, out)
        results.append(r)
        print(r["trial"], r["active"], r["outside"],
              [[r[k][m] for m in ("descent_distance_mm", "contact_distance_mm", "push_y_mm")]
               for k in ("v8c", "v8c-xyz")], flush=True)
    summary["gates"] = {k:sum(r[k] for r in results) for k in ("eligible","active","outside","frames")}
    for k in ("v8c", "v8c-xyz"):
        summary[k] = {m:float(np.mean([r[k][m] for r in results]))
                      if all(r[k][m] is not None for r in results) else None for m in results[0][k]}
    for name, report in (("trials", results), ("summary", summary)):
        (out/f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--candidate", type=Path)
    cli.add_argument("--live", type=Path)
    cli.add_argument("--end-tick", type=int)
    args = cli.parse_args()
    evaluate(args.run, args.candidate or args.run/"v8c_xyz", args.live, args.end_tick)
