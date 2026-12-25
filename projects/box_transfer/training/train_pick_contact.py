"""Fit only the back_contact XYZ head. No validation or live frames in fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from pick_contact import CONTACT, PickContactACT
from placement_inference_worker import load_pick
from relative_tcp import tcp_poses
from train_pick_act import manifest
from train_pick_v8c import H, PHASES, endpoint_fit
from train_placement import normalized_goal_center


def calibration(uv, contact_mm):
    """Fit lateral coordinates robustly. The tool and tabletop determine Z."""
    coef = np.zeros((3, 3))
    for k in (0, 1):
        coef[:, k], _ = endpoint_fit(uv, contact_mm[:, k])
    coef[0, 2] = np.median(contact_mm[:, 2])
    if not np.isfinite(coef).all():
        raise ValueError("Invalid contact calibration")
    return coef


def samples(root, rows, parent):
    # Cache contains frozen ACT predictions and commanded relative chunks.
    # Read only the training split and only the interval before push_out.
    records, uv, endpoints = [], [], []
    for row in rows:
        if row["split"] != "train":
            continue
        start, stop = [row["stage_ticks"][s] for s in ("back_contact", "push_out")]
        cache = torch.load(root/"v8c/cache"/f"{row['trial']}.pt", map_location="cpu", weights_only=True)
        if cache["parent"] != parent or cache["source"] != row["source"]:
            raise ValueError("Pick ACT feature cache does not match the training episode")
        data = cache["data"]
        sl = slice(start, stop)
        valid = data["phase"][sl] == PHASES.index("back_contact")
        if stop-start <= H or not valid[:, 0].all() or valid[-1].sum() != 1:
            raise ValueError("Contact interval mismatch")
        with h5py.File(root/"episodes"/row["hdf5"], "r") as f:
            if f.attrs["source_episode"] != row["source"]:
                raise ValueError("Mismatched contact observations")
            joints = np.vstack((f["observations/qpos"][sl, :6], f["action"][stop-1, :6]))
        xyz = tcp_poses(joints)[0] * 1000
        uv.append(normalized_goal_center(row["goal_xyxy"], row["source_size"]))
        endpoints.append(xyz[-1])
        records.append((data["raw"][sl, :, :3].clone(), data["expert"][sl, :, :3]*1000,
                        valid, torch.from_numpy(xyz[:-1]).float()))
    uv, endpoints = np.stack(uv), np.stack(endpoints)
    coef = calibration(uv, endpoints)
    goals = np.column_stack((np.ones(len(uv)), uv)) @ coef
    errors = torch.cat([torch.tensor(p, dtype=torch.float32) - rec[3] for p, rec in zip(goals, records)])
    raw, expert, valid = (torch.cat(v) for v in list(zip(*records))[:3])
    print("Training only", len(records), "episodes", len(raw), "frames, calibration MAE mm",
          np.abs(goals-endpoints).mean(0), flush=True)
    return coef, raw, expert, valid, errors


def fit(head, raw, expert, valid, errors, steps):
    # Estimate per-offset reach only from descent commands, never push labels.
    lengths = torch.linalg.vector_norm(expert, dim=2).masked_fill(~valid, float("nan"))
    reach = torch.nanquantile(lengths, .99, dim=0).cummax(0).values
    if not (torch.isfinite(reach).all() and reach.min() > 0):
        raise ValueError("Empty or non-finite training reach")
    head.reach_mm.copy_(reach[:, None])
    opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    weights = 1 + 3*torch.exp(-head.time*10)
    losses = []
    for _ in range(steps):
        idx = torch.randint(len(raw), (128,), device=raw.device)
        # Demonstrations rarely contain lateral drift or Z undershoot. Translate
        # the state relative to the same command, without fabricating RGB data.
        shift = torch.zeros_like(errors[idx])
        shift[:64].uniform_(-25., 25.)
        label = expert[idx] + shift[:, None, :]
        length = torch.linalg.vector_norm(label, dim=2, keepdim=True)
        label = label * (head.reach_mm / length.clamp_min(1e-6)).clamp_max(1.)
        pred = head(raw[idx], errors[idx]+shift)
        weight = valid[idx, :, None] * weights
        loss = ((pred-label).abs()*weight).sum() / (3*weight.sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
        schedule.step()
        losses.append(loss.detach())
    if not torch.isfinite(torch.stack(losses)).all():
        raise ValueError("Non-finite contact loss")
    return float(torch.stack(losses[-100:]).mean())


def train(root, out, steps):
    if steps <= 0 or (out/"final.pt").exists():
        raise ValueError("Use a fresh output folder and a positive step count")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rows, ids, val, audit = manifest(root)
    path = root/"v8c/final.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (digest != json.loads((root/"evaluation/summary.json").read_text())["v8c_sha256"]
            or ck["audit_sha256"] != audit or ck["train_trials"] != ids or ck["validation_trials"] != val):
        raise ValueError("V8-C audit or split mismatch")
    base, stats = load_pick("pick-v8c", path)
    model = PickContactACT(base, CONTACT).cuda()
    model.mean_mm.copy_(stats["action_mean"][:3]*1000)
    model.std_mm.copy_(stats["action_std"][:3]*1000)
    coef, raw, expert, valid, errors = samples(root, rows, ck["protocol"]["parent_sha256"])
    loss = fit(model.head, raw.cuda()*model.std_mm+model.mean_mm, expert.cuda(), valid.cuda(),
               errors.cuda(), steps)
    config = dict(ck["config"], contact_xyz=CONTACT)
    protocol = dict(name="V8-C contact XYZ", parent_sha256=digest, seed=42,
                    train_trials=ids, validation_trials=val, frames=len(raw), steps=steps,
                    calibration="train commanded xyz at push_out-1, Huber XY, median Z",
                    coef_uv_mm=coef.tolist(), reach_mm=model.head.reach_mm.flatten().tolist(),
                    translated_fraction=.5, max_shift_mm=25, last100_mae_mm=loss, config=config)
    payload = dict(ck, config=config, protocol=protocol, initialization="frozen_pick_v8c",
                   weights=model.cpu().state_dict(), step=steps, training_steps=steps, batch_size=128,
                   stats=dict(ck["stats"], contact_xyz_coef_mm=torch.tensor(coef, dtype=torch.float32)))
    payload.pop("ticks_per_block", None)
    out.mkdir(exist_ok=True, parents=True)
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False))
    torch.save(payload, out/"final.tmp")
    (out/"final.tmp").replace(out/"final.pt")
    print(out, "loss", loss, "reach mm", protocol["reach_mm"][::10], "calibration", coef, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--steps", type=int, default=3000)
    args = cli.parse_args()
    train(args.run, args.out or args.run/"v8c_xyz", args.steps)
