"""Adapt the V8-C phase-gated ACT to back contact, outward push and lift-off."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from torch.nn import functional as F

from export_picks import STAGES
from joint_goal_act import marker_features
from placement_template import build_placement_template
from relative_tcp import tcp_poses
from tcp_y_error import error_feature
from train_continuous_y import prepare_shared
from train_pick_act import manifest, read_pick
from train_placement import ACT, CAMERAS, load_checkpoint, normalized_goal_center
from train_visual_action import BLOCK, blocks, fit
from visual_phase import act_with_maps

H = ACT["num_queries"]
PHASES = STAGES[2:-1]
SELECTED = ("push_out", "push_clear")
SEED = 42


def template():
    phases = [dict(name=name) for name in PHASES]
    phases[PHASES.index("back_above")]["routes"] = {"x":["X"]}
    for name in SELECTED:
        phases[PHASES.index(name)]["routes"] = {"y":["D"]}
    return dict(version=1, goals=["X","D"], confidence=.99, lookahead=4, phases=phases)


def phases(stage):
    # First action interval can start immediately before back_above.
    ids = np.maximum(0, stage - STAGES.index(PHASES[0]))
    if ids.max() >= len(PHASES) or np.any(np.diff(ids) < 0):
        raise ValueError("Unexpected stage sequence")
    end = len(ids)
    t = np.arange(end)[:,None] + np.arange(H)
    return np.where(t < end, ids[t.clip(max=end-1)], -100)


def endpoint_fit(uv, y_mm):
    """Same affine feature as V8-C. Limit influence of the first five deeper pushes."""
    design = np.column_stack((np.ones(len(uv)), uv))
    if np.linalg.matrix_rank(design) != 3:
        raise ValueError("D455 calibration lacks spatial coverage")
    fit = least_squares(lambda c: design @ c - y_mm, [np.median(y_mm), 0., 0.],
                        loss="huber", f_scale=.5)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("TCP Y calibration failed")
    return fit.x, np.abs(design @ fit.x - y_mm)


@torch.no_grad()
def encode(act, stats, root, row):
    ep = read_pick(root, row)
    n = len(ep["qpos"])
    raw, marker, visual = [], [], []
    q = (torch.from_numpy(ep["qpos"]).cuda()-stats["qpos_mean"])/stats["qpos_std"]
    for i in range(0,n,128):
        rgb = torch.from_numpy(np.stack([ep[c][i:i+128] for c in CAMERAS], 1))
        images = rgb.cuda().permute(0,1,4,2,3).float().div_(255)
        output, grid = act_with_maps(act, q[i:i+128], images, CAMERAS[:1])
        raw.append(output)
        marker.append(marker_features(images[:,0]))
        visual.append(grid.half())
    xyz = tcp_poses(ep["qpos"][:,:6])[0]
    ts = row["observed_stage_ticks"]
    end_y = xyz[ts["push_clear"],1]
    target = [xyz[ts["back_contact"],0], xyz[ts["push_out"],1]-end_y]
    uv = normalized_goal_center(row["goal_xyxy"], row["source_size"])
    return dict(q=q.cpu(), raw=torch.cat(raw).cpu(), marker=torch.cat(marker).cpu(),
                visual=torch.cat(visual).cpu(), target=torch.tensor(target).float().expand(n,-1),
                uv=torch.from_numpy(uv).expand(n,-1), y=torch.tensor(xyz[:,1]*1000).float(),
                expert=torch.from_numpy(ep["relative_chunks"]), phase=torch.from_numpy(phases(ep["stage"])))


def features(root, rows, act, stats, digest):
    # Keep cache on the host between updates. Validation demonstrations are never encoded here.
    cache = root/"v8c"/"cache"
    cache.mkdir(exist_ok=True)
    starts, episodes, end_indices = [], [], []
    offset = 0
    for r in rows:
        if r["split"] != "train":
            continue
        f = cache/f"{r['trial']}.pt"
        if f.exists():
            cached = torch.load(f, map_location="cpu", weights_only=True)
            if cached["parent"] != digest or cached["source"] != r["source"]:
                raise ValueError("Cache not from this ACT")
            part = cached["data"]
        else:
            part = encode(act, stats, root, r)
            torch.save(dict(parent=digest, source=r["source"], data=part), f.with_suffix(".partial"))
            f.with_suffix(".partial").replace(f)
        starts.append(offset)
        end_indices.append(offset+r["observed_stage_ticks"]["push_clear"])
        offset += len(part["q"])
        episodes.append(part)
        if len(episodes)%5 == 0:
            print("ACT features", len(episodes), offset, flush=True)
    data = {k:torch.cat([p[k] for p in episodes]).cuda() for k in episodes[0]}
    if not all(torch.isfinite(t).all() for t in data.values()):
        raise ValueError("Non-finite ACT features")
    return data, starts, end_indices


def fit_phase(model, data, steps=2500):
    head = model.phase_head.train()
    weights = torch.bincount(data["phase"][:,0]).float().rsqrt()
    weights /= weights.mean()
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    loss_log = []
    for step in range(steps):
        idx = torch.randint(len(data["q"]), (128,), device="cuda")
        logits = head(data["q"][idx], data["raw"][idx], data["visual"][idx])
        loss = F.cross_entropy(logits.flatten(0,1), data["phase"][idx].flatten(),
                               weight=weights, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
        sched.step()
        loss_log.append(loss.detach())
    head.eval()
    return float(torch.stack(loss_log[-100:]).mean())


def fit_x(model, data, stats, starts, steps=2500):
    # X is the lateral position of the back contact. D initializes the shared V8-A branch.
    target = data["target"][starts]
    stats.update(target_mean=target.mean(0), target_std=target.std(0).clamp_min(.01))
    norm = (target-stats["target_mean"])/stats["target_std"]
    marker = data["marker"][starts]
    design = torch.cat((marker, torch.ones_like(marker[:,:1])), 1)
    coeff = torch.linalg.lstsq(design.cpu().double(), norm.cpu().double()).solution.float()
    with torch.no_grad():
        model.goal.weight.copy_(coeff[:-1].T)
        model.goal.bias.copy_(coeff[-1])
    model.goal.requires_grad_(False)
    sel = torch.where(data["phase"][:,0] == PHASES.index("back_above"))[0]
    opt = torch.optim.AdamW(model.local.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    loss_log = []
    for step in range(steps):
        idx = sel[torch.randint(len(sel), (128,), device="cuda")]
        raw = data["raw"][idx]
        goal = model.goal(data["marker"][idx])
        params = model.local(model.local_inputs(data["q"][idx], raw)).unflatten(-1,(7,3))
        links, mask = model.route(data["phase"][idx])
        pred = model.correct(raw, goal, params[...,0], params[...,1:], links, mask)
        truth = (data["expert"][idx,:,0]-stats["action_mean"][0])/stats["action_std"][0]
        loss = ((pred[...,0]-truth).abs()*mask[...,0]).sum()/mask[...,0].sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        loss_log.append(loss.detach())
    return float(torch.stack(loss_log[-100:]).mean())


def train(root):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    rows, ids, val, audit = manifest(root)
    out = root/"v8c"
    out.mkdir(exist_ok=True)
    if (out/"final.pt").exists():
        raise ValueError("Completed weights already exist")
    path = root/"act"/"best.pt"
    parent = hashlib.sha256(path.read_bytes()).hexdigest()
    act, stats, ck = load_checkpoint(path)
    if (ck["audit_sha256"] != audit or ck["train_trials"] != ids or ck["validation_trials"] != val
            or ck["config"] != ACT or ck["action_representation"] != "relative_tcp"
            or ck["stage_spec"]["task"] != "pick_from_table"
            or json.loads((root/"act"/"verified.json").read_text())["step"] != ck["step"]):
        raise ValueError("Unexpected baseline")
    print("Frozen ACT", parent, "step", ck["step"], flush=True)
    data, starts, end = features(root, rows, act, stats, parent)
    vision = dict(cameras=list(CAMERAS[:1]), grid=list(data["visual"].shape[2:]), use_actions=True)
    residual = dict(camera=CAMERAS[0], phases=list(SELECTED), axis="y", goal="D",
                    continuous=True, use_image=False, tcp_y_error=True)
    config = dict(ACT, placement_template=template(), visual_phase=vision, visual_action=residual)
    torch.manual_seed(SEED)
    model = build_placement_template(act, template(), ACT, vision=vision, residual=residual).cuda()
    phase_loss = fit_phase(model, data)
    print("Phase CE", phase_loss, flush=True)
    x_loss = fit_x(model, data, stats, starts)
    print("X loss", x_loss, flush=True)
    model.eval().requires_grad_(False)
    inputs = prepare_shared(model, data, residual)
    phase_ids = model.selected_ids
    ticks = blocks(data["phase"][:,0], starts, phase_ids, H, BLOCK)
    target = (data["expert"][...,1]-stats["action_mean"][1])/stats["action_std"][1]-inputs["base"]
    active = inputs["active"][:,0]
    scales = torch.nanquantile(target.abs().masked_fill(~active,float("nan")),.95,dim=0,keepdim=True)
    if not (torch.isfinite(scales).all() and (scales > 0).all() and np.isfinite([x_loss,phase_loss]).all()):
        raise ValueError("Invalid phase or continuous-head fit")
    print("V8-A warm start", int(active[:,0].sum()), "frames", flush=True)
    head = fit(inputs, target, scales, ticks, SEED, 2000, False)
    initial = head.state_dict()
    initial["branches.0.0.weight"][:,-H-1].zero_()
    coef, errors = endpoint_fit(data["uv"][starts].cpu().numpy(), data["y"][end].cpu().numpy())
    stats["push_end_y_coef_mm"] = torch.tensor(coef,device="cuda",dtype=torch.float32)
    a = stats["push_end_y_coef_mm"]
    inputs["goal"] = error_feature(a[0]+(data["uv"]*a[1:]).sum(1)-data["y"])
    print("V8-C signed Y feature", coef, "train fit MAE", errors.mean(), flush=True)
    head = fit(inputs, target, scales, ticks, SEED, 2000, False, initial=initial)
    model.visual_action.load_state_dict(head.state_dict())
    protocol = dict(name="pick_from_table V8-C", parent_sha256=parent, parent_step=ck["step"],
                    train_trials=ids, validation_trials=val, seed=SEED, phase_steps=2500, x_steps=2500,
                    warm_y_steps=2000, signed_y_steps=2000, phase_ce=phase_loss, x_loss=x_loss,
                    phases=list(PHASES), active_frames=int(active[:,0].sum()), active_steps=int(active.sum()),
                    calibration="training only, measured Y at push_clear, affine Huber 0.5 mm",
                    coef_uv_mm=coef.tolist(), train_fit_mae_mm=float(errors.mean()),
                    limits_mm=(scales[0]*stats["action_std"][1]*1000).tolist(), config=config)
    saved = {k:v for k,v in ck.items() if k not in ("validation","weights","step","training_steps","batch_size")}
    saved.update(config=config, stats=stats, weights=model.state_dict(), initialization="frozen_pick_act_then_v8a",
                 step=2000, training_steps=2000, batch_size=8, ticks_per_block=BLOCK, protocol=protocol)
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2,allow_nan=False))
    torch.save(saved, out/"final.tmp")
    (out/"final.tmp").replace(out/"final.pt")
    print("Saved",out/"final.pt",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    train(cli.parse_args().run)
