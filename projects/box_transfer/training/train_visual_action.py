"""Freeze V5-B and train matched residuals with and without direct D455 information."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from joint_goal_act import PROJECT
from phase_data import PHASES, HORIZON, RUN
from train_phase_goal import read_split
from train_placement import CAMERAS, build_policy, load_checkpoint
from train_visual_phase import visual_split
from visual_action import VisualActionHead

V5 = RUN.parent/"20261214_visual_phase_v5"
PARENT = V5/"V5-B/final.pt"
CONFIG = PROJECT/"config/placement_visual_action.json"
BLOCK = 32


def frozen():
    base, stats, ck = load_checkpoint(PARENT)
    manifest = json.loads((V5/"cache/source.json").read_text())
    if (manifest != dict(parent_sha256=ck["v3b_sha256"], audit=ck["audit_sha256"], cameras=list(CAMERAS))
            or base.phase_head.cameras != (CAMERAS[0],) or base.phases != PHASES
            or ck["validation_trials"] != [1,18,27,35,45]
            or sorted(ck["train_trials"]+ck["validation_trials"]) != list(range(1,51))):
        raise ValueError("Unexpected V5-B cache or split")
    return base.requires_grad_(False), stats, ck, hashlib.sha256(PARENT.read_bytes()).hexdigest()


@torch.no_grad()
def prepare(base, stats, data, config):
    axis, goal_idx = base.axes.index(config["axis"]), base.goals.index(config["goal"])
    phases = [base.phases.index(name) for name in config["phases"]]
    camera = base.phase_head.cameras.index(config["camera"])
    rows = []
    for i in range(0, len(data["q"]), 256):
        q, raw, marker, grid = [data[k][i:i+256] for k in ("q","raw","marker","visual")]
        pred, goal, _, info = base.decode(q, raw, marker, visual=grid[:, :1])
        active = torch.stack([(info["phase"][:, :1] == k) & info["mask"][..., axis]
                              for k in phases], dim=1)
        rows.append((pred, goal[:,goal_idx], info["phase"], info["mask"], active))
    pred, goal, phase, mask, active = [torch.cat(part) for part in zip(*rows)]
    inputs = dict(grid=data["visual"][:, camera], q=data["q"], goal=goal,
                  base=pred[..., axis], active=active)
    return inputs, (pred*stats["action_std"]+stats["action_mean"], phase, mask)


def blocks(labels, starts, selected, horizon, length):
    # Block end is always within one demonstration. Context spans the complete ensemble.
    ticks = torch.arange(len(labels), device=labels.device)
    valid = torch.zeros_like(ticks, dtype=torch.bool)
    for lo, hi in zip(starts, starts[1:]+[len(labels)]):
        valid[lo+horizon-1:max(lo+horizon-1, hi-length+1)] = True
    return ticks[valid & torch.isin(labels, selected)]


def ensemble_loss(error, horizon):
    """Weighted diagonal of signed errors, with the oldest plan first."""
    age = torch.arange(horizon-1, -1, -1, device=error.device)
    t = torch.arange(horizon-1, error.shape[1], device=error.device)[:, None]
    weights = (-.01*age.flip(0).float()).softmax(0)
    return (error[:, t-age, age]*weights).sum(-1).abs().mean()


def fit(inputs, target, scales, ticks, seed, steps, visual, *, initial=None):
    torch.manual_seed(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    head = VisualActionHead(inputs["grid"].shape[1:], inputs["q"].size(1), HORIZON, len(scales)).cuda()
    if initial is not None:
        head.load_state_dict(initial)
    head.scale.copy_(scales)
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    offsets = torch.arange(1-HORIZON, BLOCK, device="cuda")
    losses = []
    for step in range(steps):
        start = ticks[torch.randint(len(ticks), (8,), device="cuda", generator=gen)]
        idx = (start[:,None]+offsets).flatten()
        batch = {k: v[idx] for k,v in inputs.items()}
        if not visual:
            batch["grid"].zero_()
        pred = head(**batch)
        err = pred - target[idx]
        valid = batch["active"].any(1)
        local = (err.abs()*valid).sum()/valid.sum().clamp_min(1)
        temporal = ensemble_loss(err.view(len(start), len(offsets), HORIZON), HORIZON)
        loss = local + temporal
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
        scheduler.step()
        losses.append(loss.detach())
    if not torch.isfinite(torch.stack(losses)).all():
        raise ValueError("Invalid loss")
    print("visual", visual, "seed", seed, "last100", float(torch.stack(losses[-100:]).mean()), flush=True)
    return head.eval()


def train(out, steps, seeds):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base, stats, ck, digest = frozen()
    config = json.loads(CONFIG.read_text())
    full_config = dict(ck["config"], visual_action=config)
    # Check compatibility with the production architecture before the first update.
    policy = build_policy("act", full_config)
    missing, extra = policy.load_state_dict(ck["weights"], strict=False)
    assert not extra and set(missing) == {k for k in policy.state_dict() if k.startswith("visual_action.")}
    axis = policy.axis
    del policy
    starts = []
    data = read_split(RUN/"cache", ck["train_trials"], starts)
    data["visual"] = visual_split(V5/"cache", ck["train_trials"])[:, :1].contiguous()
    inputs, _ = prepare(base, stats, data, config)
    target = (data["expert"][...,axis]-stats["action_mean"][axis])/stats["action_std"][axis]-inputs["base"]
    valid = data["phase"] >= 0
    inputs["active"] &= valid[:,None]
    selected = data["phase"].new_tensor([base.phases.index(p) for p in config["phases"]])
    ticks = blocks(data["phase"][:,0], starts, selected, HORIZON, BLOCK)
    # Bound each horizon by the training error distribution, excluding padded steps.
    active = inputs["active"]
    abs_error = target[:,None].abs().expand_as(active).masked_fill(~active, float("nan"))
    scales = torch.nanquantile(abs_error, .95, dim=0).nan_to_num(0)
    if not (scales.max(1).values > 0).all():
        raise ValueError("No eligible samples for a requested phase")
    info = dict(v5_sha256=digest, train_trials=ck["train_trials"], validation_trials=ck["validation_trials"],
                visual_action=config, steps=steps, seeds=seeds, blocks_per_batch=8, ticks_per_block=BLOCK,
                eligible_frames=active[:,:,0].sum(0).tolist(), eligible_steps=active.sum((0,2)).tolist(),
                limits_mm=(scales*stats["action_std"][axis]*1000).tolist())
    out.mkdir(exist_ok=True, parents=True)
    (out/"protocol.json").write_text(json.dumps(info, indent=2))
    print("frames", info["eligible_frames"], "steps", info["eligible_steps"], flush=True)
    for seed in seeds:
        for visual, key in [(True, "D455"), (False, "control")]:
            head = fit(inputs, target, scales, ticks, seed, steps, visual)
            params = {k:v.cpu() for k,v in head.state_dict().items()}
            torch.save(params, out/f"{key}_{seed}.pt")
            if seed == seeds[0] and visual:
                weights = dict(ck["weights"])
                weights.update({"visual_action."+k:v for k,v in params.items()})
                payload = dict(ck, config=full_config, weights=weights, v5_sha256=digest,
                               seed=seed, training_steps=steps, step=steps, head_steps=0,
                               initialization="frozen_v5b", batch_size=8, ticks_per_block=BLOCK)
                torch.save(payload, out/"final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or (args.run/"protocol.json").exists():
        parser.error("Use a new run, positive step count and unique seeds")
    train(args.run, args.steps, args.seeds)
