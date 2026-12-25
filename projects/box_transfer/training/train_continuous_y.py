"""Paired single-residual experiment covering push and withdrawal without a handoff."""
import argparse
import json
from pathlib import Path

import torch

from joint_goal_act import PROJECT
from phase_data import HORIZON, RUN
from train_phase_goal import read_split
from train_placement import build_policy
from train_visual_action import BLOCK, V5, blocks, fit, frozen
from train_visual_phase import visual_split
from visual_action import continuous_prefix


@torch.no_grad()
def prepare_shared(base, data, config):
    axis = base.axes.index(config["axis"])
    goal = base.goals.index(config["goal"])
    camera = base.phase_head.cameras.index(config["camera"])
    ids = data["phase"].new_tensor([base.phases.index(p) for p in config["phases"]])
    phases = []
    for i in range(0, len(data["q"]), 256):
        sl = slice(i, i+256)
        logits = base.phase_head(data["q"][sl], data["raw"][sl], data["visual"][sl,:1])
        phases.append(logits.argmax(-1))
    active = continuous_prefix(torch.cat(phases), ids) & (data["phase"] >= 0)
    return dict(grid=data["visual"][:,camera], q=data["q"], goal=base.goal(data["marker"])[:,goal],
                base=data["raw"][...,axis], active=active[:,None])


def train(out, steps, seeds):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base, stats, ck, digest = frozen()
    cfg = json.loads((PROJECT/"config/placement_continuous_y.json").read_text())
    policy = build_policy("act", dict(ck["config"], visual_action=cfg))
    missing, extra = policy.load_state_dict(ck["weights"], strict=False)
    assert not extra and set(missing) == {"visual_action."+k for k in policy.visual_action.state_dict()}
    axis = policy.axis
    del policy
    starts = []
    data = read_split(RUN/"cache", ck["train_trials"], starts)
    data["visual"] = visual_split(V5/"cache", ck["train_trials"])[:, :1].contiguous()
    inputs = prepare_shared(base, data, cfg)
    selected = data["phase"].new_tensor([base.phases.index(p) for p in cfg["phases"]])
    ticks = blocks(data["phase"][:,0], starts, selected, HORIZON, BLOCK)
    target = (data["expert"][...,axis]-stats["action_mean"][axis])/stats["action_std"][axis]-inputs["base"]
    active = inputs["active"][:,0]
    limits = target.abs().masked_fill(~active, float("nan"))
    scales = torch.nanquantile(limits, .95, dim=0, keepdim=True)
    assert torch.isfinite(scales).all() and (scales > 0).all()
    protocol = dict(v5_sha256=digest, train_trials=ck["train_trials"], validation_trials=ck["validation_trials"],
                    steps=steps, seeds=seeds, blocks_per_batch=8, ticks_per_block=BLOCK, visual_action=cfg,
                    frames=int(active[:,0].sum()), active_steps=int(active.sum()),
                    limits_mm=(scales[0]*stats["action_std"][axis]*1000).tolist())
    out.mkdir(parents=True, exist_ok=True)
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False))
    print("eligible", protocol["frames"], protocol["active_steps"], "max limit", max(protocol["limits_mm"]))
    for seed in seeds:
        for name, visual in (("A",False), ("B",True)):
            head = fit(inputs, target, scales, ticks, seed, steps, visual)
            params = {k:v.cpu() for k,v in head.state_dict().items()}
            dest = out/name
            dest.mkdir(exist_ok=True)
            torch.save(params, dest/f"head_{seed}.pt")
            if seed == seeds[0]:
                weights = dict(ck["weights"])
                weights.update({"visual_action."+k:v for k,v in params.items()})
                config = dict(ck["config"], visual_action=dict(cfg, use_image=visual))
                payload = dict(ck, config=config, weights=weights, v5_sha256=digest, seed=seed,
                               training_steps=steps, step=steps, head_steps=0, initialization="frozen_v5b",
                               batch_size=8, ticks_per_block=BLOCK)
                torch.save(payload, dest/"final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or (args.run/"protocol.json").exists():
        parser.error("Use a new run, positive step count and unique seeds")
    train(args.run, args.steps, args.seeds)
