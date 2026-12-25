"""Train the placement template on the audited frozen-policy cache, without hardware."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from joint_goal_act import BASELINE, PROJECT, validate
from phase_data import BASE, PHASES, RUN, HORIZON, baseline_hash
from placement_template import TARGETS
from relative_tcp import add_relative_chunks
from train_phase_goal import BATCH, STEPS, read_split
from train_placement import ACT, build_policy, load_checkpoint, read_trial


def adapt(data, model):
    # Never infer the target columns or expert class IDs from JSON ordering.
    if set(model.phases) != set(PHASES):
        raise ValueError("Placement phases must match the cache")
    phase = data["phase"]
    indices = phase.new_tensor([model.phases.index(name) for name in PHASES])
    data["phase"] = torch.where(phase >= 0, indices[phase.clamp_min(0)], phase)
    data["target"] = data["target"][:, [TARGETS[name] for name in model.goals]]
    return data


def masked_mae(error, mask):
    count = mask.sum((0, 1))
    per_axis = (error.abs() * mask).sum((0, 1)) / count.clamp_min(1)
    return per_axis.sum() / (count > 0).sum().clamp_min(1)


def losses(model, batch, stats, weights, contrast_links):
    raw, phase, target = batch["raw"], batch["phase"], batch["target"]
    goal, bias, gain, logits = model.heads(batch["q"], raw, batch["marker"], labels=phase)
    ce = F.cross_entropy(logits.flatten(0, 1), phase.flatten(), weight=weights, ignore_index=-100)
    target_loss = F.smooth_l1_loss(goal, (target-stats["target_mean"])/stats["target_std"],
                                  beta=.05, reduction="none").sum(1).mean()
    links, mask = model.route(phase)
    pred = model.correct(raw, goal, bias, gain, links, mask)
    expert = (batch["expert"]-stats["action_mean"])/stats["action_std"]
    action = masked_mae(pred-expert, mask)
    # Only the two recorded expert progress curves define a physical swap target.
    contrast = raw.new_zeros(())
    for axis, column, stage in contrast_links:
        delta = goal.roll(1, 0)[:, column] - goal[:, column]
        physical = target.roll(1, 0)[:, column] - target[:, column]
        expected = batch["progress"][:, :, axis] * physical[:, None] / stats["action_std"][axis]
        valid = mask[:, :, axis] & links[:, None, axis, column] & (phase == stage)
        error = gain[:, :, axis, column] * delta[:, None] - expected
        contrast = contrast + (error.abs()*valid).sum() / valid.sum().clamp_min(1)
    contrast = contrast / max(len(contrast_links), 1)
    return torch.stack((ce + action + target_loss + .15*contrast, ce, action, target_loss, contrast))


@torch.no_grad()
def evaluate(model, data, stats):
    model.eval()
    parts = [model.decode(*[data[k][i:i+256] for k in ("q", "raw", "marker")])
             for i in range(0, len(data["q"]), 256)]
    pred = torch.cat([p[0] for p in parts])
    phase, mask = (torch.cat([p[3][key] for p in parts]) for key in ("phase", "mask"))
    truth, raw = data["phase"], data["raw"]
    valid = truth >= 0
    allowed = model.route(truth)[1]
    if not torch.isfinite(pred).all() or not torch.equal(pred[~mask], raw[~mask]):
        raise ValueError("Invalid prediction or inactive axis changed")
    wrong = mask & (~allowed | (phase != truth)[..., None]) & valid[..., None]
    result = dict(frames=len(truth), steps=int(valid.sum()), inactive_mismatches=0,
                  accuracy=(phase[valid] == truth[valid]).float().mean().item(),
                  current_accuracy=(phase[:, 0] == truth[:, 0]).float().mean().item(),
                  false_steps=int(wrong.any(-1).sum()),
                  false_by_phase={name: int(wrong[truth == i].any(-1).sum())
                                  for i, name in enumerate(model.phases)})
    for prefix, value in (("base", raw), ("new", pred)):
        err = (value*stats["action_std"] + stats["action_mean"] - data["expert"]).abs()
        result[prefix+"_xyz_mm"] = 1000*err[valid][:, :3].mean().item()
        result[prefix+"_xyz8_mm"] = 1000*err[:, :8, :3][valid[:, :8]].mean().item()
        for j, axis in enumerate(model.axes):
            active = allowed[..., j]
            if active.any():
                result[f"{axis}_recall"] = mask[..., j][active].float().mean().item()
                result[f"{prefix}_{axis}_mae"] = err[..., j][active].mean().item()
    return result


def train(run, source, template, steps, head_steps):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    spec = json.loads(template.read_text())
    config = dict(ACT, placement_template=spec)
    cache, out = source/"cache", run/"act"
    audit = (BASE/"audit.json").read_bytes()
    digest = hashlib.sha256(audit).hexdigest()
    parent_hash = baseline_hash()
    if (hashlib.sha256(BASELINE.read_bytes()).hexdigest() != parent_hash or
            json.loads((cache/"source.json").read_text()) != dict(
                audit=digest, parent=parent_hash, phases=list(PHASES), horizon=HORIZON)):
        raise ValueError("Stale ACT cache")
    parent = torch.load(BASELINE, map_location="cpu", weights_only=True)
    model = build_policy("act", config).cuda()
    original = parent.pop("weights")
    model.act.load_state_dict(original)
    train_ids, val_ids = parent["train_trials"], parent["validation_trials"]
    starts = []
    data = adapt(read_split(cache, train_ids, starts), model)
    val = adapt(read_split(cache, val_ids), model)
    targets, marker = data["target"][starts], data["marker"][starts]
    stats = {k: v.cuda() for k, v in parent["stats"].items()}
    stats.update(target_mean=targets.mean(0), target_std=targets.std(0).clamp(min=.01))
    design = torch.cat((marker, torch.ones_like(marker[:, :1])), 1)
    goal = (targets-stats["target_mean"])/stats["target_std"]
    coef = torch.linalg.lstsq(design.cpu().double(), goal.cpu().double()).solution.float()
    with torch.no_grad():
        model.goal.weight.copy_(coef[:-1].T)
        model.goal.bias.copy_(coef[-1])
    opt = torch.optim.AdamW([dict(params=model.phase_head.parameters(), lr=.002),
                             dict(params=model.goal.parameters(), lr=.0002),
                             dict(params=model.local.parameters(), lr=.001)], weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    weights = torch.bincount(data["phase"][:, 0]).float().rsqrt()
    weights /= weights.mean()
    contrast_links = [(i, model.goals.index(g), model.phases.index(stage))
                      for i, (g, stage) in enumerate((("X", "carry"), ("D", "push"))) if g in model.goals]
    out.mkdir(parents=True, exist_ok=False)
    (out/"template.json").write_text(json.dumps(spec, indent=2))
    best, history = None, []
    print("training", len(data["q"]), "validation", len(val["q"]), flush=True)
    with (out/"metrics.jsonl").open("x") as log:
        for step in range(1, steps+1):
            # Keep the selected routing stable while the residual MLP continues fitting.
            if step == head_steps + 1:
                model.goal.requires_grad_(False)
                model.phase_head.requires_grad_(False)
            model.train()
            idx = torch.randint(len(data["q"]), (BATCH,), device="cuda")
            values = losses(model, {k: v[idx] for k, v in data.items()}, stats, weights, contrast_links)
            opt.zero_grad(set_to_none=True)
            values[0].backward()
            opt.step()
            schedule.step()
            history.append(values.detach())
            if step % 500 and step != steps:
                continue
            avg = torch.stack(history).mean(0)
            history.clear()
            if not torch.isfinite(avg).all():
                raise ValueError("Nonfinite loss")
            metrics = evaluate(model, val, stats)
            row = dict(zip(("loss", "phase", "action", "goal", "contrast"), avg.tolist()),
                       step=step, validation=metrics)
            score = (metrics["false_steps"], metrics["new_xyz_mm"] + 1 - metrics["accuracy"])
            if best is None or score < best:
                best = score
                ckpt = dict(parent, config=config, weights=model.state_dict(), stats=stats,
                            step=step, validation=metrics, seed=42, training_steps=steps,
                            head_steps=head_steps, batch_size=BATCH,
                            initialization="frozen_relative_tcp_act", parent_sha256=parent_hash,
                            phases=list(model.phases), target_spec=list(model.goals))
                torch.save(ckpt, out/"best.tmp")
                (out/"best.tmp").replace(out/"best.pt")
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(step, "loss", row["loss"], "false", metrics["false_steps"],
                  "xyz", metrics["new_xyz_mm"], "best", best, flush=True)
    reloaded, saved_stats, saved = load_checkpoint(out/"best.pt")
    if any(not torch.equal(v, saved["weights"]["act."+k]) for k,v in original.items()):
        raise ValueError("ACT weights changed")
    metrics = evaluate(reloaded, val, saved_stats)
    if metrics != saved["validation"]:
        raise ValueError("Reload verification failed")
    trials = {}
    for record in json.loads(audit)["episodes"]:
        i = record["trial"]
        if i in val_ids:
            ep = read_trial(BASE/"episodes"/record["hdf5"])
            add_relative_chunks(ep, HORIZON)
            ep["target"] = adapt(torch.load(cache/f"{i}.pt", map_location="cpu", weights_only=True),
                                 reloaded)["target"][0].tolist()
            trials[i] = ep
    report = dict(step=saved["step"], frozen_act_verified=True, goals=list(reloaded.goals),
                  **validate(reloaded, trials, val_ids, saved_stats), full=metrics)
    (out/"verified.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=RUN)
    parser.add_argument("--template", type=Path, default=PROJECT/"config/placement_template.json")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--head-steps", type=int, default=500,
                        help="Freeze goal and phase heads after this many updates")
    args = parser.parse_args()
    if min(args.steps, args.head_steps) < 1:
        parser.error("step counts must be positive")
    train(args.run, args.source, args.template, args.steps, min(args.steps, args.head_steps))
