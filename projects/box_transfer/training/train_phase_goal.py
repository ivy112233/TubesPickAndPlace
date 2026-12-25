"""Train only phase, visual goal and residual heads on cached ACT predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from joint_goal_act import BASELINE, validate
from phase_data import BASE, PHASES, RUN, HORIZON, baseline_hash
from phase_goal_act import PhaseGoalACT, phase_mask, apply_residual
from relative_tcp import add_relative_chunks
from train_placement import ACT, build_policy, load_checkpoint, read_trial

BATCH, STEPS = 128, 6000


def read_split(cache, ids, starts=None):
    episodes = [torch.load(cache/f"{i}.pt", weights_only=True) for i in ids]
    if starts is not None:
        starts.extend(torch.tensor([0] + [len(e["q"]) for e in episodes[:-1]]).cumsum(0).tolist())
    return {k:torch.cat([e[k] for e in episodes]).cuda() for k in episodes[0]}


@torch.no_grad()
def evaluate(model, data, stats):
    model.eval()
    parts = [model.decode(*[data[k][i:i+256] for k in ("q","raw","marker","yz")])
             for i in range(0,len(data["q"]),256)]
    pred = torch.cat([p[0] for p in parts])
    phase, mask = (torch.cat([p[3][k] for p in parts]) for k in ("phase","mask"))
    truth, raw = data["phase"], data["raw"]
    valid = truth >= 0
    allowed = phase_mask(truth)
    if (not torch.isfinite(pred).all() or not torch.equal(pred[...,2:],raw[...,2:])
            or not torch.equal(pred[...,:2][~mask],raw[...,:2][~mask])):
        raise ValueError("Frozen ACT output changed outside the gates")
    result = dict(accuracy=(phase[valid] == truth[valid]).float().mean().item(),
                  current_accuracy=(phase[:,0] == truth[:,0]).float().mean().item(),
                  frames=len(raw), steps=int(valid.sum()), inactive_mismatches=0)
    for key, p in (("base",raw), ("new",pred)):
        error = (p*stats["action_std"] + stats["action_mean"] - data["expert"]).abs()*1000
        result[key+"_xyz_mm"] = error[:,:,:3][valid].mean().item()
        result[key+"_xyz8_mm"] = error[:,:8,:3][valid[:,:8]].mean().item()
        for j, axis in enumerate(("x","y")):
            result[key+"_"+axis+"_mm"] = error[:,:,j][allowed[:,:,j]].mean().item()
    result["phase_confusion"] = torch.bincount(
        truth[valid]*len(PHASES)+phase[valid], minlength=len(PHASES)**2).view(len(PHASES),-1).tolist()
    for j, axis in enumerate(("x","y")):
        actual, expected = mask[...,j] & valid, allowed[...,j]
        result[axis+"_recall"] = ((actual & expected).sum()/expected.sum()).item()
        result[axis+"_false_steps"] = int((actual & ~expected).sum())
    result["clear_corrected_steps"] = int(mask[truth == PHASES.index("clear")].sum())
    result["clear_total_steps"] = int((truth == PHASES.index("clear")).sum())
    return result


def train(run):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cache, out = run/"cache", run/"act"
    audit = (BASE/"audit.json").read_bytes()
    digest = hashlib.sha256(audit).hexdigest()
    if (hashlib.sha256(BASELINE.read_bytes()).hexdigest() != baseline_hash() or
            json.loads((cache/"source.json").read_text()) != dict(
                audit=digest, parent=baseline_hash(), phases=list(PHASES), horizon=HORIZON)):
        raise ValueError("Stale cache")
    parent = torch.load(BASELINE, map_location="cpu", weights_only=True)
    act = build_policy("act", ACT)
    act.load_state_dict(parent.pop("weights"))
    model = PhaseGoalACT(act).cuda()
    train_ids, val_ids = parent["train_trials"], parent["validation_trials"]
    starts = []
    data = read_split(cache, train_ids, starts)
    val = read_split(cache, val_ids)
    rows = {r["trial"]:r for r in json.loads((run/"labels.json").read_text())}
    targets, marker = data["target"][starts], data["marker"][starts]
    stats = {k:v.cuda() for k,v in parent["stats"].items()}
    stats.update(target_mean=targets.mean(0), target_std=targets.std(0).clamp(min=.01))
    for key in ("qpos_mean","qpos_std","target_mean","target_std"):
        getattr(model,key).copy_(stats[key])
    contacts = torch.tensor([rows[i]["push_end_y_m"]-rows[i]["target_m"][3] for i in train_ids])
    model.contact_y.copy_(contacts.median())
    for split in (data, val):
        split["yz"] = model.measured_yz(split["q"])
    design = torch.cat((marker, torch.ones_like(marker[:,:1])),1)
    goal = (targets-stats["target_mean"])/stats["target_std"]
    coef = torch.linalg.lstsq(design.cpu().double(), goal.cpu().double()).solution.float()
    with torch.no_grad():
        model.goal.weight.copy_(coef[:2].T)
        model.goal.bias.copy_(coef[2])
    opt = torch.optim.AdamW([dict(params=model.phase_head.parameters(),lr=.002),
                             dict(params=model.goal.parameters(),lr=.0002),
                             dict(params=model.local.parameters(),lr=.001)], weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00005)
    weights = torch.bincount(data["phase"][:,0]).float().rsqrt()
    weights /= weights.mean()
    out.mkdir(exist_ok=False)
    config = dict(ACT, joint_goal=True, phase_goal=True, phase_threshold=model.threshold)
    best, history = (float("inf"),float("inf")), []
    print("training", len(data["q"]), "validation", len(val["q"]), flush=True)
    with (out/"metrics.jsonl").open("x", buffering=1) as log:
        for step in range(1,STEPS+1):
            model.train()
            idx = torch.randint(len(data["q"]), (BATCH,), device="cuda")
            batch = {k:v[idx] for k,v in data.items()}
            raw, phase, target = batch["raw"], batch["phase"], batch["target"]
            goal, bias, gain, logits = model.heads(batch["q"], raw, batch["marker"], batch["yz"])
            ce = F.cross_entropy(logits.flatten(0,1), phase.flatten(), weight=weights, ignore_index=-100)
            goal_error = (target-stats["target_mean"])/stats["target_std"]
            release = F.smooth_l1_loss(goal[:,:3],goal_error[:,:3],beta=.05)
            push = F.smooth_l1_loss(goal[:,3],goal_error[:,3],beta=.05)
            # Expert masks supervise only eligible steps. Evaluation always uses predicted gates.
            mask = phase_mask(phase)
            pred = apply_residual(raw, bias, gain, goal, mask)
            expert = (batch["expert"]-stats["action_mean"])/stats["action_std"]
            denom = mask.sum((0,1)).clamp_min(1)
            action = (((pred-expert)[...,:2].abs()*mask).sum((0,1))/denom).mean()
            delta = (goal.roll(1,0)-goal)[:,None,[0,3]]
            physical = (target.roll(1,0)-target)[:,None,[0,3]]
            expected = batch["progress"]*physical/stats["action_std"][:2]
            contrast = (((gain*delta-expected).abs()*mask).sum((0,1))/denom).mean()
            loss = ce + action + release + push + .15*contrast
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            history.append(torch.stack([loss,ce,action,release,push,contrast]).detach())
            if step % 250:
                continue
            avg = torch.stack(history).mean(0)
            history.clear()
            if not torch.isfinite(avg).all():
                raise ValueError(f"Invalid loss at {step}")
            row = dict(zip(("loss","ce","action","release","push","contrast"), avg.tolist()), step=step)
            if step % 500 == 0:
                metrics = evaluate(model,val,stats)
                row["validation"] = metrics
                # Prefer checkpoints with no cross-phase leakage before ranking
                # by mean position error (mm) plus the phase error rate.
                score = (metrics["x_false_steps"] + metrics["y_false_steps"],
                         metrics["new_xyz_mm"] + 1 - metrics["accuracy"])
                if score < best:
                    best = score
                    ckpt = dict(parent, config=config, weights=model.state_dict(), stats=stats,
                                step=step, validation=metrics, seed=42, training_steps=STEPS, batch_size=BATCH,
                                initialization="frozen_relative_tcp_act", parent_sha256=baseline_hash(),
                                phases=list(PHASES), target_spec=["release_x_m","release_y_m","release_z_m","push_dy_m"],
                                loss_weights=dict(phase=1,action=1,release=1,push=1,contrast=.15))
                    torch.save(ckpt,out/"best.tmp")
                    (out/"best.tmp").replace(out/"best.pt")
            print(json.dumps(row,allow_nan=False), file=log)
            print(step, "loss", round(row["loss"],5), "best", best, flush=True)
    reloaded, saved_stats, saved = load_checkpoint(out/"best.pt")
    original = torch.load(BASELINE,map_location="cpu",weights_only=True)["weights"]
    if any(not torch.equal(v,saved["weights"]["act."+k]) for k,v in original.items()):
        raise ValueError("ACT weights changed")
    metrics = evaluate(reloaded,val,saved_stats)
    if metrics != saved["validation"]:
        raise ValueError("Reload verification failed")
    trials = {}
    for r in json.loads(audit)["episodes"]:
        i = r["trial"]
        if i in val_ids:
            ep = read_trial(BASE/"episodes"/r["hdf5"])
            add_relative_chunks(ep,HORIZON)
            ep["target"] = rows[i]["target_m"]
            trials[i] = ep
    standard = validate(reloaded,trials,val_ids,saved_stats)
    report = dict(step=saved["step"], frozen_act_verified=True, **standard, full=metrics)
    (out/"verified.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    train(parser.parse_args().run)
