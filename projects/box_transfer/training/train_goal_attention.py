"""Paired fine-tuning on the original 45 episodes. No phase labels or goal regression."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from goal_attention import GoalAttentionACT
from endpoint_loss import endpoint_loss, endpoint_mask
from phase_data import BASE, BASELINE, RUN, PHASES
from train_placement import load_checkpoint, normalized_goal_center
from train_visual_action import V5

SITES = dict(control="control", A="encoder", B="query")


def setup():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model, stats, ck = load_checkpoint(BASELINE)
    digest = hashlib.sha256(BASELINE.read_bytes()).hexdigest()
    raw = (BASE/"audit.json").read_bytes()
    cache = json.loads((RUN/"cache/source.json").read_text())
    grids = json.loads((V5/"cache/source.json").read_text())
    assert cache["parent"] == digest and cache["phases"] == list(PHASES)
    assert grids["audit"] == cache["audit"] == ck["audit_sha256"] == hashlib.sha256(raw).hexdigest()
    assert grids["cameras"] == ck["cameras"] and ck["validation_trials"] == [1,18,27,35,45]
    assert sorted(ck["train_trials"]+ck["validation_trials"]) == list(range(1,51))
    uv = {r["trial"]: torch.tensor(normalized_goal_center(r["goal_xyxy"], r["source_size"]))
          for r in json.loads(raw)["episodes"]}
    train = torch.stack([uv[i] for i in ck["train_trials"]])
    stats.update(goal_uv_mean=train.mean(0).cuda(), goal_uv_std=train.std(0).clamp_min(.01).cuda())
    return model, stats, ck, uv, digest


def state_with_goal(q, uv, stats):
    normalized = (uv.to(q)-stats["goal_uv_mean"])/stats["goal_uv_std"]
    return torch.cat((q, normalized.expand(len(q),2)),1)


def episode(i, uv, stats):
    data = torch.load(RUN/f"cache/{i}.pt",map_location="cpu",weights_only=True)
    maps = torch.load(V5/f"cache/{i}.pt",map_location="cpu",weights_only=True)
    q = state_with_goal(data["q"].cuda(),uv[i],stats)
    assert len(q)==len(maps) and maps.shape[1:]==(2,512,4,5)
    return q, maps.cuda(), data


def train(out, steps, batch, seeds, *, endpoints=False):
    act, stats, ck, uv, digest = setup()
    sites = {"A": "encoder"} if endpoints else SITES
    masks = []
    items, lengths = [], []
    for i in ck["train_trials"]:
        q, maps, data = episode(i,uv,stats)
        lengths.append(len(q))
        items.append((q,maps,data["expert"].cuda()))
        if endpoints:
            masks.append(endpoint_mask(data["phase"], PHASES))
    q, grids, targets = [torch.cat(part) for part in zip(*items)]
    del items, maps, data
    lengths = torch.tensor(lengths,device="cuda")
    starts = lengths.cumsum(0)-lengths
    targets = (targets-stats["action_mean"])/stats["action_std"]
    out.mkdir(exist_ok=True,parents=True)
    protocol = dict(parent_sha256=digest,seed_list=seeds,steps=steps,batch_size=batch,
                    train_trials=ck["train_trials"],validation_trials=ck["validation_trials"],
                    goal_mean=stats["goal_uv_mean"].tolist(),goal_std=stats["goal_uv_std"].tolist(),
                    sites=sites,base_lr=1e-5,goal_lr=.003,frames=len(q),latent="zero")
    if endpoints:
        masks = torch.cat(masks).cuda()
        protocol["endpoint_loss"] = dict(release_x="first_open", push_y="last_push",
                                         beta_mm=1., weight_per_mm=.01, reduction="sum_over_batch_size",
                                         counts=masks.sum((0,1)).tolist())
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    print("ready",len(q),protocol["goal_mean"],protocol["goal_std"],flush=True)
    for seed in seeds:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        ids = torch.randint(len(starts),(steps,batch),device="cuda",generator=gen)
        t = (torch.rand(ids.shape,device="cuda",generator=gen)*lengths[ids]).long()
        idx = starts[ids]+t
        left = lengths[ids]-t
        for key, site in sites.items():
            tic = time.monotonic()
            act.load_state_dict(ck["weights"])
            torch.manual_seed(seed)
            policy = GoalAttentionACT(act,site).cuda().eval().requires_grad_(False)
            m = policy.model
            modules = [m.transformer.encoder,m.transformer.decoder.layers[0],m.transformer.decoder.norm,
                       m.action_head,m.query_embed,m.input_proj_robot_state]
            for module in modules:
                module.requires_grad_(True).train()
            groups = [dict(params=[p for p in m.parameters() if p.requires_grad],lr=protocol["base_lr"])]
            if policy.goal is not None:
                policy.goal.requires_grad_(True)
                groups.append(dict(params=policy.goal.parameters(),lr=protocol["goal_lr"]))
            opt = torch.optim.AdamW(groups,weight_decay=1e-4,fused=True)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
            torch.manual_seed(seed)
            losses = []
            contributions = []
            horizon = torch.arange(50,device="cuda")
            for step in range(steps):
                ix = idx[step]
                state = q[ix]
                if site=="control":
                    state = state[:,:7]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    guess = policy.decode(state,grids[ix])
                    valid = horizon[None] < left[step,:,None]
                    loss = ((guess-targets[ix]).abs()*valid[:,:,None]).mean()
                if endpoints:
                    extra = endpoint_loss(guess, targets[ix], stats["action_std"], masks[ix])
                    contributions.append(extra.detach())
                    loss = loss + protocol["endpoint_loss"]["weight_per_mm"] * extra.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
                opt.step()
                schedule.step()
                losses.append(loss.detach())
                if step+1 in (50,steps) or (step+1)%250==0:
                    print(key,seed,step+1,round(float(torch.stack(losses[-100:]).mean()),6),
                          round(time.monotonic()-tic,1),flush=True)
            if not torch.isfinite(torch.stack(losses)).all():
                raise RuntimeError("nonfinite loss")
            if endpoints:
                terms = torch.stack(contributions).mean(0)
                if not (terms > 0).all():
                    raise RuntimeError("Missing endpoint supervision")
                print("Mean endpoint terms before weighting (X, Y)", seed, terms.tolist(), flush=True)
            folder=out/key
            folder.mkdir(exist_ok=True)
            changed = {k:p.detach().cpu() for k,p in policy.named_parameters() if p.requires_grad}
            torch.save(changed,folder/f"delta_{seed}.pt")
            if seed==seeds[0]:
                payload = dict(ck,config=dict(ck["config"],goal_attention=site),seed=seed,step=steps,
                               weights=policy.state_dict(),initialization="relative_tcp_best",parent_sha256=digest,
                               training_steps=steps,batch_size=batch,validation=None,
                               stats=ck["stats"] if site=="control" else stats)
                if endpoints:
                    payload["endpoint_loss"] = protocol["endpoint_loss"]
                torch.save(payload,folder/"final.pt")
            del policy, opt, schedule, groups, changed

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--endpoints", action="store_true", help="Train just V10-A with endpoint supervision")
    parser.add_argument("--steps",type=int,default=1200)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    a=parser.parse_args()
    if (a.run/"protocol.json").exists() or min(a.steps,a.batch)<1 or len(set(a.seeds))!=len(a.seeds):
        parser.error("Use a new run directory, unique seeds and positive batch and step counts")
    train(a.run,a.steps,a.batch,a.seeds,endpoints=a.endpoints)
