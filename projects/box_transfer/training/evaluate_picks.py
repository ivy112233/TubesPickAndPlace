"""Replay paired validation episodes with recorded observations, without executing actions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ensemble_reset import reset_ensemble
from relative_tcp import tcp_poses
from train_pick_act import manifest, read_pick
from train_pick_v8c import H, PHASES, SELECTED, phases
from train_placement import CAMERAS, act_inputs, load_checkpoint, normalized_goal_center


def timing(width, open_tick, close_tick):
    # First sustained midpoint crossing, in frames relative to the expert command.
    def first(ok, start, stop, target):
        hits = np.flatnonzero(np.convolve(ok[start:stop].astype(int), np.ones(3), "valid") == 3)
        return None if not len(hits) else int(start+hits[0]-target)
    return dict(open_delay=first(width > (39.3+90)/2, 0, close_tick, open_tick),
                close_delay=first(width < (90+50)/2, (open_tick+close_tick)//2, len(width), close_tick))


def score(pred, ep, phase, ticks, trace, key):
    truth = ep["relative_chunks"]
    # For a given absolute tick all chunk errors reference the same commanded pose.
    # Averaging signed translation errors therefore equals averaging absolute poses
    # then subtracting the command. No proposals cross a demonstration boundary.
    err = (pred-truth)*1000.
    delta = np.stack([reset_ensemble(err[...,i]) for i in (0,1,2,6)],1)
    xyz = delta[:,:3]
    dist = np.linalg.norm(xyz,axis=1)
    t = np.arange(len(xyz))
    push, clear = ticks["push_out"], ticks["push_clear"]
    op, cl = np.flatnonzero(np.diff(ep["action"][:,6]) != 0)+1
    valid = t[:,None]+np.arange(8) < len(t)
    trace[key+"_width_mm"] = trace["expert_width_mm"]+delta[:,3]
    for j, axis in enumerate("xyz"):
        trace[key+"_"+axis+"_error_mm"] = xyz[:,j]
    result = dict(xyz8_axis_mm=float(abs(err[:,:8,:3][valid]).mean()),
                  xyz_axis_mm=float(abs(xyz).mean()), distance_mm=float(dist.mean()),
                  distance_p95_mm=float(np.percentile(dist,95)), width_mm=float(abs(delta[:,3]).mean()),
                  approach_x_mm=float(abs(xyz[:ticks["back_contact"],0]).mean()),
                  contact_distance_mm=float(dist[push-1]),
                  push_y_mm=float(abs(xyz[push:clear,1]).mean()),
                  endpoint_y_mm=float(abs(xyz[clear-1,1])),
                  signed_endpoint_y_mm=float(xyz[clear-1,1]),
                  transition_y_mm=float(abs(xyz[clear-15:clear+15,1]).mean()),
                  clear_y_mm=float(abs(xyz[clear:ticks["grasp_above"],1]).mean()),
                  grasp_distance_mm=float(dist[cl]), p5_distance_mm=float(dist[-1]),
                  **timing(trace[key+"_width_mm"],op,cl))
    stage_result = {stage:dict(n=int((phase==k).sum()), distance_mm=float(dist[phase==k].mean()),
                               xyz_axis_mm=float(abs(xyz[phase==k]).mean()))
                    for k,stage in enumerate(PHASES)}
    return result, stage_result


@torch.inference_mode()
def replay(ep, row, base, model, stats):
    count = len(ep["action"])
    uv = normalized_goal_center(row["goal_xyxy"],row["source_size"])
    chunks = []
    for i in range(0,count,96):
        sl = slice(i,i+96)
        qpos = torch.from_numpy(ep["qpos"][sl]).cuda()[:,None]
        batch = dict(qpos=qpos,goal_uv=torch.from_numpy(uv).cuda().expand(len(qpos),-1))
        for c in CAMERAS:
            batch[c] = torch.from_numpy(ep[c][sl]).cuda().permute(0,3,1,2)[:,None].float()/255
        q,images = act_inputs(batch,stats)
        corrected,_,_,info = model.outputs(q,images)
        raw = info["raw"]
        if i == 0:
            torch.testing.assert_close(base(q[:,:7],images),raw)
            torch.testing.assert_close(model(q,images),corrected)
        mask = info["mask"]
        if (not torch.isfinite(corrected).all() or mask[...,2:].any()
                or not torch.equal(raw[~mask],corrected[~mask])):
            raise ValueError("Unexpected correction outside the pick X/Y routes")
        chunks.append([(a*stats["action_std"]+stats["action_mean"]).cpu().numpy() for a in (raw,corrected)]
                      + [info["phase"].cpu().numpy(),mask.cpu().numpy()])
    p0, p1, pred_phase, mask = (np.concatenate(v) for v in zip(*chunks))
    truth = phases(ep["stage"])
    phase = truth[:,0]
    xy = tcp_poses(ep["action"][:,:6])[0]*1000.
    trace = dict(tick=np.arange(count), expert_phase=np.array(PHASES)[phase],
                 predicted_phase=np.array(PHASES)[pred_phase[:,0]], x_on=mask[:,0,0].astype(int),
                 y_on=mask[:,0,1].astype(int),expert_y_mm=xy[:,1],expert_width_mm=ep["action"][:,6]*1000.)
    active = np.isin(phase,[PHASES.index(s) for s in SELECTED])
    quality = dict(frames=count, phase_correct=int((phase==pred_phase[:,0]).sum()),
                   y_eligible=int(active.sum()), y_active=int((active & mask[:,0,1]).sum()),
                   y_outside=int((~active & mask[:,0,1]).sum()),
                   x_outside=int(((phase!=PHASES.index("back_above")) & mask[:,0,0]).sum()))
    result = dict(trial=row["trial"], gates=quality, by_stage={})
    for key,p in (("act",p0),("v8c",p1)):
        result[key], result["by_stage"][key] = score(p,ep,phase,row["stage_ticks"],trace,key)
    return result,trace


def evaluate(root):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows,ids,val,digest = manifest(root)
    paths = [root/"act/best.pt",root/"v8c/final.pt"]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    (base,stats0,m0),(model,stats,m1) = [load_checkpoint(p) for p in paths]
    for ck in (m0,m1):
        if (ck["audit_sha256"] != digest or ck["train_trials"] != ids or ck["validation_trials"] != val
                or ck["action_representation"] != "relative_tcp"):
            raise ValueError("Different data or representation")
    if (hashes[0] != m1["protocol"]["parent_sha256"] or not model.tcp_y_error
            or not all(torch.equal(v,stats[k]) for k,v in stats0.items())
            or not all(torch.equal(v,m0["weights"][k]) for k,v in model.act.cpu().state_dict().items())):
        raise ValueError("V8-C parent mismatch")
    model.cuda()
    out = root/"evaluation"
    out.mkdir(exist_ok=True)
    results = []
    for row in rows:
        if row["trial"] not in val:
            continue
        ep = read_pick(root,row)
        r,trace = replay(ep,row,base,model,stats)
        with (out/f"trial_{r['trial']:02d}.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(trace)
            w.writerows(zip(*trace.values()))
        print(r["trial"],r["act"],r["v8c"],r["gates"],flush=True)
        results.append(r)
    sums = {k:sum(r["gates"][k] for r in results) for k in results[0]["gates"]}
    summary = dict(validation=val, audit_sha256=digest, act_sha256=hashes[0], v8c_sha256=hashes[1],
                   act_step=m0["step"], gates=sums, phase_accuracy=sums["phase_correct"]/sums["frames"],
                   weighting="equal episode weight; signed errors averaged over up to 50 plans before absolute value")
    for key in ("act","v8c"):
        summary[key] = {k:float(np.mean([r[key][k] for r in results]))
                        if all(r[key][k] is not None for r in results) else None for k in results[0][key]}
    for name,obj in (("trials",results),("summary",summary)):
        (out/f"{name}.json").write_text(json.dumps(obj,indent=2,allow_nan=False))
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    evaluate(parser.parse_args().run)
