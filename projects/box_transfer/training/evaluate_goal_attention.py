"""Matched experimental checks on expert data, counterfactual boxes and two recent traces."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ensemble_reset import reset_ensemble
from goal_attention import GoalAttentionACT
from phase_data import PHASES
from relative_tcp import tcp_poses
from replay_template_act import TRACES, VALIDATION
from train_goal_attention import episode, setup, state_with_goal, SITES, V5
from train_phase_transition import V3
from train_placement import load_checkpoint, normalized_goal_center


def candidates(out, act, ck, seeds):
    for key,site in SITES.items():
        model=GoalAttentionACT(act,site).cuda().eval()
        for seed in seeds:
            state=torch.load(out/key/f"delta_{seed}.pt",map_location="cpu",weights_only=True)
            model.load_state_dict({**ck["weights"],**state})
            yield f"{key}_{seed}",model


def output(model,q,maps,stats):
    q=q[:,:7] if model.goal is None else q
    pred=torch.cat([model.decode(q[i:i+128],maps[i:i+128]) for i in range(0,len(q),128)])
    assert torch.isfinite(pred).all()
    return ((pred*stats["action_std"]+stats["action_mean"])*1000).cpu().numpy()


def validation(model,stats,demos):
    rows={}
    for i,(q,maps,data) in demos.items():
        pred=output(model,q,maps,stats)
        err=pred-data["expert"].numpy()*1000
        truth=data["phase"][:,0].numpy()
        row={}
        for phase,axis in (("carry",0),("push",1),("clear",1)):
            select=truth==PHASES.index(phase)
            errors=abs(reset_ensemble(err[...,axis]))[select]
            row[phase]=float(errors.mean())
            row[phase+"_n"]=len(errors)
        idx=np.linspace(0,len(err)-8,32,dtype=int)
        row["xyz8"]=float(abs(err[idx,:8,:3]).mean())
        row["jaw8"]=float(abs(err[idx,:8,6]).mean())
        row["rot8_deg"]=float(np.rad2deg(abs(err[idx,:8,3:6]).mean()/1000))
        rows[i]=row
    summary={k:float(np.average([r[k] for r in rows.values()],
                                 weights=[r.get(k+"_n",1) for r in rows.values()]))
             for k in ("xyz8","jaw8","rot8_deg","carry","push","clear")}
    return dict(summary=summary,per_trial=rows)


def paired_swap(model,stats,saved):
    q=saved["q"].cuda()
    ticks=saved["ticks"]
    index={t:i for i,t in enumerate(ticks)}
    def run(image,uv):
        x=state_with_goal(q,saved["uv"][uv],stats)
        return output(model,x,saved["maps"][image].cuda(),stats)
    a,b=run("upper","upper"),run("lower","lower")
    if model.goal is None:
        numeric=np.zeros_like(a)
    elif saved["original"]=="upper":
        numeric=run("upper","lower")-a
    else:
        numeric=b-run("lower","upper")
    rows=[]
    for phase,t in saved["points"]:
        axis=1 if phase=="push" else 0
        ids=np.arange(max(t-49,0),t+1)
        origins=[index[j] for j in ids]
        def ensemble(chunk):
            return float(np.average(chunk[origins,t-ids,axis],weights=np.exp(-.01*np.arange(len(ids)))))
        # Identical measured anchors cancel in the lower-minus-upper difference.
        i=index[t]
        rows.append(dict(phase=phase,tick=t,step8=float(b[i,7,axis]-a[i,7,axis]),
                         step30=float(b[i,29,axis]-a[i,29,axis]),ensemble=ensemble(b-a),
                         numeric_only=ensemble(numeric)))
    return rows


def summarize_swaps(rows):
    ret={}
    for key in ("early","middle","late","push"):
        d=[r for r in rows if r["phase"]==key]
        sign=1 if key=="push" else -1
        ret[key]={k:float(np.median([r[k] for r in d])) for k in ("step8","step30","ensemble","numeric_only")}
        ret[key]["expected"]=sum(sign*r["ensemble"]>0 for r in d)
        ret[key]["n"]=len(d)
    return ret


def trace(model,stats,data,anchor,events):
    _,_,begin,start,peak=events
    dy=output(model,data["q"],data["visual"],stats)[...,1]
    delta=reset_ensemble(anchor[:,None]+dy)-anchor
    return dict(before_total=start-begin,before_forward=int((delta[begin:start]>0).sum()),
                before_mean=float(delta[begin:start].mean()),
                near_total=peak-start,near_forward=int((delta[start:peak]>0).sum()),
                near_first_forward=int((dy[start:peak,0]>0).sum()),near_mean=float(delta[start:peak].mean()),
                end_mean=float(delta[-100:].mean()))


@torch.inference_mode()
def evaluate(out):
    act,stats,ck,uv,digest=setup()
    p=json.loads((out/"protocol.json").read_text())
    assert p["parent_sha256"]==digest and p["validation_trials"]==ck["validation_trials"]
    demos={i:episode(i,uv,stats) for i in ck["validation_trials"]}
    saved={k:torch.load(out/f"swap_{k}.pt",map_location="cpu",weights_only=True) for k in ("red","green")}
    assert all(v["parent_sha256"]==digest for v in saved.values())
    traces={}
    for k,events in TRACES.items():
        meta=json.loads((VALIDATION/events[0]/"result.json").read_text())
        cache=torch.load(V5/f"cache/{k}.pt",map_location="cpu",weights_only=True)
        assert cache["trace"]==events[0]
        data=cache["data"]
        with np.load(V3/f"V3-B/recordings/{k}.npz") as f:
            state=f["state"]
        q=data["q"].cuda()
        np.testing.assert_allclose((q*stats["qpos_std"]+stats["qpos_mean"]).cpu().numpy(),state,atol=1e-6)
        goal=torch.tensor(normalized_goal_center(meta["goal_xyxy_px"],[640,480]))
        data=dict(q=state_with_goal(q,goal,stats),visual=data["visual"].cuda())
        traces[k]=(data,tcp_poses(state[:,:6])[0][:,1]*1000,events)
    results={}
    swap_rows=[]
    original=GoalAttentionACT(act,"control").eval()
    def score(name,model):
        val=validation(model,stats,demos)
        rows=[]
        for k,d in saved.items():
            pairs=paired_swap(model,stats,d)
            rows.extend([dict(source=k,model=name,**r) for r in pairs])
        swap_rows.extend(rows)
        swap={source:summarize_swaps([r for r in rows if r["source"]==source]) for source in saved}
        swap["both"]=summarize_swaps(rows)
        hist={k:trace(model,stats,*v) for k,v in traces.items()}
        results[name]=dict(validation=val,swap=swap,history=hist)
        print(name,*[round(val["summary"][k],4) for k in ("xyz8","carry","push","clear")],
              *[round(swap["both"][k]["ensemble"],4) for k in ("middle","push")],
              *[h["near_forward"] for h in hist.values()],flush=True)
    score("original",original)
    for name,policy in candidates(out,act,ck,p["seed_list"]):
        score(name,policy)
        key,seed=name.split("_")
        if int(seed)==p["seed_list"][0]:
            loaded,saved_stats,meta=load_checkpoint(out/key/"final.pt")
            assert meta["parent_sha256"]==digest and meta["config"]["goal_attention"]==SITES[key]
            assert all(torch.equal(stats[k],v) for k,v in saved_stats.items())
            assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in policy.state_dict().items())
            del loaded,meta
    with (out/"swaps.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(swap_rows[0]))
        writer.writeheader()
        writer.writerows(swap_rows)
    (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    evaluate(parser.parse_args().run)
