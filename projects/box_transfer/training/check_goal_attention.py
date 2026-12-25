"""Check exact input wiring, parent parity, and matched-vs-wrong goal on expert frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from check_visual_phase import samples
from ensemble_reset import reset_ensemble
from evaluate_goal_attention import candidates, output
from goal_attention import GoalAttentionACT
from phase_data import PHASES
from train_goal_attention import V5, setup, episode, state_with_goal
from train_placement import CAMERAS, load_checkpoint, predict


@torch.inference_mode()
def check(out):
    act,stats,ck,uv,digest=setup()
    protocol=json.loads((out/"protocol.json").read_text())
    assert digest==protocol["parent_sha256"]
    pairs=list(samples({k:stats[k] for k in ck["stats"]}))
    baseline=GoalAttentionACT(act,"control").eval()
    parity=0.
    for q,images in pairs:
        diff=(baseline(q,images)-act(q,images)).abs()
        parity=max(parity,float(diff.max()))
    assert parity<1e-4,parity
    checks=dict(parent_max_abs_normalized=parity,samples=len(pairs))
    for key in ("A","B"):
        model,s,_=load_checkpoint(out/key/"final.pt")
        q,images=pairs[7]
        centers=torch.stack([uv[1],uv[18]]).cuda()
        batch=dict(qpos=(q*stats["qpos_std"]+stats["qpos_mean"]).expand(2,7)[:,None],goal_uv=centers)
        for j,cam in enumerate(CAMERAS):
            batch[cam]=images[:,j].expand(2,-1,-1,-1)[:,None]
        observed={}
        def encoder(module,args):
            observed["src"]=args[0]
        def query(module,args,kwargs):
            observed["query"]=kwargs["query_pos"]
        transformer=model.model.transformer
        a=transformer.encoder.register_forward_pre_hook(encoder)
        b=transformer.decoder.layers[0].register_forward_pre_hook(query,with_kwargs=True)
        try:
            y=predict("act",model,batch,s)
        finally:
            a.remove()
            b.remove()
        src,queries=observed["src"],observed["query"]
        assert src.shape==(43 if key=="A" else 42,2,512)
        assert torch.equal(src[:42,0],src[:42,1])
        g=model.goal((centers-s["goal_uv_mean"])/s["goal_uv_std"])
        if key=="A":
            torch.testing.assert_close(src[-1],g)
            assert torch.equal(queries[:,0],queries[:,1])
        else:
            torch.testing.assert_close(queries,model.model.query_embed.weight[:,None]+g[None])
        assert y.shape==(2,50,7) and torch.isfinite(y).all() and not torch.equal(y[0],y[1])
        checks[key]=dict(sequence=len(src),queries=len(queries),routes_verified=True,
                         max_delta_xyz_mm=float(1000*(y[1,:,:3]-y[0,:,:3]).abs().max()))
    demos={i:episode(i,uv,stats) for i in ck["validation_trials"]}
    other={i:max(demos,key=lambda j:float((uv[j]-uv[i]).norm())) for i in demos}
    mismatched={}
    for name,model in candidates(out,act,ck,protocol["seed_list"]):
        if model.goal is None:
            continue
        details={}
        for i,(q,maps,data) in demos.items():
            wrong=state_with_goal(q[:,:7],uv[other[i]],stats)
            target=data["expert"].numpy()*1000
            phase=data["phase"][:,0].numpy()
            diff=[]
            for state in (q,wrong):
                error=output(model,state,maps,stats)-target
                diff.append([float(abs(reset_ensemble(error[...,axis]))[phase==PHASES.index(k)].mean())
                             for k,axis in [("carry",0),("push",1),("clear",1)]])
            details[i]=dict(alternative=other[i],correct_mm=diff[0],wrong_mm=diff[1],
                            benefit_mm=(np.array(diff[1])-diff[0]).tolist())
        mismatched[name]=details
        print(name,np.mean([r["benefit_mm"] for r in details.values()],axis=0))
    checks["order"]=["carry_x","push_y","clear_y"]
    checks["mismatch"]=mismatched
    (out/"checks.json").write_text(json.dumps(checks,indent=2,allow_nan=False))
    print(parity,checks["A"],checks["B"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    check(parser.parse_args().run)
