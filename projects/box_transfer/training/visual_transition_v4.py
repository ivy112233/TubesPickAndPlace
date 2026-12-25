"""Train the two visual handoff scores, independent of the V4 action optimizers."""
import json
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from subgoal_transition import histories, TransitionHead, LAGS, ReplayFSM
from train_subgoal_transition import read_data
from visual_subgoals import OUT, STAGES, CHANNELS, features
from evaluate_subgoal_transition import perturbations
from tube_box_transfer.policy.multistage import EventFSM


def network():
    model=TransitionHead()
    model.state=nn.Linear(8+len(CHANNELS),32)
    return model


def tokens(k,pose,quat,box,goal,cfg):
    ref=cfg['reference']
    base=histories(pose,EventFSM(ref,goal).x)
    # G1 completion is always judged against the desired post-release pose.
    visual=features(STAGES[k],pose,quat,box,goal,ref,cfg['mapping'])
    if k==0:
        target=np.r_[1.,goal] @ cfg['mapping']['g1_exit']
        visual[:,1:3]=np.arcsinh((target-box[:,:2])/6.)/2 * box[:,3:4]
    ix=np.maximum(0,np.arange(len(pose))[:,None]-LAGS)
    return np.concatenate((base,visual[ix]),axis=-1)


def examples(data,cfg,run,rng):
    parts,events,negatives=[],[],[]
    offset=0
    for i in cfg['train_trials']:
        ep=data[i]
        sensor=np.load(run/'observations'/f'{i}.npz')['box']
        a,b=[ep['row']['windows'][s][0] for s in STAGES[1:]]
        for k,(start,end) in enumerate(((0,a),(a,b))):
            for speed in (1.,.70,.87,1.13,1.35,1.50):
                ix=np.floor(np.arange(0,end+1,speed)).astype(int).clip(max=end)
                x=tokens(k,ep['poses'][ix],ep['quat'][ix],sensor[ix],ep['goal'],cfg)
                parts.append(x)
                events.append([offset+int(np.searchsorted(ix,start)),offset+len(ix)-1,k])
                offset+=len(ix)
            # Only training examples. Perturb the measured history, not the ACT targets.
            for kind in ('jaw','x','box','coupled','missing','vertical'):
                for sign in (-1,1):
                    sl=slice(end-120,end+1)
                    p=ep['poses'][sl].copy()
                    v=sensor[sl].copy()
                    shift=sign*rng.uniform(12,37)
                    if kind=='jaw':
                        p[:,3]=rng.uniform(51,56) if k==0 else rng.uniform(82,90)
                    if kind in ('x','coupled'):
                        p[:,0]+=shift
                    if kind in ('box','coupled'):
                        v[:,1]-=shift/1.52
                    if kind=='vertical':
                        v[:,0]+=shift/1.57
                    if kind=='missing':
                        v[:]=0
                    bad=tokens(k,p,ep['quat'][sl],v,ep['goal'],cfg)
                    negatives.append((k,bad[-25:]))
    x=np.concatenate(parts)
    bad=np.stack([v for _,v in negatives])
    s=np.array([k for k,_ in negatives])
    return [torch.as_tensor(v,device='cuda') for v in (x,np.array(events),bad,s)]


def train(run,cfg,data,steps):
    torch.manual_seed(42)
    x,events,bad,bad_stage=examples(data,cfg,run,np.random.default_rng(42))
    model=network().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    def draw(high,n):
        return torch.randint(high,(n,),device='cuda')
    for step in range(1,steps+1):
        start,end,stage=events[draw(len(events),112)].T
        idx=start+((end-start)*torch.rand(112,device='cuda')).long()
        idx=torch.minimum(idx,end-15)
        idx[:40]=end[:40]-draw(9,40)
        idx[40:80]=end[40:80]-15-draw(70,40)
        idx[80:96]=start[80:96]-stage[80:96]*draw(81,16)
        neg=draw(len(bad),40)
        batch=torch.cat((x[idx],bad[neg,draw(25,40)]))
        labels=torch.cat(((idx>=end-8).float(),torch.zeros(40,device='cuda')))
        stage=torch.cat((stage,bad_stage[neg]))
        # Holding a frame zeroes motion only. Never erase the observed geometry.
        n=len(LAGS)
        extra=draw(n+1,len(batch))[:,None]
        extra[::2]=0
        pos=torch.arange(n,device='cuda')[None]+extra
        batch=batch.gather(1,pos.clamp(max=n-1).unsqueeze(2).expand_as(batch))
        for start,stop in [(4,8),(13,15)]:
            batch[:,:,start:stop].masked_fill_((pos>=n).unsqueeze(-1),0.)
        loss=F.binary_cross_entropy_with_logits(model(batch,stage),labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step%250==0:
            print(step,float(loss.detach()),flush=True)
    torch.save(dict(weights=model.cpu().state_dict(),steps=steps,seed=42,channels=CHANNELS,
                    lags=LAGS,reference=cfg['reference'],mapping=cfg['mapping'],
                    segments_sha256=cfg['segments_sha256']),run/'transition.pt')


@torch.inference_mode()
def predict_scores(model,p,q,v,g,cfg):
    columns=[]
    for k in (0,1):
        h=torch.as_tensor(tokens(k,p,q,v,g,cfg),device=next(model.parameters()).device)
        values=torch.cat([model(b,torch.full((len(b),),k,device=h.device,dtype=torch.long))
                          for b in h.split(512)])
        columns.append(values.sigmoid().cpu().numpy())
    return np.column_stack(columns)


def load_head(run):
    model=network()
    ck=torch.load(run/'transition.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['weights'])
    return model.eval()


def evaluate(run,cfg,data):
    model=load_head(run).cuda()
    results={}
    for i in cfg['validation_trials']:
        ep=data[i]
        p,q,g=ep['poses'],ep['quat'],ep['goal']
        v=np.load(run/'observations'/f'{i}.npz')['box']
        a,b=[ep['row']['windows'][s][0] for s in STAGES[1:]]
        res=results[i]={}
        for key,ix in perturbations(ep):
            prob=predict_scores(model,p[ix],q[ix],v[ix],g,cfg)
            machine=ReplayFSM(cfg['reference'],g,prob)
            route=np.array([machine.step(t,p[j,:3],q[j],p[j,3]) for t,j in enumerate(ix)])
            res[key]=dict(entries=machine.entries,final=machine.stage,
                          offsets=[int(ix[machine.entries[s]])-r if s in machine.entries else None
                                   for s,r in zip(STAGES[1:],(a,b))])
            if key=='original':
                np.savez_compressed(run/f'route_{i}.npz',route=route,scores=prob)
        for key in ('never_open','never_close','x35','box_v23','box_u20','both','missing'):
            pp,vv=p.copy(),v.copy()
            if key=='never_open': pp[:,3]=52.5
            if key=='never_close': pp[a:,3]=89.5
            if key in ('x35','both'): pp[:,0]+=35
            if key in ('box_v23','both'): vv[:,1]-=23
            if key=='box_u20': vv[:,0]+=20
            if key=='missing': vv[:]=0
            prob=predict_scores(model,pp,q,vv,g,cfg)
            res[key]=[float(prob[:a+1,0].max()),float(prob[a:b+1,1].max())]
        print(i,res,flush=True)
    (run/'handoffs.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=OUT)
    parser.add_argument('--steps',type=int,default=2000)
    args=parser.parse_args()
    cfg=json.loads((args.run/'protocol.json').read_text())
    source,ref,data=read_data()
    assert ref==cfg['reference'] and source['segments_sha256']==cfg['segments_sha256']
    if not (args.run/'transition.pt').exists():
        train(args.run,cfg,data,args.steps)
    evaluate(args.run,cfg,data)
