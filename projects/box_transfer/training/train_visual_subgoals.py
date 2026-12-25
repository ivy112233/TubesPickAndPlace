"""Multi-ACT V4. Fine-tune three verified V2 ACTs with causal geometry and visual errors."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn

from train_placement import (read_trial, transition_points, make_batch, act_inputs,
                             evaluate, load_checkpoint)
from train_multistage import BASE, V2_RUN, V2_STAGES, stage_path, stage_episode
from train_subgoal_transition import read_data
from tube_box_transfer.policy.multistage import EventFSM, push_progress
from visual_subgoals import CHANNELS, OUT, STAGES, features, fit_mapping


class ExtendedState(nn.Module):
    """Zero additional contribution at initialization, including the existing push inputs."""
    def __init__(self, base, channels):
        super().__init__()
        self.base = base
        self.width = channels
        self.visual = nn.Linear(channels, 512, bias=False)
        nn.init.zeros_(self.visual.weight)

    def forward(self, x):
        return self.base(x[..., :-self.width]) + self.visual(x[..., -self.width:])


def add_visual_inputs(policy, channels):
    for key in ('encoder_joint_proj','input_proj_robot_state'):
        old = getattr(policy.model,key)
        setattr(policy.model,key,ExtendedState(old,channels).to(next(old.parameters()).device))
    return policy


def train_one(run, stage, data, cfg):
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    src = stage_path(V2_RUN,stage,True)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != cfg['parents'][stage]:
        raise ValueError('Wrong initialization')
    base, stats, meta = load_checkpoint(src)
    if any(meta[k]!=cfg[k] for k in ['train_trials','validation_trials','audit_sha256']):
        raise ValueError('Incompatible ACT split')
    policy = add_visual_inputs(base,len(CHANNELS))
    stats['visual_scale'] = torch.ones(len(CHANNELS),device='cuda')
    adapter = [p for k,p in policy.named_parameters() if '.visual.weight' in k]
    assert len(adapter)==2
    other = [p for p in policy.parameters() if p.requires_grad and all(p is not a for a in adapter)]
    opt = torch.optim.AdamW([dict(params=other, lr=cfg['base_lr']),
                             dict(params=adapter, lr=cfg['input_lr'])], weight_decay=.0001)
    steps, size = cfg['steps'], cfg['batch_size']
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    refine = bool(cfg.get('first_jaw_loss')) and stage=='carry'
    dest = run/('carry_event' if refine else stage)/'act'
    dest.mkdir(parents=True)
    best = float('inf')
    train_ids = cfg['train_trials']
    losses = []
    start = time.monotonic()
    with (dest/'metrics.jsonl').open('x') as log:
        for step in range(1,steps+1):
            policy.train()
            if stage=='reposition':
                points = [(i,rng.integers(len(data[i]['action']))) for i in rng.choice(train_ids,size)]
            else:
                points = transition_points(rng,data,train_ids,size)
            b = make_batch(data,points,'act')
            a = (b['action']-stats['action_mean'])/stats['action_std']
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                inputs = act_inputs(b,stats)
                loss = policy(*inputs,a,b['pad'])['loss']
                if stage!='reposition':
                    axis = 6 if stage=='carry' else 1
                    prior = policy(*inputs)[:,:8,axis].float()
                    valid = ~b['pad'][:,:8]
                    aux = nn.functional.smooth_l1_loss(prior,a[:,:8,axis],reduction='none')
                    loss = loss+.25*(aux*valid).sum()/valid.sum()
                    if refine:
                        # Current jaw request has its own supervision, without waiting
                        # for the image to show a gripper that has already opened.
                        jaw = prior[:,0]*stats['action_std'][6]+stats['action_mean'][6]
                        target = (b['action'][:,0,6]>=.070).float()
                        loss = loss + cfg['first_jaw_loss']*nn.functional.binary_cross_entropy_with_logits(
                            (jaw-.070)/.005, target)
            loss.backward()
            opt.step()
            schedule.step()
            losses.append(loss.detach())
            if step%100 and step%250 and step!=steps:
                continue
            avg = float(torch.stack(losses).mean())
            losses.clear()
            if not np.isfinite(avg):
                raise ValueError('Nonfinite loss')
            record = dict(step=step,loss=avg,seconds=round(time.monotonic()-start,1))
            if step%250==0 or step==steps:
                metrics = evaluate('act',policy.eval(),stats,data,cfg['validation_trials'],size)
                record.update(metrics)
                score = metrics.get('selection_score',metrics['normalized_mae'])
                if score < best:
                    best = score
                    save = dict(meta,config=dict(meta['config'],visual_subgoals=len(CHANNELS)),
                                weights=policy.state_dict(),stats=stats,step=step,training_steps=steps,
                                batch_size=size,validation=metrics,initialization=digest,seed=cfg['seed'],
                                stage_spec=dict(experiment=cfg['name'],stage=stage,channels=CHANNELS,
                                                mapping=cfg['mapping'],reference=cfg['reference'],
                                                segments_sha256=cfg['segments_sha256']))
                    torch.save(save,dest/'tmp.pt')
                    (dest/'tmp.pt').replace(dest/'best.pt')
            print(stage,record,flush=True)
            print(json.dumps(record),file=log,flush=True)
    reloaded, stats, saved = load_checkpoint(dest/'best.pt')
    check = evaluate('act',reloaded,stats,data,cfg['validation_trials'],size)
    np.testing.assert_allclose(check['normalized_mae'], saved['validation']['normalized_mae'], rtol=.002)
    check.update(step=saved['step'],sha256=hashlib.sha256((dest/'best.pt').read_bytes()).hexdigest(),
                 input_norm=float(reloaded.model.input_proj_robot_state.visual.weight.norm().detach()))
    (dest/'verified.json').write_text(json.dumps(check,indent=2))
    print('Verified',stage,check,flush=True)


def main(run,steps):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    source,ref,episodes = read_data()
    mapping = fit_mapping(source['train_trials'])
    cfg = {k:source[k] for k in ('train_trials','validation_trials','audit_sha256','segments_sha256','frames')}
    cfg.update(name='多阶段任务学习 V4 · Visual Subgoal + Transition Transformer + Multi-ACT',
               mapping=mapping,reference=ref,steps=steps,batch_size=16,seed=42,channels=CHANNELS,
               base_lr=3e-6,input_lr=.0006,parents=json.loads((V2_RUN/'results.json').read_text())['checkpoint_sha256'],
               gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    path=run/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError('Refusing mixed protocols')
    path.write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    data = {k:{} for k in STAGES if not (run/k/'act/verified.json').exists()}
    for i,ep in episodes.items():
        r=ep['row']
        box=np.load(run/'observations'/f'{i}.npz')['box']
        episode=read_trial(BASE/'episodes'/r['hdf5'])
        for name in data:
            part=stage_episode(episode,r['phase_ticks'],name,V2_STAGES)
            sl=slice(*r['windows'][name])
            part['visual_subgoals']=features(name,ep['poses'],ep['quat'],box,ep['goal'],ref,mapping)[sl]
            if name=='push':
                y=ep['poses'][sl,1]
                part['push_progress']=push_progress(y,np.maximum.accumulate(y),EventFSM(ref,ep['goal']).end_y)
            data[name][i]=part
        if i%5==0:
            print('Loaded',i,flush=True)
    for stage in list(data):
        print('Training',stage,flush=True)
        train_one(run,stage,data.pop(stage),cfg)
        torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=OUT)
    parser.add_argument('--steps',type=int,default=1500)
    args=parser.parse_args()
    main(args.run,args.steps)
