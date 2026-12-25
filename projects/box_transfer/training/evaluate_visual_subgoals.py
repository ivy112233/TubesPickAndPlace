"""V4 held-out action and recorded real observation evaluation. No arm I/O."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import torch

from compare_relative_goal import live_rgb
from evaluate_multistage import average, predict_ticks, ensemble_xyz
from evaluate_multistage_v2 import release_audit, score_trial
from train_multistage import BASE, V2_RUN, PROJECT, stage_path
from train_placement import CAMERAS, read_trial, load_checkpoint
from train_subgoal_transition import read_data
from tube_box_transfer.motion.relative_tcp import tcp_poses
from tube_box_transfer.policy.multistage import EventFSM
from visual_subgoals import OUT, STAGES, CHANNELS, features, detect
from visual_transition_v4 import load_head, predict_scores


def load_v4(run,name,cfg):
    folder=cfg.get('carry_variant','carry') if name=='carry' else name
    path=run/folder/'act/best.pt'
    verified=json.loads((path.parent/'verified.json').read_text())
    if verified['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Unverified ACT')
    model,stats,ck=load_checkpoint(path)
    spec=ck['stage_spec']
    if (spec['stage']!=name or spec['channels']!=CHANNELS
            or ck['initialization']!=cfg['parents'][name]
            or any(spec[k]!=cfg[k] for k in ('mapping','reference','segments_sha256'))):
        raise ValueError('Mixed V4 checkpoints')
    return model,stats


def compare_history(run,cfg):
    models={'v2':load_checkpoint(stage_path(V2_RUN,'carry',True))[:2],
            'v4':load_v4(run,'carry',cfg)}
    if (run/'carry_event/act/verified.json').exists():
        models['v4_event']=load_v4(run,'carry',dict(cfg,carry_variant='carry_event'))
    head=load_head(run).cuda()
    results={}
    ref=cfg['reference']
    for d in sorted((PROJECT/'output/placement_validation').glob('20261215_*_act-relative_*')):
        if not (d/'act_outputs.csv').exists():
            continue
        meta=json.loads((d/'result.json').read_text())
        if meta['checkpoint']!=str(V2_RUN) or meta['multistage']['entries']!={'carry':0}:
            continue
        goal=np.reshape(meta['goal_xyxy_px'],(2,2)).mean(0)
        x=EventFSM(ref,goal).x
        states,visual,global_view,wrist=[],[],[],[]
        with closing(sqlite3.connect((d/'act_trace.sqlite3').as_uri()+'?mode=ro',uri=True)) as conn:
            for t,q,g,w in conn.execute('select tick,qpos_f32,d455_png,d435_png from ticks order by tick'):
                assert t==len(states)
                states.append(np.frombuffer(q,dtype='<f4'))
                im=cv2.imdecode(np.frombuffer(g,np.uint8),1)
                global_view.append(live_rgb(im))
                wrist.append(live_rgb(cv2.imdecode(np.frombuffer(w,np.uint8),1)))
                # Stored red-box trials have a synthetic green rectangle. Mask its
                # exact pixels for detection only. Occluded source pixels are unavailable.
                im[np.all(im==[0,255,0],axis=2)]=0
                visual.append(detect(im))
        q=np.stack(states)
        xyz,quat=tcp_poses(q[:,:6])
        pose=np.column_stack((xyz,q[:,6]))*1000
        box=np.array(visual,dtype='f')
        p=predict_scores(head,pose,quat,box,goal,cfg)[:,0]
        info=results[d.name]=dict(ticks=len(q),max_handoff_score=float(p.max()),
                                  detected=int(box[:,3].sum()),reference_x_mm=float(x))
        ep=dict(qpos=q,action=np.zeros_like(q))
        ep.update({CAMERAS[0]:np.stack(global_view),CAMERAS[1]:np.stack(wrist)})
        cache=dict(feedback_mm=pose,goal_uv=goal,box=box,probability=p)
        for name,policy in models.items():
            if name!='v2':
                ep['visual_subgoals']=features('carry',pose,quat,box,goal,ref,cfg['mapping'])
            pred=predict_ticks(policy,ep,np.arange(len(q)))
            cache[name]=pred
            targets=ensemble_xyz(pose[:,None,:3]+pred[:,:,:3]*1000)
            stats=release_audit(ref,xyz,pred)
            stats.update(min_planned_x_mm=float(np.min(pose[:,None,0]+1000*pred[:,:,0])),
                         min_ensemble_x_mm=float(targets[:,0].min()))
            for t in (100,200,241,340,433,500,546):
                if t<len(pose):
                    stats[str(t)]=dict(x_mm=float(pose[t,0]),x_target_mm=float(targets[t,0]),
                                      dx49_mm=float(1000*pred[t,49,0]),
                                      jaw0_mm=float(1000*pred[t,0,6]))
            info[name]=stats
        np.savez_compressed(run/(d.name+'.npz'),**cache)
        print(d.name,info,flush=True)
    (run/'real_replay.json').write_text(json.dumps(results,indent=2,allow_nan=False))


def evaluate(run,cfg):
    source,ref,data=read_data()
    if ref!=cfg['reference'] or cfg['segments_sha256']!=source['segments_sha256']:
        raise ValueError('Changed reference or data')
    policies={name:load_v4(run,name,cfg) for name in STAGES}
    detail,events=[],{}
    selected=cfg.get('carry_variant','carry')
    other='carry' if selected=='carry_event' else 'carry_event'
    extra=load_v4(run,'carry',dict(cfg,carry_variant=other)) if (run/other/'act/verified.json').exists() else None
    comparison={}
    for i in cfg['validation_trials']:
        ep=data[i]
        r=ep['row']
        route=np.load(run/f'route_{i}.npz')['route']
        assert route[-1]=='done'
        box=np.load(run/'observations'/f'{i}.npz')['box']
        inputs={s:features(s,ep['poses'],ep['quat'],box,ep['goal'],ref,cfg['mapping']) for s in STAGES}
        episode=read_trial(BASE/'episodes'/r['hdf5'])
        trial,events[i]=score_trial(r,route,episode,policies,ref,visual_inputs=inputs)
        if extra is not None:
            episode['visual_subgoals']=inputs['carry']
            start,stop=r['windows']['carry']
            pred=predict_ticks(extra,episode,np.arange(start,stop))
            xyz=ep['poses'][:,:3]/1000
            comparison[i]=release_audit(ref,xyz,pred)
        detail.extend(trial)
        print(i,events[i]['release'],events[i]['push_y_mae_mm'],flush=True)
    summary={k:average([r for r in detail if r['stage']==k]) for k in STAGES}
    def compare(records):
        return {k:float(np.mean([r[k] for r in records.values()]))
                for k in ('release_x_mae_mm','push_y_mae_mm','routed_xyz_mae_mm')}
    old=json.loads((V2_RUN/'results.json').read_text())
    report=dict(carry_variant=selected,other_release=comparison,summary=summary,per_trial=detail,
                events=events,v2=compare(old['events']),v4=compare(events))
    (run/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['v2'],report['v4'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=OUT)
    parser.add_argument('--only',choices=['history','validation'])
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cfg=json.loads((args.run/'protocol.json').read_text())
    if args.only!='validation':
        compare_history(args.run,cfg)
    if args.only!='history':
        candidates=[f for f in ('carry','carry_event') if (args.run/f/'act/verified.json').exists()]
        cfg['carry_variant']=min(candidates,key=lambda f:json.loads(
            (args.run/f/'act/verified.json').read_text())['selection_score'])
        evaluate(args.run,cfg)
