"""Compare V8-A and V8-C on identical observations, with no motion or online feedback."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import torch

from compare_relative_goal import live_rgb
from ensemble_reset import reset_ensemble
from evaluate_continuous_y import metrics, summarize, read_json
from joint_goal_act import marker_features
from placement_inference_worker import load_model
from relative_tcp import tcp_poses
from replay_template_act import TRACES, VALIDATION
from tcp_y_error import error_feature, remaining_mm
from train_placement import CAMERAS, act_inputs, normalized_goal_center
from train_tcp_y_error import SOURCE, PARENT, audit_rows
from train_visual_action import V5
from train_visual_phase import load_data
from visual_phase import act_with_maps

LATEST = ('20261216_104503_act-relative_a716538e',444,920,1094,1354)


def image(blob):
    return live_rgb(cv2.imdecode(np.frombuffer(blob, np.uint8), 1))


def replay_frames(model, stats, folder, uv):
    uri=(folder/'act_trace.sqlite3').as_uri()+'?mode=ro&immutable=1'
    parts=[]
    with closing(sqlite3.connect(uri, uri=True)) as db:
        cursor=db.execute('select tick,qpos_f32,d455_png,d435_png,chunk_f32 from ticks order by tick')
        while True:
            rows=cursor.fetchmany(1)
            if not rows:
                break
            states=np.stack([np.frombuffer(r[1],'<f4') for r in rows])
            batch={'qpos':torch.from_numpy(states).cuda()[:,None],
                   'goal_uv':torch.tensor(uv,device='cuda').expand(len(rows),-1)}
            for j,camera in enumerate(CAMERAS):
                imgs=np.stack([image(r[j+2]) for r in rows])
                batch[camera]=torch.from_numpy(imgs).cuda().permute(0,3,1,2)[:,None].float()/255
            q8,images=act_inputs(batch,stats)
            q=q8[:,:7].contiguous()
            raw,visual=act_with_maps(model.act,q,images,model.phase_head.cameras)
            if not parts or rows[0][0] in (1088,1344,1600):
                pred=model(q8,images)
                same=model.decode(q,raw,marker_features(images[:,0]),visual=visual,y_error=q8[:,7])[0]
                torch.testing.assert_close(pred,same)
                assert torch.equal(model(q8,images,enabled_goals=[]),raw)
            recorded=np.stack([np.frombuffer(r[4],'<f4').reshape(50,7)[:,1] for r in rows])
            parts.append(dict(q=q,raw=raw,marker=marker_features(images[:,0]),visual=visual,
                              stored=torch.from_numpy(recorded).cuda(),condition=q8[:,7]))
    return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}


@torch.inference_mode()
def evaluate(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cv2.setNumThreads(1)
    protocol=read_json(out/'protocol.json')
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest()==protocol['parent_sha256']
    weights=out/'C/final.pt'
    a,stats_a=load_model('act-relative',PARENT)
    c,stats=load_model('act-relative',weights)
    assert c.tcp_y_error and not a.tcp_y_error
    assert all(torch.equal(t,stats[k]) for k,t in stats_a.items())
    frozen=a.state_dict()
    assert all(torch.equal(t,frozen[k]) for k,t in c.state_dict().items() if not k.startswith('visual_action.'))
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    rows=audit_rows(ck)
    coef=stats['push_end_y_coef_mm']
    trials,traces,checks={},{},dict(sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),frozen_verified=True)
    recordings=dict(TRACES,latest=LATEST)
    for sample in [*protocol['validation_trials'],*recordings]:
        demo=isinstance(sample,int)
        if demo:
            data=load_data(V5/'cache',[sample])
            uv=normalized_goal_center(rows[sample]['goal_xyxy'],rows[sample]['source_size'])
            kwargs=dict(truth=data['phase'].cpu().numpy(),expert=data['expert'][...,1].cpu().numpy()*1000)
        else:
            events=recordings[sample]
            folder=VALIDATION/events[0]
            meta=read_json(folder/'result.json')
            uv=normalized_goal_center(meta['goal_xyxy_px'],(640,480))
            kwargs=dict(events=events)
            if sample=='latest':
                assert Path(meta['checkpoint'])==PARENT
                data=replay_frames(c,stats,folder,uv)
                assert len(data['q'])==meta['act_trace']['ticks_saved']
            else:
                cache=torch.load(V5/f'cache/{sample}.pt',map_location='cpu',weights_only=True)
                assert cache['trace']==events[0] and cache['parent_sha256']==ck['v3b_sha256']
                data={k:v.cuda() for k,v in cache['data'].items()}
        q,raw,marker=[data[k] for k in ('q','raw','marker')]
        maps=data['visual'][:,:1]
        state=q*stats['qpos_std']+stats['qpos_mean']
        anchor=tcp_poses(state[:,:6].cpu().numpy())[0][:,1]*1000
        dy=remaining_mm(state,torch.tensor(uv,device='cuda').expand(len(q),-1),coef)
        cond=error_feature(dy)
        if 'condition' in data:
            torch.testing.assert_close(cond,data['condition'],atol=1e-4,rtol=0)
            cond=data['condition']
        if sample=='latest':
            anchor=np.loadtxt(folder/'actions.csv',delimiter=',',skiprows=1)[:,1:7]
            anchor=tcp_poses(anchor)[0][:,1]*1000
        table=dict(tick=np.arange(len(q)),feedback_mm=anchor,remaining_mm=dy.cpu().numpy())
        other=[0,2,3,4,5,6]
        for seed in protocol['seeds']:
            for name,model,source in [('A',a,SOURCE),('C',c,out/'C')]:
                key=f'{name}_{seed}'
                model.visual_action.load_state_dict(torch.load(source/f'head_{seed}.pt',weights_only=True,map_location='cpu'))
                batch_size=1 if sample=='latest' and seed==42 else 256
                parts=[model.decode(q[s],raw[s],marker[s],visual=maps[s],y_error=cond[s] if name=='C' else None)
                       for s in (slice(i,i+batch_size) for i in range(0,len(q),batch_size))]
                pred=torch.cat([p[0] for p in parts])
                mask=torch.cat([p[3]['mask'] for p in parts])
                assert torch.isfinite(pred).all() and torch.equal(pred[~mask],raw[~mask])
                if name=='A':
                    reference,gate=pred[...,other],mask.clone()
                else:
                    assert torch.equal(pred[...,other],reference) and torch.equal(mask,gate)
                y=(pred[...,1]*stats['action_std'][1]+stats['action_mean'][1]).cpu().numpy()*1000
                active=mask[...,1].cpu().numpy()
                result,delta=metrics(y,anchor,active,**kwargs)
                if demo:
                    end=result['start']-1
                    result['endpoint_signed_mm']=float(reset_ensemble(y-kwargs['expert'])[end])
                else:
                    _,_,begin,start,peak=events
                    at=int(np.argmin(abs(dy[begin:peak].cpu().numpy())))+begin
                    result.update(target_tick=at,first_at_target_mm=float(y[at,0]),ensemble_at_target_mm=float(delta[at]),
                                  first_30_mean_mm=float(y[at:at+30,0].mean()),first_30_forward=int((y[at:at+30,0]>0).sum()),
                                  ensemble_30_mean_mm=float(delta[at:at+30].mean()))
                    if sample=='latest' and key=='A_42':
                        diff=np.abs(y-data['stored'].cpu().numpy()*1000)
                        checks.update(latest_recomputed_mae_mm=float(diff.mean()),latest_max_mm=float(diff.max()),
                                      latest_peak_error_tick=int(diff.max(1).argmax()),
                                      latest_near_max_mm=float(diff[start:peak].max()))
                (trials if demo else traces).setdefault(key,{})[sample]=result
                table[key]=delta
                table[key+'_first']=y[:,0]
                table['active']=active[:,0].astype(int)
        np.savetxt(out/f'{sample}.csv',np.column_stack(list(table.values())),delimiter=',',
                   header=','.join(table),comments='',fmt='%.8g')
        print('scored',sample,flush=True)
    summary=summarize(trials)
    original=read_json(SOURCE.parent/'summary.json')
    for k,v in summary.items():
        v['endpoint_mae_mm']=float(np.mean([abs(r['endpoint_signed_mm']) for r in trials[k].values()]))
        if k.startswith('A_'):
            assert abs(v['push_mm']-original[k]['push_mm'])<1e-4
        print(k,[round(v[l+'_mm'],3) for l in ('push','boundary','clear','endpoint_mae')],v['delay'],
              traces[k]['latest']['first_forward'],traces[k]['latest']['forward_near'])
    for name,result in [('trials',trials),('summary',summary),('replay',traces),('checks',checks)]:
        (out/f'{name}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    evaluate(parser.parse_args().run)
