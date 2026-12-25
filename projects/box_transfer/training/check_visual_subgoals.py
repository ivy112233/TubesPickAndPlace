"""V4 input audit and additional checks using held-out measured states, no ACT supervision."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

from train_subgoal_transition import read_data
from visual_subgoals import OUT, STAGES, fit_mapping
from visual_transition_v4 import load_head, predict_scores


def main():
    cfg=json.loads((OUT/'protocol.json').read_text())
    src,ref,data=read_data()
    assert ref==cfg['reference'] and src['segments_sha256']==cfg['segments_sha256']
    assert cfg['mapping']==fit_mapping(cfg['train_trials'])
    ck=torch.load(OUT/'transition.pt',map_location='cpu',weights_only=True)
    assert all(ck[k]==cfg[k] for k in ('mapping','reference','channels','segments_sha256'))
    model=load_head(OUT).cuda()
    report=dict(transition_sha256=hashlib.sha256((OUT/'transition.pt').read_bytes()).hexdigest())
    detected={k:[0,0] for k in STAGES}
    report['visibility']=detected
    probes=report['pause_tests']={}
    keypoints=[]
    for i, ep in data.items():
        obs=np.load(OUT/'observations'/f'{i}.npz')
        v=obs['box']
        p,q,g=ep['poses'],ep['quat'],ep['goal']
        assert len(v)==len(p) and np.all(np.diff(obs['frame'])>=0)
        events=ep['row']['phase_ticks']
        keypoints.append(v[[events[k] for k in ('open','close_command','push','clear')],3])
        for name,(a,b) in ep['row']['windows'].items():
            detected[name][0]+=int(v[a:b,3].sum())
            detected[name][1]+=b-a
        if i in cfg['train_trials']:
            continue
        prob=predict_scores(model,p,q,v,g,cfg)
        saved=np.load(OUT/f'route_{i}.npz')['scores']
        np.testing.assert_allclose(prob,saved,atol=1e-5)
        trials=probes[i]={}
        for k,next_stage in enumerate(STAGES[1:]):
            end=ep['row']['windows'][next_stage][0]
            checks=trials[next_stage]={}
            for distance in (120,80,55,35):
                # A stationary 3 s interval ending with the same uncompleted pose.
                point=end-distance
                ix=np.r_[np.arange(point-45,point),np.repeat(point,90)]
                score=predict_scores(model,p[ix],q[ix],v[ix],g,cfg)
                checks[distance]=float(score[-90:,k].max())
    report['keypoint_detections']=np.sum(keypoints,axis=0).tolist()
    outcomes=[value for trial in probes.values() for checks in trial.values() for value in checks.values()]
    report.update(pauses=len(outcomes),premature=sum(v>=.5 for v in outcomes))
    print(detected,report['keypoint_detections'],len(outcomes),report['premature'])
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
