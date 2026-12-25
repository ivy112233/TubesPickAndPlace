"""Compare the learned handoffs and V2 on identical expert feedback, never hardware."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_multistage_v2 import score_trial
from evaluate_multistage import load_stage
from subgoal_transition import ReplayFSM, TransitionHead, scores, STAGES, LAGS
from train_multistage import BASE, V2_RUN, PROJECT, stage_path
from train_placement import read_trial
from train_subgoal_transition import OUT, read_data
from tube_box_transfer.policy.multistage import EventFSM


def replay(ep, ref, model=None, indices=None):
    if indices is None:
        indices = np.arange(len(ep['poses']))
    poses = ep['poses'][indices]
    if model is None:
        machine = EventFSM(ref, ep['goal'])
    else:
        machine = ReplayFSM(ref, ep['goal'], scores(model, poses, ep['x']))
    route = np.array([machine.step(t, p[:3], ep['quat'][i], p[3])
                      for t, (i, p) in enumerate(zip(indices, poses))])
    info = dict(entries=machine.entries, final=machine.stage, reason=machine.reason)
    for stage in STAGES[1:]:
        t = machine.entries.get(stage)
        a = ep['row']['windows'][stage][0]
        if t is None:
            info[stage] = None
            continue
        info[stage] = dict(source_tick=int(indices[t]), offset=int(indices[t])-a,
                           distance_mm=float(np.linalg.norm(poses[t,:3]-ep['poses'][a,:3])),
                           jaw_mm=float(poses[t,3]))
    return route, info


def perturbations(ep):
    n = len(ep['poses'])
    yield 'original', np.arange(n)
    for speed in (.8, 1.2):
        yield str(speed), np.floor(np.arange(0, n, speed)).astype(int).clip(max=n-1)
    # Pause mid-approach, before each subgoal. Neither input includes elapsed time.
    reps = np.ones(n, dtype=int)
    for stage in STAGES[1:]:
        reps[ep['row']['windows'][stage][0]-45] += 60
    yield 'pause', np.repeat(np.arange(n), reps)


def real_traces(model, ref):
    results = {}
    for run in sorted((PROJECT/'output/placement_validation').glob('20261215_*_act-relative_*')):
        csv_path = run/'act_outputs.csv'
        if not csv_path.exists():
            continue
        result = json.loads((run/'result.json').read_text())
        if result['checkpoint'] != str(V2_RUN) or result['multistage']['entries'] != {'carry': 0}:
            continue
        with csv_path.open() as f:
            poses = np.array([[float(r['feedback_'+axis+'_mm']) for axis in ('x','y','z','jaw')]
                              for r in csv.DictReader(f)])
        goal = np.reshape(result['goal_xyxy_px'], (2,2)).mean(0)
        p = scores(model, poses, EventFSM(ref, goal).x)[:,0]
        results[run.name] = dict(ticks=len(p), max_score=float(p.max()), false_switch=bool((p>=.5).any()))
    return results


def evaluate(out, actions):
    torch.set_num_threads(2)
    source, ref, data = read_data()
    cfg = json.loads((out/'protocol.json').read_text())
    if (any(cfg[k] != source[k] for k in ('train_trials','validation_trials','segments_sha256','audit_sha256'))
            or ref != cfg['reference'] or list(LAGS) != cfg['lags']):
        raise ValueError("Incompatible data or feature specification")
    model = TransitionHead().eval()
    model.load_state_dict(torch.load(out/'transition.pt', map_location='cpu', weights_only=True))
    if torch.cuda.is_available():
        model.cuda()
    report = {'validation':{}, 'real':real_traces(model,ref)}
    print('Interrupted traces', report['real'], flush=True)
    routes = {}
    for i in cfg['validation_trials']:
        ep = data[i]
        trials = report['validation'][i] = {}
        for k, indices in perturbations(ep):
            trials[k] = {}
            for name, policy in [('fsm', None), ('transition', model)]:
                route, info = replay(ep, ref, policy, indices)
                trials[k][name] = info
                if k == 'original':
                    routes[i,name] = route
    for condition in trials:
        for name in ('fsm','transition'):
            entries = [v[condition][name] for v in report['validation'].values()]
            print(condition, name, 'withdrawal', sum(v['final']=='done' for v in entries),
                  [[v[k] and v[k]['offset'] for v in entries] for k in STAGES[1:]], flush=True)
    (out/'handoffs.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    if not actions:
        return
    # Frozen ACT inference over each contiguous routed segment. score_trial resets
    # temporal aggregation per segment and reports the unblended XYZ target MAE.
    paths = {k: stage_path(V2_RUN,k,True) for k in STAGES}
    digests = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    if digests != json.loads((V2_RUN/'results.json').read_text())['checkpoint_sha256']:
        raise ValueError("Unverified ACT weights")
    policies = {k:load_stage(path,k,source,True) for k,path in paths.items()}
    results = {}
    for i in cfg['validation_trials']:
        r = data[i]['row']
        episode = read_trial(BASE/'episodes'/r['hdf5'])
        results[i] = {}
        for name in ('fsm','transition'):
            route = routes[i,name]
            if route[-1] != 'done':
                results[i][name] = None
                continue
            _, events = score_trial(r,route,episode,policies,ref)
            results[i][name] = dict(xyz_mae_mm=events['routed_xyz_mae_mm'],handoff=events['handoff'])
            print(i,name,events['routed_xyz_mae_mm'],flush=True)
    (out/'act_replay.json').write_text(json.dumps(dict(hashes=digests,trials=results),indent=2,allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--actions', action='store_true')
    args = parser.parse_args()
    evaluate(args.out,args.actions)
