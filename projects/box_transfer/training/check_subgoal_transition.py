"""Counterfactual sensor inputs for the offline router. No simulated dynamics or arm I/O."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch

from train_multistage import BASE, V2_RUN
from train_subgoal_transition import OUT
from subgoal_transition import scores, TransitionHead
from tube_box_transfer.motion.relative_tcp import tcp_poses
from tube_box_transfer.policy.multistage import EventFSM


def check(out):
    cfg = json.loads((out/'protocol.json').read_text())
    model = TransitionHead().eval()
    model.load_state_dict(torch.load(out/'transition.pt', weights_only=True, map_location='cpu'))
    results = {}
    for row in json.loads((V2_RUN/'segments.json').read_text()):
        trial = row['trial']
        if trial not in cfg['validation_trials']:
            continue
        with h5py.File(BASE/'episodes'/row['hdf5']) as f:
            q = f['observations/qpos'][:]
            goal = f.attrs['goal_bbox_xyxy_px'].reshape(2,2).mean(0)
        machine = EventFSM(cfg['reference'], goal)
        pose = 1000*np.column_stack((tcp_poses(q[:,:6])[0], q[:,6]))
        a, b = [row['windows'][s][0] for s in ('reposition','push')]
        # Preserve real pose history but alter one signal, scoring only the relevant handoff.
        def probe(states, k, start):
            p = scores(model, states, machine.x)[start:, k]
            hits = np.flatnonzero(p >= .5)
            return dict(first_tick=int(hits[0]+start) if len(hits) else None, peak=float(p.max()))
        held = pose[:a+1].copy()
        held[:,3] = 52.5
        offset = pose[:a+1].copy()
        offset[:,0] += 35.
        no_close = pose[:b+1].copy()
        no_close[a:,3] = 89.5
        results[trial] = dict(still_held=probe(held,0,0), shifted_x=probe(offset,0,0),
                              still_open=probe(no_close,1,a))
    (out/'counterfactual.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    for key in ('still_held','shifted_x','still_open'):
        print(key,[v[key]['first_tick'] for v in results.values()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    torch.set_num_threads(2)
    check(parser.parse_args().out)
