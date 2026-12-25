"""V4 carry comparison. Add explicit prior loss on the first-step release request."""
import json
import cv2
import torch
import numpy as np
import h5py
from train_multistage import BASE, V2_STAGES, stage_episode
from train_placement import CAMERAS, SIZE
from train_visual_subgoals import train_one
from train_subgoal_transition import read_data
from visual_subgoals import OUT, features


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    source,ref,episodes=read_data()
    cfg=json.loads((OUT/'protocol.json').read_text())
    assert source['segments_sha256']==cfg['segments_sha256'] and ref==cfg['reference']
    cfg.update(first_jaw_loss=.20,steps=1000,base_lr=1.5e-6,input_lr=.0003)
    with (OUT/'carry_event_protocol.json').open('x') as f:
        json.dump(cfg,f,indent=2,ensure_ascii=False)
    data={}
    for i,ep in episodes.items():
        row=ep['row']
        n=row['windows']['carry'][1]
        with h5py.File(BASE/'episodes'/row['hdf5']) as f:
            d=dict(qpos=f['observations/qpos'][:],action=f['action'][:])
            for camera in CAMERAS:
                d[camera]=np.stack([cv2.resize(im,SIZE,interpolation=cv2.INTER_AREA)
                                    for im in f['observations/images/'+camera][:n]])
        part=stage_episode(d,row['phase_ticks'],'carry',V2_STAGES)
        box=np.load(OUT/'observations'/f'{i}.npz')['box']
        part['visual_subgoals']=features('carry',ep['poses'],ep['quat'],box,ep['goal'],ref,cfg['mapping'])[:n]
        data[i]=part
        if i%10==0: print('Loaded',i,flush=True)
    train_one(OUT,'carry',data,cfg)


if __name__=='__main__':
    main()
