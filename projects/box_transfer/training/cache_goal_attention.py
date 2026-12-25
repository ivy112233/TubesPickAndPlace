"""Paired upper/lower inputs for the same red and green recordings used by the old ACT."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from goal_attention import GoalAttentionACT
from replay_placement_matrix import GOALS, TRACES, read_live
from train_goal_attention import setup
from train_placement import normalized_goal_center


@torch.inference_mode()
def cache(out):
    cv2.setNumThreads(1)
    act,stats,_,_,digest=setup()
    policy=GoalAttentionACT(act,"control").eval()
    for source in ("red","green"):
        trace,original=TRACES[source]
        points=[(p.phase,int(p.tick)) for p in read_live(source,trace,original)]
        history=list(read_live(source,trace,original,history_window=50))
        observations=torch.tensor(np.stack([obs.qpos[-1] for obs in history]),device="cuda")
        state=(observations-stats["qpos_mean"])/stats["qpos_std"]
        ticks=[int(p.tick) for p in history]
        result=dict(parent_sha256=digest,trace=trace,points=points,ticks=ticks,
                    q=state.cpu(),original=original,maps={},uv={},states=observations.cpu())
        for name,box in GOALS.items():
            images=np.stack([np.stack((p.global_images[name][-1],p.wrist[-1])) for p in history])
            maps=[]
            for chunk in torch.from_numpy(images).split(64):
                rgb=chunk.cuda().permute(0,1,4,2,3).float()/255
                maps.append(policy.images_to_maps(rgb).cpu())
            result["maps"][name]=torch.cat(maps)
            result["uv"][name]=torch.tensor(normalized_goal_center(box,[640,480]))
        assert torch.equal(result["maps"]["upper"][:,1],result["maps"]["lower"][:,1])
        torch.save(result,out/f"swap_{source}.pt")
        print(source,len(history),len(points),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    cache(parser.parse_args().run)
