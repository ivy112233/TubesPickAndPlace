"""Compare both saved policies at the original V9-A crossings, without controlling hardware."""
import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import torch

from compare_relative_goal import live_rgb
from ensemble_reset import reset_ensemble
from placement_inference_worker import load_model
from relative_tcp import tcp_poses
from replay_placement_matrix import VALIDATION
from train_placement import CAMERAS, normalized_goal_center, predict


def replay(db, tick0, tick1, goal, policies):
    # Include 49 prior plans for the first evaluated tick, with each plan's own FK anchor.
    stream = db.execute("SELECT tick,qpos_f32,d455_png,d435_png,chunk_f32 FROM ticks "
                        "WHERE tick>=? AND tick<? ORDER BY tick", (tick0-49, tick1))
    states, logged = [], []
    outputs = {k:[] for k in policies}
    while True:
        block = stream.fetchmany(1)  # Match the online batch shape.
        if not block:
            break
        ticks,q,global_frames,wrist,chunks = zip(*block)
        expected = tick0-49+len(states)
        assert list(ticks) == list(range(expected,expected+len(ticks)))
        pose = np.stack([np.frombuffer(x,"<f4") for x in q])
        states.extend(pose)
        logged.extend([np.frombuffer(x,"<f4").reshape(50,7) for x in chunks])
        batch = {"qpos":torch.from_numpy(pose).cuda()[:,None],
                 "goal_uv":torch.as_tensor(normalized_goal_center(goal,(640,480)),device="cuda").expand(len(q),2)}
        for camera, blobs in zip(CAMERAS,(global_frames,wrist)):
            images = np.stack([live_rgb(cv2.imdecode(np.frombuffer(x,np.uint8),1)) for x in blobs])
            batch[camera] = torch.from_numpy(images).cuda().permute(0,3,1,2)[:,None].float()/255
        for name,(policy,stats) in policies.items():
            outputs[name].append(predict("act",policy,batch,stats).cpu().numpy())
    assert len(states) == tick1-tick0+49
    y = tcp_poses(np.array(states)[:,:6])[0][:,1]*1000
    results = {}
    for name, blocks in outputs.items():
        pred = np.concatenate(blocks)
        assert np.isfinite(pred).all()
        dy = pred[...,1]*1000
        ahead = (reset_ensemble(y[:,None]+dy)-y)[49:]
        results[name] = dict(positive=int((ahead>0).sum()),mean_mm=float(ahead.mean()),
                             first_positive=int((dy[49:,0]>0).sum()))
        if name=="V9-A":
            diff = abs(pred[:,:,:3]-np.asarray(logged)[:,:,:3])*1000
            results[name]["max_replay_delta_mm"] = float(diff.max())
    return results


@torch.inference_mode()
def run_test(base,run):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    policies = {label:load_model("act-relative",folder/"A/final.pt")
                for label,folder in (("V9-A",base),("V10-A",run))}
    with (base/"bias_audit/live.csv").open() as f:
        events = list(csv.DictReader(f))
    results = {}
    for event in events:
        u,v = float(event["u"]),float(event["v"])
        matches = []
        for p in VALIDATION.glob("20261214_*/result.json"):
            meta=json.loads(p.read_text())
            if Path(meta["checkpoint"]).resolve() != (base/"A/final.pt").resolve():
                continue
            goal=meta["goal_xyxy_px"]
            if np.array_equal(np.array(goal).reshape(2,2).mean(0),[u,v]):
                matches.append((p.parent,goal))
        folder,goal = next((p,g) for p,g in matches if p.name[9:15] in ("205329","210341","220528","221148"))
        start,end = int(event["cross_tick"]),int(event["peak_tick"])
        with closing(sqlite3.connect((folder/"act_trace.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
            metrics = replay(db,start,end,goal,policies)
        results[folder.name] = dict(n=end-start,goal=goal,first=start,stop=end,**metrics)
        print(folder.name,results[folder.name],flush=True)
    assert len(results)==4
    (run/"recordings.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    run_test(args.base,args.run)
