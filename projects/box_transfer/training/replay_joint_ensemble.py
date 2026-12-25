"""Replay the 50-query ACT temporal average of absolute TCP positions on logged states."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import torch

from joint_goal_act import RUN, BASELINE
from relative_tcp import tcp_poses
from replay_joint_goal import write_csv
from replay_placement_matrix import TRACES, GOALS, VALIDATION, read_live
from train_placement import CAMERAS, load_checkpoint, predict


@torch.inference_mode()
def replay(model, stats, history, points):
    anchors = tcp_poses(np.stack([s.qpos[-1,:6] for s in history]))[0]
    index = {s.tick:i for i,s in enumerate(history)}
    results = []
    for goal in GOALS:
        chunks = []
        for obs in history:
            part = [obs]
            q = np.stack([s.qpos[-1] for s in part])
            batch = {"qpos":torch.from_numpy(q).cuda()[:,None]}
            for cam, imgs in zip(CAMERAS, ([s.global_images[goal][-1] for s in part], [s.wrist[-1] for s in part])):
                batch[cam] = torch.from_numpy(np.stack(imgs)).cuda().permute(0,3,1,2)[:,None].float()/255
            chunks.append(predict("act",model,batch,stats).cpu().numpy()[:,:,:3])
        absolute = np.concatenate(chunks)+anchors[:,None]
        for s in points:
            ticks = np.arange(max(0,s.tick-49),s.tick+1)
            targets = absolute[[index[t] for t in ticks],s.tick-ticks]
            weights = np.exp(-.01*np.arange(len(ticks)))
            d = (np.average(targets,axis=0,weights=weights)-anchors[index[s.tick]])*1000
            results.append(dict(source=s.source,phase=s.phase,tick=s.tick,goal=goal,original=s.original,
                                dx_mm=d[0],dy_mm=d[1],dz_mm=d[2]))
    return results


def main(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    out = run/"replay"
    out.mkdir(exist_ok=True)
    models = {name:load_checkpoint(path)[:2] for name,path in (("baseline",BASELINE),("joint",run/"act/best.pt"))}
    rows = []
    for source, (trace, goal) in TRACES.items():
        history = list(read_live(source,trace,goal,history_window=50))
        points = list(read_live(source,trace,goal))
        for name,(model,stats) in models.items():
            rows.extend(dict(model=name,**r) for r in replay(model,stats,history,points))
    assert len(rows)==372
    write_csv(out/"ensemble.csv",rows)
    checks = {}
    for source in ("red", "green"):
        trace, original = TRACES[source]
        uri = (VALIDATION/trace/"act_trace.sqlite3").as_uri()+"?mode=ro&immutable=1"
        errors = []
        with closing(sqlite3.connect(uri, uri=True)) as db:
            for row in rows:
                if (row["model"],row["source"],row["goal"]) != ("baseline",source,original):
                    continue
                state, target = db.execute(
                    "select qpos_f32,xyz_quat_width_f64 from ticks join tcp_targets using(tick) where tick=?",
                    (row["tick"],)).fetchone()
                anchor = tcp_poses(np.frombuffer(state, "<f4")[None,:6])[0][0]
                recorded = (np.frombuffer(target, "<f8")[:3]-anchor)*1000
                errors.append(np.linalg.norm(recorded-[row["dx_mm"],row["dy_mm"],row["dz_mm"]]))
        if len(errors)!=40 or max(errors)>.001:
            raise ValueError(f"Temporal replay drift for {source}: {max(errors)} mm")
        checks[source] = dict(frames=len(errors), max_error_mm=max(errors))
    (out/"ensemble_check.json").write_text(json.dumps(checks,indent=2))
    groups = {}
    for name,source,phase in sorted({(r["model"],r["source"],r["phase"]) for r in rows}):
        rr = [r for r in rows if (r["model"],r["source"],r["phase"])==(name,source,phase)]
        a,b = [[r for r in rr if r["goal"]==g] for g in GOALS]
        assert [r["tick"] for r in a]==[r["tick"] for r in b]
        dx = [v["dx_mm"]-u["dx_mm"] for u,v in zip(a,b)]
        d = dict(n=len(dx),lower_minus_upper_x_mm=np.median(dx),negative_x_frames=int(sum(x<0 for x in dx)))
        for g in GOALS:
            y = [r["dy_mm"] for r in rr if r["goal"]==g]
            d[g+"_dy_mm"] = np.median(y)
            d[g+"_positive_y_frames"] = int(sum(t>0 for t in y))
        groups[f"{name}/{source}/{phase}"] = d
    (out/"ensemble.json").write_text(json.dumps(groups,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    main(parser.parse_args().run)
