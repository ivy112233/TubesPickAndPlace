"""Post-hoc separation of E4-C input channels, ensemble effects and seed sensitivity."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from common.diagnostics import configure_logging
from .. import e1_live as fixed
from ..inputs import INPUT_DIM
from .features import geometry
from .policy import Replay


def first(y, n=5):
    valid = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(y,n).all(1))
    return int(valid[0]) if len(valid) else None


@torch.inference_mode()
def diagnose(run, task, logger):
    historical = json.loads((run/"live/summary.json").read_text())[task]
    with (run/"live/boxes.csv").open() as f:
        boxes = [r for r in csv.DictReader(f) if r["task"] == task]
    with (run/"live/trace.csv").open() as f:
        expected = np.array([float(r["ensemble_dy_mm"]) for r in csv.DictReader(f)
                             if r["task"] == task and r["model"] == "E4-C"])
    fields = ("current_x0","current_y0","current_x1","current_y1","confidence","age")
    a = np.array([[float(b[k]) for k in fields] for b in boxes],dtype=np.float32)
    root = run/"models/E4-C"/task
    full = Replay(root/"full50_42/policy.pt", task)
    features, state, xyz, _, _, info = fixed.observations(task, full)
    if historical["trace"] != info:
        raise ValueError("Observation mismatch")
    geo = geometry(task,info["goal_xyxy_px"],a)
    original = full.augment(state,geo)
    records = {}
    for name, cols in (("full",()),("zero_gap",(9,)),("zero_speed",(10,)),
                       ("zero_gap_speed",(9,10)),("no_track",tuple(range(4,13))),
                       ("roll_42",()),("roll_43",()),("roll_44",())):
        modified = original.clone()
        for j in cols:
            modified[:, INPUT_DIM+j] = 0.
        model = Replay(root/name/"policy.pt",task) if name.startswith("roll") else full
        pred = fixed.predict(model,features,modified)
        aligned = fixed.aligned_targets(xyz,pred)
        y = (aligned[:,1]-xyz[:,1])*1000
        if name=="full" and not np.allclose(y,expected,atol=1e-8,rtol=1e-6):
            raise ValueError("Unable to recover original trace")
        if task=="place":
            w = slice(1092,1127)
            t = first(y[1030:1168]<=0)
            stop = None if t is None else 1030+t
            records[name] = dict(stop=stop, stop_gap=float(geo["remaining"][stop]) if stop else None,
                                 first_positive=int((pred[w,0,1]>0).sum()),
                                 positive=int((y[w]>0).sum()), mean=float(y[w].mean()),
                                 mean_positive=float(np.maximum(y[w],0).mean()),
                                 positive_later=int((y[1127:1144]>0).sum()),
                                 permanent_stop=int(np.flatnonzero(y[1030:1168]>0)[-1]+1031))
        else:
            w = slice(1633,2056)
            start = first(y[w]>1.,3)
            records[name] = dict(mean=float(y[w].mean()), max=float(y[w].max()),
                                 width_under_70=int((aligned[w,3]<.070).sum()),
                                 reach=None if start is None else start+1633)
        logger.info("E4-C 诊断 | %s %s | %s", task, name, records[name])
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    logger = configure_logging("tube_box_transfer", color=False)
    report = {t:diagnose(run,t,logger) for t in ("place","pick")}
    with (run/"live/response.json").open("x") as f:
        f.write(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
