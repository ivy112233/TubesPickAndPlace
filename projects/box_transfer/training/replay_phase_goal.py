"""Replay recorded observations only. No hardware or controller connection."""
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
from phase_data import RUN, PHASES
from placement_inference_worker import load_model
from relative_tcp import tcp_poses
from replay_placement_matrix import VALIDATION
from train_placement import act_inputs, CAMERAS

TRACES = dict(upper="20261214_142839_act-relative_adcf3cab",
              lower_stall="20261214_143716_act-relative_28e5ebdf",
              lower_overshoot="20261214_152500_act-relative_bef77773")


def replay(model, stats, folder, *, disabled_kwargs=None):
    if disabled_kwargs is None:
        disabled_kwargs = dict(release=False, push=False)
    uri = (folder/"act_trace.sqlite3").as_uri()+"?mode=ro&immutable=1"
    rows = []
    with closing(sqlite3.connect(uri,uri=True)) as db:
        stream = db.execute("SELECT tick,qpos_f32,d455_png,d435_png FROM ticks ORDER BY tick")
        while True:
            block = stream.fetchmany(32)
            if not block:
                break
            tick, q, global_rgb, wrist = zip(*block)
            states = np.stack([np.frombuffer(x,"<f4") for x in q])
            batch = {"qpos":torch.from_numpy(states).cuda()[:,None]}
            for cam, blobs in zip(CAMERAS,(global_rgb,wrist)):
                rgb = np.stack([live_rgb(cv2.imdecode(np.frombuffer(x,np.uint8),1)) for x in blobs])
                batch[cam] = torch.from_numpy(rgb).cuda().permute(0,3,1,2)[:,None].float()/255
            inputs = act_inputs(batch,stats)
            action, goal, _, d = model.outputs(*inputs)
            bypass = model(*inputs, **disabled_kwargs)
            mask = d["mask"]
            if (not torch.equal(bypass,d["raw"]) or not torch.equal(action[~mask.any(-1)],bypass[~mask.any(-1)])
                    or not torch.isfinite(action).all()):
                raise ValueError("Bypass verification failed")
            if mask.shape == action.shape and not torch.equal(action[~mask], bypass[~mask]):
                raise ValueError("Inactive axis changed")
            raw, pred = [(x*stats["action_std"]+stats["action_mean"]).cpu().numpy() for x in (bypass,action)]
            target = (goal*stats["target_std"]+stats["target_mean"]).cpu().numpy()
            rows.append((tick,states,raw,pred,target,mask.cpu().numpy(),d["phase"].cpu().numpy()))
    result = dict(zip(("tick","state","raw","pred","target","mask","phase"),map(np.concatenate,zip(*rows))))
    if not np.array_equal(result["tick"],np.arange(1800)):
        raise ValueError("Incomplete replay")
    return result


def summarize(data, events, name):
    mask, phase = data["mask"], data["phase"]
    y = tcp_poses(data["state"][:,:6])[0][:,1]*1000
    regions = dict(carry=(0,events["release"]),after_release=(events["release"],events["push"]),
                   push=(events["push"],events.get("withdraw", events.get("peak", len(y)))))
    if "withdraw" in events:
        regions["withdraw"] = (events["withdraw"],1800)
    elif "peak" in events:
        regions["after_peak"] = (events["peak"], len(y))
    if name=="lower_overshoot":
        regions["closest_to_peak"] = (1105,1398)
    if name=="lower_stall":
        regions["stall"] = (1000,1700)
    result = dict(bypass_exact=True, ticks=len(y), events=events, regions={})
    for key, (a,b) in regions.items():
        part = dict(interval=[a,b], x_active=int(mask[a:b,0,0].sum()), y_active=int(mask[a:b,0,1].sum()),
                    phase_counts=dict(zip(PHASES,np.bincount(phase[a:b,0],minlength=len(PHASES)).tolist())))
        for model in ("raw","pred"):
            dy = data[model][:,:,1]*1000
            ensemble = []
            for i in range(a,b):
                age = np.arange(min(i,49),-1,-1)
                ensemble.append(np.average(y[i-age]+dy[i-age,age], weights=np.exp(-.01*np.arange(len(age))))-y[i])
            part[model] = dict(positive_first=int((dy[a:b,0]>0).sum()),
                               positive_ensemble=int((np.array(ensemble)>0).sum()),
                               median_ensemble_mm=float(np.median(ensemble)))
        result["regions"][key] = part
    return result


@torch.inference_mode()
def run_replay(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    ckpt = run/"act/best.pt"
    model, stats = load_model("act-relative",ckpt)
    out = run/"recordings"
    out.mkdir(exist_ok=True)
    summary = dict(sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(), traces=TRACES)
    for name, trace in TRACES.items():
        folder = VALIDATION/trace
        data = replay(model, stats, folder)
        np.savez_compressed(out/f"{name}.npz",**data)
        summary[name] = summarize(data,json.loads((folder/"result.json").read_text())["y_phase_ticks"],name)
        (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        print(name, summary[name], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    run_replay(parser.parse_args().run)
