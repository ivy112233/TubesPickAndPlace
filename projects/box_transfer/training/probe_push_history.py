"""Offline decomposition of Y targets by action age and predicted stroke, using recorded states."""
import json
import sqlite3
from contextlib import closing

import cv2
import h5py
import numpy as np
import torch

from check_placement_goal import marked_rgb
from compare_relative_goal import live_rgb
from joint_goal_act import PROJECT, RUN, labels
from relative_tcp import tcp_poses
from replay_placement_matrix import BASE, GOALS, HELD, TRACES, VALIDATION
from train_placement import CAMERAS, SIZE, act_inputs, load_checkpoint

OUT = RUN/"push_diagnosis"


def frames(source, start, stop):
    trace, original = TRACES[source]
    uri = (VALIDATION/trace/"act_trace.sqlite3").as_uri()+"?mode=ro&immutable=1"
    box = GOALS[original]
    mask = cv2.rectangle(np.zeros((480,640), np.uint8),tuple(box[:2]),tuple(np.subtract(box[2:],1)),255,3)
    with closing(sqlite3.connect(uri,uri=True)) as db:
        sql = "select tick,qpos_f32,d455_png,d435_png from ticks where tick>=? and tick<? order by tick"
        for t,q,g,w in db.execute(sql,(start,stop)):
            im, wrist = [cv2.imdecode(np.frombuffer(blob,np.uint8),1) for blob in (g,w)]
            if not np.all(im[mask!=0]==(0,255,0)):
                raise ValueError(f"Missing recorded marker at {t}")
            raw = cv2.inpaint(im,mask,3,cv2.INPAINT_TELEA)
            views = {name:marked_rgb(raw,b) for name,b in GOALS.items()}
            if not np.array_equal(views[original],live_rgb(im)):
                raise ValueError(f"Reconstruction mismatch at {t}")
            yield t,np.frombuffer(q,"<f4"),views,live_rgb(wrist)


@torch.inference_mode()
def infer(model, stats, states, global_images, wrists, batch_size):
    results = []
    for i in range(0,len(states),batch_size):
        part = slice(i,i+batch_size)
        batch = {"qpos":torch.from_numpy(states[part]).cuda()[:,None]}
        for cam, images in zip(CAMERAS,(global_images,wrists)):
            batch[cam] = torch.from_numpy(images[part]).cuda().permute(0,3,1,2)[:,None].float()/255
        a,goal,gain,_ = model.outputs(*act_inputs(batch,stats))
        xyz = (a[...,:3]*stats["action_std"][:3]+stats["action_mean"][:3])*1000
        stroke = (goal[:,3]*stats["target_std"][3]+stats["target_mean"][3])*1000
        sensitivity = gain[:,:,1]*stats["action_std"][1]/stats["target_std"][3]
        direct = gain[:,:,1]*goal[:,3,None]*stats["action_std"][1]*1000
        results.append([v.cpu().numpy() for v in (xyz,stroke,sensitivity,direct)])
    return dict(zip(("xyz","stroke","sensitivity","direct"),map(np.concatenate,zip(*results))))


def collect(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    model,stats,meta = load_checkpoint(RUN/"act/best.pt")
    assert meta["validation_trials"]==HELD and meta["config"]["joint_goal"]
    out.mkdir(exist_ok=True,parents=True)
    for source,start,stop in (("red",920,1251),("green",920,1251),("stall",1511,1741),
                              ("red",0,484),("green",0,481)):
        ticks,q,gs,w = zip(*frames(source,start,stop))
        assert list(ticks)==list(range(start,stop))
        q = np.stack(q)
        anchor = tcp_poses(q[:,:6])[0]*1000
        for name in GOALS:
            values = infer(model,stats,q,np.stack([g[name] for g in gs]),np.stack(w),1)
            np.savez_compressed(out/f"{source}_{start}_{name}.npz",anchor=anchor,tick=ticks,**values)
        print(source,start,flush=True)
    records = json.loads((BASE/"audit.json").read_text())["episodes"]
    for rec in records:
        if rec["trial"] not in HELD:
            continue
        row = labels(rec)
        with h5py.File(BASE/"episodes"/rec["hdf5"]) as f:
            q = f["observations/qpos"][:]
            truth = tcp_poses(f["action"][:,:6])[0]*1000
            images = [np.stack([cv2.resize(im,SIZE,interpolation=cv2.INTER_AREA)
                                for im in f["observations/images/"+c][:]]) for c in CAMERAS]
        anchor = tcp_poses(q[:,:6])[0]*1000
        values = infer(model,stats,q,*images,16)
        np.savez_compressed(out/f"trial_{rec['trial']}.npz",anchor=anchor,tick=np.arange(len(q)),
                            truth=truth,op=row["open_tick"],ps=row["push_tick"],cl=row["clear_tick"],**values)
        print("heldout",rec["trial"],flush=True)


def check_labels():
    """Compare the command labels to the collection plan, fit a reference on training trials only."""
    def center(box):
        return [*np.mean(np.reshape(box, (2, 2)), axis=0), 1.]

    records = json.loads((BASE/"audit.json").read_text())["episodes"]
    designs, strokes, errors = [], [], []
    for record in records:
        row = labels(record)
        plan = json.loads((PROJECT/"datasets/place_on_table"/row["source"]/"episode.json").read_text())
        stroke = 1000*row["target_m"][3]
        errors.append(abs(stroke-plan["collection_trial"]["push_mm"]))
        if row["trial"] not in HELD:
            designs.append(center(record["goal_xyxy"]))
            strokes.append(stroke)
    assert len(errors) == 50 and len(strokes) == 45
    coef = np.linalg.lstsq(designs, strokes, rcond=None)[0]
    return dict(max_push_error_mm=max(errors), mean_train_mm=np.mean(strokes),
                reference_mm={name: center(box) @ coef for name, box in GOALS.items()})


def replay_rows(s, start, stop, reference=None):
    from tube_box_transfer.motion.relative_tcp import incremental_y_target
    absolute = s["anchor"][:,None,:]+s["xyz"].astype(float)
    for tick in range(start,stop):
        i = tick-int(s["tick"][0])
        ages = np.arange(min(i,49),-1,-1)
        origins = i-ages
        plans = [(j,absolute[j]) for j in origins]
        measured = s["anchor"][i]
        weights = np.exp(-.01*np.arange(len(ages)))
        proposals = absolute[origins,ages]-measured
        original = np.average(proposals,axis=0,weights=weights)
        corrected = original.copy()
        corrected[1] = incremental_y_target(plans,i,measured[1])-measured[1]
        direct = s["direct"][origins,ages]
        influence = s["sensitivity"][origins,ages]
        neutral_y = proposals[:,1]-direct
        # Hold ACT and the gains fixed, varying only the inferred stroke.
        calibrated = None
        if reference is not None:
            calibrated = np.average(proposals[:,1]+influence*(reference-s["stroke"][origins]),weights=weights)
        previous = absolute[origins[:-1],ages[:-1]-1,1]
        increments = np.r_[absolute[origins[:-1],ages[:-1],1]-previous, proposals[-1,1]]
        yield dict(tick=tick,measured_y_mm=measured[1],stroke_mm=float(s["stroke"][i]),
                   x_mm=original[0],corrected_x_mm=corrected[0],full=original[1],
                   latest=proposals[-1,1],recent8=np.average(proposals[-8:,1],weights=weights[-8:]),
                   neutral=np.average(neutral_y,weights=weights),
                   calibrated=calibrated,reverse_weights=np.average(proposals[:,1],weights=weights[::-1]),
                   increment50=np.average(increments,weights=weights),
                   direct=np.average(direct,weights=weights),increment=corrected[1],
                   oldest10=np.mean(proposals[:10,1]),newest10=np.mean(proposals[-10:,1]))


def summarize(rows):
    result = dict(n=len(rows))
    for key in ("full","latest","recent8","neutral","calibrated","reverse_weights","increment50",
                "direct","increment","oldest10","newest10"):
        y = np.array([r[key] for r in rows])
        result[key] = dict(median_mm=float(np.median(y)),positive=int(sum(y>0)),minimum_mm=float(y.min()))
    return result


def analyze():
    import csv
    from replay_joint_goal import write_csv
    from replay_placement_matrix import carry_points
    with (RUN/"replay/ensemble.csv").open() as f:
        prior = {(r["source"],r["goal"],int(r["tick"])):r for r in csv.DictReader(f) if r["model"]=="joint"}
    report = dict(labels=check_labels(),live={},heldout={},carry={})
    all_rows, diffs = [], []
    for src in TRACES:
        first = 1511 if src=="stall" else 920
        lo,hi = (1560,1741) if src=="stall" else (1020,1111)
        for box in GOALS:
            s = dict(np.load(OUT/"chunks"/f"{src}_{first}_{box}.npz"))
            rows = list(replay_rows(s,lo,int(s["tick"][-1])+1,report["labels"]["reference_mm"][box]))
            active = [r for r in rows if r["tick"]<hi]
            report["live"][src+"_"+box] = summarize(active)
            all_rows.extend(dict(source=src,box=box,**r) for r in rows)
            if src!="stall":
                end = 484 if src=="red" else 481
                s = dict(np.load(OUT/"chunks"/f"{src}_0_{box}.npz"))
                carry = {t for _,t in carry_points(end)}
                active += [r for r in replay_rows(s,0,end) if r["tick"] in carry]
            for row in active:
                old = prior.get((src,box,row["tick"]))
                if old is None:
                    continue
                diffs.append(max(abs(row["full"]-float(old["dy_mm"])),abs(row["x_mm"]-float(old["dx_mm"]))))
                if row["tick"]<500:
                    report["carry"].setdefault(src+"/"+old["phase"],{}).setdefault(box,[]).append(row["corrected_x_mm"])
    for k,group in report["carry"].items():
        shift = np.subtract(group["lower"],group["upper"])
        report["carry"][k] = dict(median_mm=float(np.median(shift)),toward_lower=int(sum(shift<0)))
    assert len(diffs)==186 and max(diffs)<.001
    report["previous_max_difference_mm"] = max(diffs)
    write_csv(OUT/"live.csv",all_rows)
    results = []
    for trial in HELD:
        s = dict(np.load(OUT/"chunks"/f"trial_{trial}.npz"))
        rows = list(replay_rows(s,0,len(s["tick"])))
        for phase,start,stop in (("push",s["ps"],s["cl"]),("clear",s["cl"],s["cl"]+70),
                                 ("all",0,len(rows))):
            for r in rows[int(start):int(stop)]:
                t = r["tick"]
                expected = s["truth"][t,1]-s["anchor"][t,1]
                results.append(dict(trial=trial,phase=phase,tick=t,expected=expected,
                                    full=r["full"],increment=r["increment"]))
    for phase in ("all","push","clear"):
        rows = [r for r in results if r["phase"]==phase]
        truth = np.array([r["expected"] for r in rows])
        group = dict(n=len(rows),positive_expert_gt_half_mm=int(sum(truth>.5)),negative_expert_lt_minus_half_mm=int(sum(truth<-.5)))
        for name in ("full","increment"):
            pred = np.array([r[name] for r in rows])
            group[name] = dict(mae_mm=np.mean(abs(truth-pred)),negative=int(sum(pred<0)),
                               missed_forward=int(sum((truth>.5)&(pred<=0))),
                               missed_retreat=int(sum((truth<-.5)&(pred>=0))))
        report["heldout"][phase] = group
    write_csv(OUT/"heldout.csv",[r for r in results if r["phase"]!="all"])
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-chunks",action="store_true")
    if not parser.parse_args().reuse_chunks:
        collect(OUT/"chunks")
    analyze()
