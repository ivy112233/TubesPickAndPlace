"""Offline paired evaluation. V6, continuous Y, continuous Y with direct D455."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from check_visual_phase import samples
from ensemble_reset import first_run, reset_ensemble
from evaluate_phase_transition import CLEAR, PUSH, TRACES, V3, tcp_poses
from placement_inference_worker import load_model
from train_visual_action import V5, frozen, prepare
from phase_data import PHASES
from train_visual_phase import load_data
from visual_action import VisualActionHead

V6 = V5.parent/"20261214_visual_action_v6"


def read_json(path):
    return json.loads(path.read_text())


def metrics(dy, anchor, mask, *, truth=None, expert=None, events=None):
    target = reset_ensemble(anchor[:,None]+dy)
    delta = target-anchor
    step = np.abs(np.diff(target,prepend=target[0]))
    active = mask[:,0]
    tick = np.arange(len(dy))
    if events is None:
        start = first_run(truth[:,0] == CLEAR)
        err = np.abs(reset_ensemble(dy-expert))
        row = {}
        for label, selected in (("push",truth[:,0]==PUSH),("clear",truth[:,0]==CLEAR),
                                ("boundary",(tick >= start-15) & (tick < start+15))):
            row[label+"_mm"] = float(err[selected].mean())
            row[label+"_n"] = int(selected.sum())
            row[label+"_on"] = int(active[selected].sum())
        inside = (truth == PUSH) | (truth == CLEAR)
        valid = truth >= 0
        row["approach_on"] = int((active & (truth[:,0] == PHASES.index("approach_face"))).sum())
        row["wait_on"] = int((active & (truth[:,0] == PHASES.index("wait_for_box_to_settle"))).sum())
        row["outside_current"] = int((active & ~inside[:,0]).sum())
        row["outside_steps"] = int((mask & valid & ~inside).sum())
        row["max_step_mm"] = float(step[start-15:start+50].max())
        row["clear_forward30"] = int((delta[start:start+30]>0).sum())
        row["start"] = start
    else:
        _, _, begin, start, peak = events
        near = slice(start,peak)
        run = first_run((tick >= begin) & (delta < 0), 30)
        onset = None if run is None else run-29
        row = dict(first_negative30_since_push=onset,
                   relative_onset=None if onset is None else onset-start,
                   rise_mm=float(target[peak]-target[start]),
                   final100_forward=int((delta[-100:]>0).sum()),
                   near_n=peak-start, active_near=int(active[near].sum()),
                   first_forward=int((dy[near,0]>0).sum()), forward_near=int((delta[near]>0).sum()),
                   mean_near_mm=float(delta[near].mean()), forward_peak50=int((delta[peak:peak+50]>0).sum()),
                   max_step_mm=float(step[start:].max()), final100_mean_mm=float(delta[-100:].mean()),
                   final100_on=int(active[-100:].sum()), first_on=first_run(active),
                   last_on=int(np.flatnonzero(active)[-1]) if active.any() else None,
                   forward_before=int((delta[begin:start]>0).sum()),
                   early_negative30=first_run((tick>=begin) & (tick<start) & (delta<0),30) is not None)
    hit = first_run((tick>=start) & (delta<0),30)
    row["negative30"] = None if hit is None else hit-29
    row["delay"] = None if hit is None else hit-29-start
    return row, delta


def summarize(trials):
    result = {}
    for name, rows in trials.items():
        items = list(rows.values())
        row = {}
        for label in ("push","clear","boundary"):
            n = sum(r[label+"_n"] for r in items)
            row[label+"_mm"] = sum(r[label+"_n"]*r[label+"_mm"] for r in items)/n
            row[label+"_n"] = n
            row[label+"_on"] = sum(r[label+"_on"] for r in items)
        for label in ("outside_current","outside_steps","clear_forward30","approach_on","wait_on"):
            row[label] = sum(r[label] for r in items)
        row["max_step_mm"] = max(r["max_step_mm"] for r in items)
        row["delay"] = [r["delay"] for r in items]
        result[name] = row
    return result


def verified_models(out, stats, ck, protocol):
    models, checks = {}, {}
    pairs = list(samples(stats))
    for variant in ("A","B"):
        model, saved = load_model("act-relative", out/variant/"final.pt")
        assert all(torch.equal(saved[k],v) for k,v in stats.items())
        assert model.use_image == (variant == "B")
        weights = model.state_dict()
        assert all(torch.equal(weights[k].cpu(),v) for k,v in ck["weights"].items())
        assert model.axis == 1 and model.selected == ("push","clear")
        initial = torch.load(out/variant/f'head_{protocol["seeds"][0]}.pt',weights_only=True,map_location="cpu")
        assert all(torch.equal(initial[k],v.cpu()) for k,v in model.visual_action.state_dict().items())
        calls = []
        for q, images in pairs:
            hook = model.model.backbones[0].register_forward_hook(lambda *_: calls.append(1))
            try:
                a, _, _, info = model.outputs(q,images)
            finally:
                hook.remove()
            assert torch.equal(model(q,images,enabled_goals=[]),info["raw"])
            assert torch.equal(model(q,images,enabled_goals=["X"])[...,1],info["raw"][...,1])
            assert torch.isfinite(a).all()
        assert len(calls) == len(pairs)*2
        checks[variant] = dict(frozen_verified=True, disabled_exact=True, frames=len(pairs), backbone_calls=len(calls))
        models[variant] = model
    return models, checks


@torch.inference_mode()
def evaluate(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    base, stats, ck, digest = frozen()
    protocol = read_json(out/"protocol.json")
    older = read_json(V6/"protocol.json")
    for p in (protocol,older):
        assert p["v5_sha256"] == digest and p["validation_trials"] == ck["validation_trials"]
    models, checks = verified_models(out, stats, ck, protocol)
    seeds = protocol["seeds"]
    heads = {}
    for seed in seeds:
        head = VisualActionHead(ck["config"]["visual_phase"]["grid"],7,50,2)
        head.load_state_dict(torch.load(V6/f"D455_{seed}.pt",map_location="cpu",weights_only=True))
        heads[seed] = head.cuda().eval()
    trials, traces = {}, {}
    expected = read_json(V6/"validation.json")
    replay = read_json(V6/"replay.json")
    for sample in [*protocol["validation_trials"],*TRACES]:
        demo = isinstance(sample,int)
        if demo:
            data = load_data(V5/"cache",[sample])
            args = dict(truth=data["phase"].cpu().numpy(),expert=data["expert"][...,1].cpu().numpy()*1000)
        else:
            cache = torch.load(V5/f"cache/{sample}.pt",map_location="cpu",weights_only=True)
            assert cache["trace"] == TRACES[sample][0] and cache["parent_sha256"] == ck["v3b_sha256"]
            data = {k:v.cuda() for k,v in cache["data"].items()}
            args = dict(events=TRACES[sample])
        q, raw, marker = [data[k] for k in ("q","raw","marker")]
        visual = data["visual"][:,:1]
        state = (q*stats["qpos_std"]+stats["qpos_mean"]).cpu().numpy()
        if not demo:
            with np.load(V3/f"V3-B/recordings/{sample}.npz") as f:
                original = f["state"]
            np.testing.assert_allclose(state,original,atol=1e-6,rtol=0)
            state = original
        anchor = tcp_poses(state[:,:6])[0][:,1]*1000
        inputs, (old, phase, oldmask) = prepare(base,stats,data,older["visual_action"])
        table = dict(tick=np.arange(len(q)), phase=phase[:,0].cpu().numpy(), feedback_mm=anchor,
                     V6_active=oldmask[:,0,1].cpu().numpy())
        scale, offset = stats["action_std"][1],stats["action_mean"][1]
        def score(name, y, mask):
            row, delta = metrics(y.cpu().numpy()*1000,anchor,mask.cpu().numpy(),**args)
            (trials if demo else traces).setdefault(name,{})[sample] = row
            table[name] = delta
            table[name+"_first"] = y[:,0].cpu().numpy()*1000
            return row
        score("raw",raw[...,1]*scale+offset,torch.zeros_like(oldmask[...,1]))
        for seed in seeds:
            name = f"D455_{seed}"
            ref = score(f"V6_{seed}",old[...,1]+heads[seed](**inputs)*scale,oldmask[...,1])
            if not demo:
                assert ref["forward_near"] == replay[sample][name]["forward_near"]
                assert ref["negative30"] == replay[sample][name]["negative30"]
            for variant, model in models.items():
                model.visual_action.load_state_dict(torch.load(out/variant/f"head_{seed}.pt",
                                                                weights_only=True,map_location="cpu"))
                parts = [model.decode(q[i:i+256],raw[i:i+256],marker[i:i+256],visual=visual[i:i+256])
                         for i in range(0,len(q),256)]
                action, goal = [torch.cat([p[k] for p in parts]) for k in (0,1)]
                pred, mask = [torch.cat([p[3][k] for p in parts]) for k in ("phase","mask")]
                assert torch.equal(pred,phase) and torch.isfinite(action).all()
                assert torch.equal(action[~mask],raw[~mask])
                assert torch.equal(mask[...,0],oldmask[...,0]) and not mask[...,2:].any()
                assert torch.equal(action[...,0]*stats["action_std"][0]+stats["action_mean"][0],old[...,0])
                allow = mask[...,1]
                assert torch.equal(allow, ((phase==PUSH)|(phase==CLEAR)).int().cumprod(1).bool())
                table["V8_active"] = allow[:,0].cpu().numpy()
                score(f"{variant}_{seed}",action[...,1]*scale+offset,allow)
                if model.use_image:
                    shifted = visual[:,0].roll(len(q)//2,0)
                    change = model.visual_action(shifted,q,goal[:,model.goal_index],raw[...,1],allow[:,None])
                    score(f"shift_{seed}",(raw[...,1]+change)*scale+offset,allow)
        if demo:
            table["expert"] = args["expert"][:,0]
            table["label"] = args["truth"][:,0]
        np.savetxt(out/f"{sample}.csv",np.column_stack(list(table.values())),delimiter=",",
                   header=",".join(table),comments="",fmt="%.9g")
    summary = summarize(trials)
    for seed in seeds:
        for label in ("push","clear"):
            np.testing.assert_allclose(summary[f"V6_{seed}"][label+"_mm"],
                                       expected[f"D455_{seed}"][label+"_ensemble_mm"],atol=2e-5,rtol=0)
    for name, values in summary.items():
        print(name,*[round(values[k],3) for k in ("push_mm","clear_mm","boundary_mm","max_step_mm")],
              values["delay"],*[traces[name][t]["forward_near"] for t in TRACES])
    for file,obj in (("summary",summary),("trials",trials),("replay",traces),("checks",checks)):
        (out/f"{file}.json").write_text(json.dumps(obj,indent=2,allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    evaluate(parser.parse_args().run)
