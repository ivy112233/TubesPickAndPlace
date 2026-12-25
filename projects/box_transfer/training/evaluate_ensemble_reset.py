"""Compare causal Y history resets on frozen V6. No live control or training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ensemble_reset import first_run, reset_ensemble, transitions
from evaluate_phase_transition import CLEAR, PUSH, V3, tcp_poses, TRACES
from replay_withdrawal import ensemble_delta
from train_visual_action import V5, frozen, prepare
from train_visual_phase import load_data
from visual_action import VisualActionHead


def measures(target, anchor, start, cut):
    delta = target-anchor
    step = np.diff(target, prepend=target[0])
    window = slice(start, start+50)
    steady = first_run((np.arange(len(anchor)) >= start) & (delta < 0), 30)
    if steady is not None:
        steady -= 29  # V6 reports the onset of the run, a retrospective metric only.
    return dict(cut=cut, negative30=steady, forward50=int((delta[window] > 0).sum()),
                max_step50_mm=float(abs(step[window]).max()),
                cut_step_mm=None if cut is None else float(step[cut]))


def experiment(out, key, anchor, chunks, phase, mask, *, truth=None, expert=None, events=None):
    push, clear = phase[:, 0] == PUSH, phase[:, 0] == CLEAR
    cuts = transitions(push, clear, mask[:, 0, 1])
    fades = {"fade8":8, "gated8":8, "gated16":16, "gated24":24}
    for key_fade in fades:
        cuts[key_fade] = cuts["first" if key_fade == "fade8" else "gated"]
    cuts["forecast"] = first_run(np.logical_or.accumulate(push) & (phase == CLEAR).any(1))
    is_demo = truth is not None
    if is_demo:
        start = first_run(truth == CLEAR)
        # Cancelling each query's anchor reproduces the original V6 metric.
        error = chunks - expert
    else:
        _, _, _, start, peak = events
    cuts["oracle"] = start  # annotation-only sensitivity check, never a deployable input
    absolute = anchor[:, None]+chunks
    result = dict(reference=start,
                  first_forecast=cuts["forecast"],
                  methods={})
    table = dict(tick=np.arange(len(anchor)), phase=phase[:,0], clear_active=clear & mask[:,0,1],
                 feedback_mm=anchor)
    for method, cut in cuts.items():
        fade = fades.get(method, 1)
        target = reset_ensemble(absolute, cut, fade)
        if method == "keep":
            baseline = target
            np.testing.assert_allclose(target-anchor, ensemble_delta(anchor,chunks), atol=1e-9, rtol=0)
        if cut is not None:
            assert np.array_equal(target[:cut], baseline[:cut])
            assert np.array_equal(target[cut+chunks.shape[1]-1:], baseline[cut+chunks.shape[1]-1:])
        row = measures(target, anchor, start, cut)
        if cuts["first"] is not None:
            t = cuts["first"]
            row["post_switch_forward50"] = int((target[t:t+50] > anchor[t:t+50]).sum())
            row["post_switch_max_step50_mm"] = float(abs(np.diff(target[t-1:t+50])).max())
        if is_demo:
            err = abs(reset_ensemble(error, cut, fade))
            for code, label in ((CLEAR,"clear"),(PUSH,"push")):
                selected = err[truth == code]
                row[label+"_sum_mm"] = float(selected.sum())
                row[label+"_n"] = len(selected)
                row[label+"_mm"] = float(selected.mean())
            row["first50_mm"] = float(err[start:start+50].mean())
            row["delay"] = None if row["negative30"] is None else row["negative30"]-start
        else:
            row["forward_near"] = int((target[start:peak] > anchor[start:peak]).sum())
            row["max_change_before_peak_mm"] = float(abs(target[:peak]-baseline[:peak]).max())
        result["methods"][method] = row
        table[method+"_delta_mm"] = target-anchor
    np.savetxt(out/(key+".csv"), np.column_stack(list(table.values())), delimiter=",",
               header=",".join(table), comments="", fmt="%.9g")
    return result


def summarize(trials):
    rows = {}
    for name in next(iter(trials.values()))["methods"]:
        data = [v["methods"][name] for v in trials.values()]
        row = {}
        for label in ("clear","push"):
            row[label+"_mm"] = sum(d[label+"_sum_mm"] for d in data)/sum(d[label+"_n"] for d in data)
        for k in ("first50_mm","forward50","post_switch_forward50"):
            row[k] = float(np.mean([d[k] for d in data]))
        for k in ("max_step50_mm", "post_switch_max_step50_mm"):
            row[k] = max(d[k] for d in data)
        row["delay"] = [d["delay"] for d in data]
        rows[name] = row
    return rows


@torch.inference_mode()
def evaluate(out, source):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base, stats, ck, digest = frozen()
    protocol = json.loads((source/"protocol.json").read_text())
    assert digest == protocol["v5_sha256"] and protocol["validation_trials"] == ck["validation_trials"]
    cfg = protocol["visual_action"]
    assert cfg["phases"] == ["push","clear"] and base.axes.index(cfg["axis"]) == 1
    expected = json.loads((source/"validation.json").read_text())
    replay = json.loads((source/"replay.json").read_text())
    heads = {}
    for seed in protocol["seeds"]:
        name = f"D455_{seed}"
        head = VisualActionHead(ck["config"]["visual_phase"]["grid"], 7, len(base.time[0]), 2)
        head.load_state_dict(torch.load(source/f"{name}.pt", weights_only=True, map_location="cpu"))
        heads[name] = head.cuda().eval()
    out.mkdir(parents=True, exist_ok=False)
    trials = {k:{} for k in heads}
    traces = {k:{} for k in heads}
    for sample in [*protocol["validation_trials"], *TRACES]:
        demo = isinstance(sample, int)
        if demo:
            data = load_data(V5/"cache", [sample])
            args = dict(truth=data["phase"][:,0].cpu().numpy(),
                        expert=data["expert"][...,1].cpu().numpy()*1000)
        else:
            saved = torch.load(V5/f"cache/{sample}.pt", map_location="cpu", weights_only=True)
            assert saved["trace"] == TRACES[sample][0] and saved["parent_sha256"] == ck["v3b_sha256"]
            data = {k:v.cuda() for k,v in saved["data"].items()}
            args = dict(events=TRACES[sample])
        inputs, (ref, phase, mask) = prepare(base, stats, data, cfg)
        state = (data["q"]*stats["qpos_std"]+stats["qpos_mean"]).cpu().numpy()
        if not demo:
            with np.load(V3/f"V3-B/recordings/{sample}.npz") as f:
                original = f["state"]
            np.testing.assert_allclose(state, original, atol=1e-6, rtol=0)
            state = original
        anchor = tcp_poses(state[:,:6])[0][:,1]*1000
        for name, head in heads.items():
            chunks = (ref[...,1]+head(**inputs)*stats["action_std"][1]).cpu().numpy()*1000
            row = experiment(out, f"{sample}_{name}", anchor, chunks, phase.cpu().numpy(),
                             mask.cpu().numpy(), **args)
            if demo:
                trials[name][sample] = row
            else:
                traces[name][sample] = row
                for k in ("negative30", "forward_near"):
                    assert row["methods"]["keep"][k] == replay[sample][name][k]
                assert row["methods"]["gated"]["cut"] == replay[sample][name]["first_active"]
                old = np.loadtxt(source/f"{sample}_{name}.csv", delimiter=",", skiprows=1)
                np.testing.assert_allclose(old[:,5], reset_ensemble(anchor[:,None]+chunks)-anchor,
                                           rtol=0, atol=2e-5)
    summary = {k:summarize(v) for k,v in trials.items()}
    for name, rows in summary.items():
        for label in ("clear","push"):
            np.testing.assert_allclose(rows["keep"][label+"_mm"],expected[name][label+"_ensemble_mm"],
                                       rtol=0, atol=2e-5)
        for method, row in rows.items():
            print(name,method,*[round(row[k],4) for k in ("push_mm","clear_mm","first50_mm","max_step50_mm")],
                  row["delay"])
    for file, obj in (("summary",summary),("trials",trials),("replay",traces)):
        (out/f"{file}.json").write_text(json.dumps(obj, indent=2,allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=V5.parent/"20261214_visual_action_v6")
    args = parser.parse_args()
    evaluate(args.run, args.source)
