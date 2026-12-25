"""Paired V9-A / V10-A tests on the same held-out expert observations and swap inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from endpoint_loss import endpoint_ticks
from ensemble_reset import reset_ensemble
from evaluate_goal_attention import output, paired_swap, summarize_swaps, validation
from goal_attention import GoalAttentionACT
from phase_data import PHASES
from placement_inference_worker import load_model
from train_goal_attention import setup, episode


def endpoint_metrics(pred, data):
    err = pred - data["expert"].numpy()*1000
    metrics = {}
    for axis, (key, tick) in enumerate(zip(("release_x", "push_y"), endpoint_ticks(data["phase"], PHASES))):
        offsets = np.arange(err.shape[1])
        assert tick >= offsets[-1]
        raw = err[tick-offsets, offsets, axis]
        series = reset_ensemble(err[...,axis])
        metrics[key] = abs(float(series[tick]))
        metrics[key+"_signed"] = float(series[tick])
        metrics[key+"_last15"] = float(abs(series[tick-14:tick+1]).mean())
        metrics[key+"_raw"] = float(abs(raw).mean())
    return metrics


def mean_rows(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in rows[0]}


@torch.inference_mode()
def evaluate(base, run):
    act, stats, ck, uv, digest = setup()
    p, old = [json.loads((d/"protocol.json").read_text()) for d in (run, base)]
    assert p["parent_sha256"] == digest and p["sites"] == {"A":"encoder"}
    assert all(p[key] == v for key,v in old.items() if key != "sites")
    assert p["validation_trials"] == ck["validation_trials"]
    demos = {i:episode(i,uv,stats) for i in ck["validation_trials"]}
    swaps = [torch.load(base/f"swap_{color}.pt",map_location="cpu",weights_only=True)
             for color in ("red","green")]
    assert all(s["parent_sha256"] == digest for s in swaps)
    results, rows, means = {}, [], {}
    for label, folder in (("V9-A",base),("V10-A",run)):
        summaries = []
        for seed in p["seed_list"]:
            model = GoalAttentionACT(act,"encoder").cuda().eval()
            delta = torch.load(folder/"A"/f"delta_{seed}.pt",map_location="cpu",weights_only=True)
            model.load_state_dict({**ck["weights"], **delta})
            if seed == p["seed_list"][0]:
                deployed,s = load_model("act-relative",folder/"A/final.pt")
                assert all(torch.equal(v,s[k]) for k,v in stats.items())
                assert all(torch.equal(v,deployed.state_dict()[k]) for k,v in model.state_dict().items())
                del deployed
            val = validation(model,stats,demos)
            metrics = []
            for i,(q,grids,data) in demos.items():
                row = endpoint_metrics(output(model,q,grids,stats),data)
                metrics.append(row)
                rows.append(dict(model=label,seed=seed,trial=i,**row,**val["per_trial"][i]))
            swap = summarize_swaps([r for saved in swaps for r in paired_swap(model,stats,saved)])
            summary = dict(**mean_rows(metrics), **val["summary"], swap_push=swap["push"]["ensemble"],
                           swap_push_positive=swap["push"]["expected"])
            summaries.append(summary)
            results[f"{label}_{seed}"] = dict(summary=summary, swap=swap)
            print(label, seed, {k:round(v,4) for k,v in summary.items()}, flush=True)
        means[label] = mean_rows(summaries)
    with (run/"per_trial.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (run/"results.json").write_text(json.dumps(dict(means=means,by_seed=results),indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.base,args.run)
