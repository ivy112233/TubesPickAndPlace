"""Paired offline tests with phase labels, gates and all parent weights fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_phase_transition import aggregate, demonstration, recording, PUSH, CLEAR
from replay_template_act import TRACES
from train_visual_action import V5, frozen, prepare
from train_visual_phase import load_data
from visual_action import VisualActionHead


def candidates(inputs, ref, heads, scale, axis):
    yield "V5-B", ref.cpu().numpy()
    for name, head in heads.items():
        control = name.startswith("control")
        conditions = ["control"] if control else ["D455", "push", "clear", "shift"]
        for condition in conditions:
            batch = inputs.copy()
            if control:
                batch["grid"] = torch.zeros_like(inputs["grid"])
            elif condition == "shift":
                batch["grid"] = inputs["grid"].roll(len(ref)//2, 0)
            elif condition in ("push", "clear"):
                batch["active"] = inputs["active"].clone()
                batch["active"][:, int(condition == "push")] = False
            delta = head(**batch)
            allowed = batch["active"].any(1)
            assert torch.isfinite(delta).all() and not delta[~allowed].any()
            result = ref.clone()
            result[..., axis] += delta*scale
            assert torch.equal(result[..., axis][~allowed], ref[..., axis][~allowed])
            yield condition+"_"+name.split("_")[-1], result.cpu().numpy()


@torch.inference_mode()
def evaluate(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base, stats, ck, digest = frozen()
    protocol = json.loads((out/"protocol.json").read_text())
    assert digest == protocol["v5_sha256"] and protocol["validation_trials"] == ck["validation_trials"]
    config = protocol["visual_action"]
    assert config["phases"] == ["push", "clear"] and config["axis"] == "y"
    axis = base.axes.index(config["axis"])
    heads = {}
    for seed in protocol["seeds"]:
        for kind in ("D455", "control"):
            name = f"{kind}_{seed}"
            head = VisualActionHead(ck["config"]["visual_phase"]["grid"], 7, len(base.time[0]), 2)
            head.load_state_dict(torch.load(out/f"{name}.pt", weights_only=True, map_location="cpu"))
            heads[name] = head.cuda().eval()

    rows = {}
    for trial in protocol["validation_trials"]:
        data = load_data(V5/"cache", [trial])
        inputs, (ref, phase, mask) = prepare(base, stats, data, config)
        truth = data["phase"].cpu().numpy()
        for key, a in candidates(inputs, ref, heads, stats["action_std"][axis], axis):
            row = demonstration(data, a, phase.cpu().numpy(), mask.cpu().numpy())
            dy = abs(a[..., axis]-data["expert"][...,axis].cpu().numpy())*1000
            row["push_prefix_abs"] = dy[np.logical_and.accumulate(truth == PUSH, axis=1)]
            for phase_id, label in ((PUSH,"push"), (CLEAR,"clear")):
                row[label+"_first_abs"] = dy[truth[:,0] == phase_id,0]
            rows.setdefault(key, {})[trial] = row
    result = {k: aggregate(v) for k,v in rows.items()}
    for k, r in result.items():
        r["per_trial_push_mm"] = {i: float(t["push_ensemble_abs"].mean()) for i,t in rows[k].items()}
        print(k, [round(r[m+"_mm"], 4) for m in ("push_ensemble","clear_ensemble",
                                                "push_prefix","clear_prefix","xyz")], flush=True)
    (out/"validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    reports = {}
    for trace, events in TRACES.items():
        saved = torch.load(V5/f"cache/{trace}.pt", map_location="cpu", weights_only=True)
        assert saved["trace"] == events[0] and saved["parent_sha256"] == ck["v3b_sha256"]
        data = {k:v.cuda() for k,v in saved["data"].items()}
        inputs, (ref, phase, mask) = prepare(base, stats, data, config)
        states = data["q"]*stats["qpos_std"]+stats["qpos_mean"]
        from train_phase_transition import V3
        with np.load(V3/f"V3-B/recordings/{trace}.npz") as source:
            original = source["state"]
        np.testing.assert_allclose(states.cpu().numpy(), original, atol=1e-6, rtol=0)
        reference = dict(state=original, pred=ref.cpu().numpy())
        reports[trace] = {}
        for key, a in candidates(inputs, ref, heads, stats["action_std"][axis], axis):
            if key.startswith("shift"):
                continue
            r, table = recording(reference, a, phase.cpu().numpy(), mask.cpu().numpy(), events)
            _, _, begin, closest, peak = events
            r["forward_before_closest"] = int((table[begin:closest,5] > 0).sum())
            r["mean_near_mm"] = float(table[closest:peak,5].mean())
            r["max_delta_before_peak_mm"] = float(abs(table[:peak,6]).max())
            r["max_delta_clear_mm"] = float(abs(table[r["first_active"]:,6]).max())
            reports[trace][key] = r
            np.savetxt(out/f"{trace}_{key}.csv", table, delimiter=",", fmt="%.7g", comments="",
                       header="tick,phase,clear_active,y_active,first_y_mm,ensemble_y_mm,change_vs_v5b_mm")
    (out/"replay.json").write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    evaluate(parser.parse_args().run)
