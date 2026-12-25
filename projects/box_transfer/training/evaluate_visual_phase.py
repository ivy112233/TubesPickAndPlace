"""Score V5 on the exact demonstration and recorder metrics used for V4."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_phase_transition import aggregate, demonstration, recording
from phase_transition import reroute
from replay_template_act import TRACES
from train_phase_transition import V3, frozen
from train_visual_phase import load_data, phase_head


def variants(model, stats, data, heads):
    q, raw, marker, visual = [data[k] for k in ("q", "raw", "marker", "visual")]
    goal, _, _, baseline = model.heads(q, raw, marker)
    for name, head in heads.items():
        logits = baseline
        if head is not None:
            n = len(head.cameras)
            logits = torch.cat([head(q[i:i+256], raw[i:i+256], visual[i:i+256, :n] if n else None)
                                for i in range(0, len(q), 256)])
        a, p, mask = reroute(model, q, raw, goal, logits)
        if not torch.equal(a[~mask], raw[~mask]) or not torch.isfinite(a).all():
            raise ValueError("Inactive correction or invalid action")
        full = a*stats["action_std"] + stats["action_mean"]
        yield name, full.cpu().numpy(), p.cpu().numpy(), mask.cpu().numpy()


@torch.inference_mode()
def evaluate(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model, stats, ck, digest = frozen()
    info = json.loads((out/"protocol.json").read_text())
    assert info["parent_sha256"] == digest and info["validation_trials"] == ck["validation_trials"]
    heads = {"V3-B": None}
    for name, settings in info["configs"].items():
        for seed in info["seeds"]:
            head = phase_head(settings)
            head.load_state_dict(torch.load(out/name/f"head_{seed}.pt", map_location="cpu", weights_only=True))
            heads[f"{name}_{seed}"] = head.cuda().eval()
    val = {k: {} for k in heads}
    for trial in info["validation_trials"]:
        data = load_data(out/"cache", [trial])
        for key, a, phase, mask in variants(model, stats, data, heads):
            val[key][trial] = demonstration(data, a, phase, mask)
    result = {k: aggregate(v) for k,v in val.items()}
    for k, r in result.items():
        print(k, r["accuracy"], r["gate_delay"], r["wrong_steps"], r["clear_ensemble_mm"], flush=True)
    (out/"validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    reports = {}
    for trace, events in TRACES.items():
        saved = torch.load(out/f"cache/{trace}.pt", weights_only=True, map_location="cpu")
        assert saved["trace"] == events[0] and saved["parent_sha256"] == digest
        data = {k:v.cuda() for k,v in saved["data"].items()}
        with np.load(V3/f"V3-B/recordings/{trace}.npz") as cached:
            base = dict(cached)
        reports[trace] = {}
        for key, a, phase, mask in variants(model, stats, data, heads):
            if key == "V3-B":
                assert np.array_equal(phase, base["phase"]) and np.array_equal(mask, base["mask"])
                np.testing.assert_allclose(a, base["pred"], atol=1e-6, rtol=0)
            reports[trace][key], table = recording(base, a, phase, mask, events)
            np.savetxt(out/f"{trace}_{key}.csv", table, delimiter=",", fmt="%.7g", comments="",
                       header="tick,phase,clear_active,y_active,first_y_mm,ensemble_y_mm,change_vs_v3b_mm")
    (out/"replay.json").write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    evaluate(parser.parse_args().run)
