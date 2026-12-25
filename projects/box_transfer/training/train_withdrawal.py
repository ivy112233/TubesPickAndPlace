"""Paired clear-phase ablation. Train only the new residual on unmodified V2 inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from joint_goal_act import PROJECT
from phase_data import PHASES, RUN, HORIZON, baseline_hash
from train_phase_goal import read_split
from train_placement import build_policy, load_checkpoint
from train_template_act import adapt, evaluate

V2 = RUN.parent / "20261214_template_act_v2"
CLEAR = PHASES.index("clear")
Y = 1


def clear_examples(model, stats, data):
    # Expert prefix, ending before the first non-clear or padded step.
    idx = data["phase"][:, 0] == CLEAR
    raw = data["raw"][idx]
    truth = data["phase"][idx]
    valid = (truth == CLEAR).int().cumprod(1).bool()
    x = model.local_inputs(data["q"][idx], raw)
    d = model.goal(data["marker"][idx])[:, model.goals.index("D")]
    target = (data["expert"][idx, :, Y] - stats["action_mean"][Y]) / stats["action_std"][Y]
    return x, d, target - raw[..., Y], valid


def fit(model, batch, conditional, seed, steps):
    # Same starting parameters and random batches for each pair. The D coefficient
    # in the autonomous model is masked in both the objective and the decoder.
    torch.manual_seed(seed)
    head = model.extra[str(CLEAR)]
    for layer in head:
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    torch.nn.init.zeros_(head[-1].weight)
    torch.nn.init.zeros_(head[-1].bias)
    head.requires_grad_(True)
    x, d, target, valid = batch
    n = len(model.goals) + 1
    bias, gain = Y*n, Y*n + 1 + model.goals.index("D")
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    for step in range(steps):
        idx = torch.randint(len(x), (128,), device=x.device)
        params = head(x[idx])
        delta = params[..., bias]
        if conditional:
            delta = delta + params[..., gain]*d[idx, None]
        loss = ((delta-target[idx]).abs()*valid[idx]).sum()/valid[idx].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    head.requires_grad_(False)


@torch.no_grad()
def measure(model, val, stats, base, ids):
    # Actual predicted gates, plus an oracle-stage diagnostic with the same lookahead.
    outputs = []
    for i in range(0, len(val["q"]), 256):
        q, raw, marker, truth = [val[k][i:i+256] for k in ("q", "raw", "marker", "phase")]
        pred, _, _, info = model.decode(q, raw, marker)
        goal, b, w, _ = model.heads(q, raw, marker, labels=truth)
        links, mask = model.route(truth, torch.ones_like(truth, dtype=raw.dtype))
        oracle = model.correct(raw, goal, b, w, links, mask)
        active = info["mask"][..., Y] & (info["phase"][:, :1] == CLEAR)
        outputs.append((pred, oracle[..., Y], info["phase"], active))
    pred, oracle, phase, active = [torch.cat(items) for items in zip(*outputs)]
    if base is not None:
        assert torch.equal(phase, base[1])
        assert torch.equal(pred[..., :Y], base[0][..., :Y])
        assert torch.equal(pred[..., Y+1:], base[0][..., Y+1:])
        assert torch.equal(pred[..., Y][~active], base[0][..., Y][~active])
    truth = val["phase"]
    eligible = (truth == CLEAR).int().cumprod(1).bool()
    first8 = torch.arange(HORIZON, device=truth.device)[None] < 8
    scale, mean = stats["action_std"][Y], stats["action_mean"][Y]
    def error(y):
        return (y*scale + mean-val["expert"][..., Y]).abs()*1000
    err = error(pred[..., Y])
    if not torch.isfinite(err).all():
        raise ValueError("Nonfinite predictions")
    result = dict(clear_frames=int(eligible[:, 0].sum()), clear_steps=int(eligible.sum()),
                  active_frames=int(active[:, 0].sum()), active_steps=int(active.sum()),
                  wrong_steps=int((active & ~eligible & (truth >= 0)).sum()),
                  clear_y_mm=float(err[eligible].mean()), first8_mm=float(err[eligible & first8].mean()),
                  first_mm=float(err[:, 0][eligible[:, 0]].mean()),
                  oracle_y_mm=float(error(oracle)[eligible].mean()),
                  all_clear_labels_mm=float(err[truth == CLEAR].mean()),
                  per_trial_mm={int(t): float(err[eligible & (val["trial"] == t)[:, None]].mean()) for t in ids})
    return result, (pred, phase)


def run(out, steps, seeds):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cache = RUN/"cache"
    path = V2/"act/best.pt"
    parent_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    model, stats, ck = load_checkpoint(path)
    model.requires_grad_(False)
    source = json.loads((cache/"source.json").read_text())
    if (source != dict(audit=ck["audit_sha256"], parent=baseline_hash(),
                       phases=list(PHASES), horizon=HORIZON)
            or ck["parent_sha256"] != source["parent"] or tuple(ck["phases"]) != PHASES):
        raise ValueError("Mismatched parent, phase order or cache")
    ids = ck["validation_trials"]
    train = adapt(read_split(cache, ck["train_trials"]), model)
    batch = clear_examples(model, stats, train)
    starts = []
    val = adapt(read_split(cache, ids, starts), model)
    val["trial"] = torch.cat([torch.full((j-i,), t, device="cuda")
                              for i, j, t in zip(starts, starts[1:]+[len(val["q"])], ids)])
    baseline, ref = measure(model, val, stats, None, ids)
    report = dict(parent_sha256=parent_hash, steps=steps, seeds=seeds, train_clear_frames=len(batch[0]),
                  train_trials=ck["train_trials"], validation_trials=ids, V2=baseline)
    print("V2", baseline, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    for key in ("V3-A", "V3-B"):
        spec = json.loads((PROJECT/f"config/placement_v3{key[-1].lower()}.json").read_text())
        config = dict(ck["config"], placement_template=spec)
        expected = json.loads(json.dumps(ck["config"]["placement_template"]))
        expected["phases"][CLEAR]["residual"] = {"y": ["D"] if key == "V3-B" else []}
        if spec != expected:
            raise ValueError("V3 must differ only in the clear residual")
        candidate = build_policy("act", config).cuda().eval().requires_grad_(False)
        missing, extra = candidate.load_state_dict(ck["weights"], strict=False)
        assert not extra and set(missing) == {k for k in candidate.state_dict() if k.startswith("extra.")}
        dest = out/key/"act"
        dest.mkdir(parents=True, exist_ok=False)
        (dest/"template.json").write_text(json.dumps(spec, indent=2))
        report[key] = {}
        for seed in seeds:
            fit(candidate, batch, key == "V3-B", seed, steps)
            scores, _ = measure(candidate, val, stats, ref, ids)
            print(key, seed, scores, flush=True)
            report[key][seed] = scores
            if seed == seeds[0]:
                checks = evaluate(candidate, val, stats)
                payload = dict(ck, config=config, weights=candidate.state_dict(), validation=checks,
                               seed=seed, step=steps, training_steps=steps, head_steps=0,
                               initialization="frozen_template_v2", v2_sha256=parent_hash,
                               withdrawal=scores)
                torch.save(payload, dest/"final.pt")
                restored, stats2, saved = load_checkpoint(dest/"final.pt")
                assert all(torch.equal(v, saved["weights"][k]) for k,v in ck["weights"].items())
                assert measure(restored, val, stats2, ref, ids)[0] == scores
                (dest/"verified.json").write_text(json.dumps(
                    dict(v2_frozen=True, reload_verified=True, full=checks, withdrawal=scores), indent=2))
                del restored, saved, payload
            (out/"validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        del candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    if args.steps <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide positive steps and distinct seeds")
    run(args.run, args.steps, args.seeds)
