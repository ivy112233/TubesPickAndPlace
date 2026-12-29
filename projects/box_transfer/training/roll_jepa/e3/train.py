"""History-only E3 interventions on the frozen E2 budget and event weights."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from common.diagnostics import configure_logging
from ..e2.events import E0, load_weights
from ..inputs import LAGS, SpatialFeatures, WEIGHTS, WEIGHTS_SHA
from ..model import Policy, Predictor, losses
from ..prepare import PROJECT, SOURCES, sha256
from ..train import SEEDS, dataset, sample, schedule, split, training_config

DESIGN = Path(__file__).with_name("design.json")
PLAN = json.loads(DESIGN.read_text())
E2 = PROJECT / PLAN["baseline"]
GAP = ("E3-C", "C-random")
HISTORY, LONG = 12, 22  # qpos + xyz + goal, followed by 10 differences for each lag


def read_phase(run, task, full, ids, held, random_seed):
    path = run / "phase" / task / ("full50.npz" if full else "train45.npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    if (meta["train_trials"] != ids or meta["validation_trials"] != held
            or meta["code_sha256"] != sha256(DESIGN.with_name("phase.py"))
            or meta["sha256"] != sha256(path)):
        raise ValueError("Transition estimator or split has changed")
    chunks, offsets = [], {}
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {str(t) for t in ids}:
            raise ValueError("Unexpected phase trials")
        for t in ids:
            p = f[str(t)]
            if (p.ndim != 1 or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1):
                raise ValueError("Bad transition probability")
            if random_seed is not None:
                rng = np.random.default_rng([20261228, int(task == "pick"), t, random_seed])
                lag = int(rng.integers((len(p)+3)//4, 3*len(p)//4 + 1))
                p = np.roll(p, lag)
                offsets[str(t)] = lag
            chunks.append(torch.from_numpy(p))
    return torch.cat(chunks).float(), offsets, meta["sha256"]


def mask_history(state, rng, p):
    """One independent mask per query, never mask pose or goal center."""
    keep = torch.rand(len(state), 1, device=state.device, generator=rng) >= p
    return torch.cat((state[:, :HISTORY], state[:, HISTORY:] * keep), dim=1)


class GradientGuide:
    """Keep the exact forward linear map. Adjust only the historical columns of dL/dW."""
    def __init__(self):
        self.factor = None

    def __call__(self, layer, inputs, output):
        if self.factor is None:
            return output
        # The auxiliary term is zero in the forward pass. Its backward adds
        # (factor-1) * grad_out^T @ history, per sample. Bias is not scaled.
        history = F.linear(inputs[0][:, HISTORY:].detach(), layer.weight[:, HISTORY:])
        return output + (history - history.detach()) * (self.factor - 1.)


def reference(task, name, cfg):
    root = E2 / "models" / task / name
    base = json.loads((root / "protocol.json").read_text())
    keys = ("task", "seed", "variant", "train_trials", "validation_trials", "batch", "steps",
            "peak_lr", "weight_decay", "manifest_sha256", "audit_sha256", "events_sha256",
            "backbone_sha256", "selection", "width", "horizon", "block", "fps", "action_spec")
    digest = sha256(root / "policy.pt")
    if (base["experiment"] != "E2" or any(base[k] != cfg[k] for k in keys)
            or any(base["code"][name] != cfg["code"][name] for name in
                   ("train.py", "model.py", "inputs.py", "prepare.py", "e2/events.py"))
            or digest != json.loads((root / "complete.json").read_text())["policy_sha256"]):
        raise ValueError(f"E2 reference changed: {root}")
    return digest


def fit(out, data, stats, cfg, logger):
    """Follow train.fit, keeping the E2 sources and archived hashes intact."""
    label, seed, steps = cfg["experiment"], cfg["seed"], cfg["steps"]
    torch.manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    mask_rng = torch.Generator(device="cuda").manual_seed(100000 + seed)
    policy, predictor = Policy().cuda(), Predictor().cuda()
    guide = GradientGuide()
    if label in GAP:
        policy.state[0].register_forward_hook(guide)
    if label == "E3-A":
        with torch.no_grad():
            policy.state[0].weight[:, LONG:].zero_()
    params = list(policy.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["peak_lr"], weight_decay=cfg["weight_decay"], fused=True)
    backbone = SpatialFeatures(WEIGHTS)
    cfg.update(optimized_parameters=sum(p.numel() for p in params),
               inference_parameters=sum(p.numel() for m in (policy, backbone) for p in m.parameters()),
               training_frames=len(data["y"]), pairs=len(data["anchors"]), near_switch=len(data["events"]))
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol.json").write_text(json.dumps(cfg, indent=2) + "\n")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    sums, last = torch.zeros(4, device="cuda"), 0
    logger.info("%s | %d trials | %d updates", out, len(cfg["train_trials"]), steps)
    with (out / "train.jsonl").open("x") as log:
        for step in range(1, steps + 1):
            lr = schedule(step, steps)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            x, state, actions, valid, weights = sample(data, rng)
            if label == "E3-A":
                state[:, LONG:] = 0.
            elif label == "E3-B":
                state = mask_history(state, mask_rng, PLAN["mask_probability"])
            elif label in GAP:
                state, rho = state[:, :-1].contiguous(), state[:, -1:]
                guide.factor = PLAN["gap_lambda"] * (1.-rho) if step <= PLAN["gap_steps"] else None
            else:
                raise ValueError(label)
            now, later, future, z = losses(policy, predictor, x, state, actions, valid, weights)
            (now + later + future).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            sums += torch.stack((now.detach(), later.detach(), future.detach(), norm))
            if step in (1, 100, steps) or step % 250 == 0:
                a, b, c, g = (sums / (step-last)).tolist()
                record = dict(step=step, lr=lr, l1_now=a, l1_next=b, mse_future=c, grad_norm=g,
                              latent_std=z.detach().std(0).mean().item(), seconds=time.monotonic()-start)
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                sums.zero_()
                last = step
    if label == "E3-A" and torch.count_nonzero(policy.state[0].weight[:, LONG:]):
        raise ValueError("Long history still active")
    path = out / "policy.pt"
    torch.save(dict(config=cfg, stats=stats, policy=policy.cpu().state_dict(),
                    backbone=backbone.state_dict()), path)
    torch.save(predictor.cpu().state_dict(), out / "predictor.pt")
    info = dict(policy_sha256=sha256(path), seconds=time.monotonic()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), policy_bytes=path.stat().st_size)
    (out / "complete.json").write_text(json.dumps(info, indent=2) + "\n")
    logger.info("%s | %d steps complete | %.1f s", out, steps, info["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("label", choices=PLAN["variants"])
    args = parser.parse_args()
    if sha256(args.run / "design.json") != sha256(DESIGN) or sha256(WEIGHTS) != WEIGHTS_SHA or tuple(LAGS) != (4,16):
        parser.error("Design, history layout or backbone changed")
    logger = configure_logging("tube_box_transfer", color=False)
    label = args.label
    common = training_config(4000, "roll_jepa.e3.train")
    code = ["e3/train.py", "e2/events.py", "keyframes.py"]
    if label in GAP:
        code.append("e3/phase.py")
    common["code"].update({p: sha256(DESIGN.parents[1] / p) for p in code})
    common.update(experiment=label, design_sha256=sha256(DESIGN))
    for task in SOURCES:
        cache = E0 / "cache" / task
        for full in ([False] if label == "C-random" else [False, True]):
            ids, held = split(task, full)
            data, stats = dataset(cache, ids)
            data["weights"], digest = load_weights(E2, task, full, data["valid"])
            variant = "full50" if full else "roll"
            for seed in SEEDS[:1] if full else SEEDS:
                name = f"{variant}_{seed}"
                cfg = dict(common, task=task, seed=seed, variant=variant, train_trials=ids,
                           validation_trials=held, audit_sha256=SOURCES[task][2],
                           manifest_sha256=sha256(cache / "manifest.json"), events_sha256=digest)
                cfg["e2_sha256"] = reference(task, name, cfg)
                current = data
                if label in GAP:
                    rho, offsets, phase_hash = read_phase(args.run, task, full, ids, held,
                                                        seed if label == "C-random" else None)
                    if len(rho) != len(data["state"]):
                        raise ValueError("Incorrect number of training ticks")
                    cfg.update(phase_sha256=phase_hash, circular_offsets=offsets)
                    current = dict(data, state=torch.cat((data["state"], rho.cuda()[:, None]), dim=1))
                fit(args.run / "models" / label / task / name, current, stats, cfg, logger)
                del current
            del data


if __name__ == "__main__":
    main()
