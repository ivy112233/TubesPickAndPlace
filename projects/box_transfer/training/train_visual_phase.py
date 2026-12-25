"""Train and compare only single-frame phase classifiers. Keep V3-B's actions frozen."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from phase_data import RUN, PHASES, HORIZON
from train_phase_transition import frozen, read_split
from train_placement import CAMERAS
from visual_phase import VisualPhaseHead


def visual_split(cache, ids):
    # Same trial ordering as read_split, including the final partial chunk of each episode.
    parts = []
    for i in ids:
        maps = torch.load(cache/f"{i}.pt", map_location="cpu", weights_only=True)
        parts.append(maps.cuda())
    return torch.cat(parts)


def phase_head(settings):
    return VisualPhaseHead(**settings, state_dim=7, axes=7, horizon=HORIZON, classes=len(PHASES))


def load_data(cache, ids):
    data = read_split(RUN/"cache", ids)
    data["visual"] = visual_split(cache, ids)
    if len(data["visual"]) != len(data["q"]):
        raise ValueError("Cache length mismatch")
    return data


def fit(data, settings, seed, steps, batch_size):
    torch.manual_seed(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    head = phase_head(settings).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.0001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    labels = data["phase"]
    weights = torch.bincount(labels[:, 0]).float().rsqrt()
    weights /= weights.mean()
    n = len(head.cameras)
    losses = []
    for step in range(steps):
        idx = torch.randint(len(labels), (batch_size,), device="cuda", generator=gen)
        visual = data["visual"][idx, :n] if n else None
        logits = head(data["q"][idx], data["raw"][idx], visual)
        loss = F.cross_entropy(logits.flatten(0, 1), labels[idx].flatten(), weight=weights, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
        lr.step()
        losses.append(loss.detach())
    if not torch.isfinite(torch.stack(losses)).all():
        raise ValueError("Nonfinite loss")
    print("seed", seed, "last 100 CE", float(torch.stack(losses[-100:]).mean()), flush=True)
    return head.eval()


def train(run, steps, seeds):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model, stats, ck, digest = frozen()
    source = json.loads((run/"cache/source.json").read_text())
    if source != dict(parent_sha256=digest, cameras=list(CAMERAS), audit=ck["audit_sha256"]):
        raise ValueError("Incompatible visual cache")
    data = load_data(run/"cache", ck["train_trials"])
    grid = list(data["visual"].shape[2:])
    variants = {"control": (0, True), "V5-A": (1, False), "V5-B": (1, True), "V5-C": (2, True)}
    configs = {key: dict(cameras=list(CAMERAS[:n]), use_actions=actions, grid=grid)
               for key, (n, actions) in variants.items()}
    info = dict(parent_sha256=digest, configs=configs, steps=steps, seeds=seeds, batch=128,
                train_trials=ck["train_trials"], validation_trials=ck["validation_trials"])
    (run/"protocol.json").write_text(json.dumps(info, indent=2))
    print(len(data["q"]), grid, flush=True)
    for name, config in configs.items():
        print(name, flush=True)
        dest = run/name
        dest.mkdir(exist_ok=False)
        for seed in seeds:
            head = fit(data, config, seed, steps, info["batch"])
            state = {k: v.cpu() for k, v in head.state_dict().items()}
            torch.save(state, dest/f"head_{seed}.pt")
            if seed == seeds[0] and config["cameras"]:
                # Keep checkpoint self-contained for the standard single-model loader.
                weights = {k: v for k,v in ck["weights"].items() if not k.startswith("phase_head.")}
                weights.update({"phase_head."+k: v for k,v in state.items()})
                payload = {k:v for k,v in ck.items() if k not in ("validation","withdrawal")}
                payload.update(config=dict(ck["config"], visual_phase=config), weights=weights,
                               seed=seed, step=steps, training_steps=steps, head_steps=steps,
                               initialization="frozen_v3b", v3b_sha256=digest)
                torch.save(payload, dest/"final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    args = parser.parse_args()
    if args.steps <= 0 or len(set(args.seeds)) != len(args.seeds) or (args.run/"protocol.json").exists():
        parser.error("Use a fresh training directory, positive steps and unique seeds")
    train(args.run, args.steps, args.seeds)
