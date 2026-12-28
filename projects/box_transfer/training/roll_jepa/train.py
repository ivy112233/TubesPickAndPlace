"""Fixed-budget fitting. No validation score is read by the optimizer or used for selection."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import cv2
import h5py
import numpy as np
import scipy
import torch
import torchvision

from common.diagnostics import configure_logging
from relative_tcp import SPEC
from .inputs import HORIZON, LAGS, SpatialFeatures, WEIGHTS, WEIGHTS_SHA
from .model import BLOCK, WIDTH, Policy, Predictor, losses
from .prepare import SOURCES, manifest, sha256

SEEDS = (42, 43, 44)
VARIANTS = ("roll", "no_future", "full50")
BATCH = 128
PEAK_LR = 0.0007
WEIGHT_DECAY = 0.01


def split(task, full):
    _, rows, held = manifest(task)
    validation = [] if full else held
    return [r["trial"] for r in rows if r["trial"] not in validation], validation


def windows(y):
    """Pair within one episode. t+h must exist, with at least one valid action."""
    n = len(y)
    anchors = torch.arange(n - HORIZON)
    valid = torch.arange(n)[:, None] + torch.arange(HORIZON) < n
    # Give rare gripper transitions a fixed 1/8 of the batch (training labels only).
    switches = (y[1:, 0, 6] - y[:-1, 0, 6]).abs().gt(.002).nonzero().flatten() + 1
    near = ((anchors[:, None] - switches).abs() <= 2 * HORIZON).any(1)
    return anchors, anchors[near], valid


def normalize(state, y, valid):
    """Per-offset statistics. Padded last commands carry no statistical weight."""
    mean = state.mean(0)
    scale = state.std(0, unbiased=False).clamp_min(1e-5)
    w = valid.unsqueeze(-1)
    count = w.sum(0)
    center = (y * w).sum(0) / count
    std = (((y - center).square() * w).sum(0) / count).sqrt().clamp_min(1e-5)
    return dict(state_mean=mean, state_std=scale, action_mean=center, action_std=std)


def dataset(cache, ids):
    source = json.loads((cache / "manifest.json").read_text())
    expected = SOURCES[cache.name]
    if (source["audit_sha256"] != expected[2] or source["validation"] != expected[1]
            or source["weights_sha256"] != WEIGHTS_SHA
            or source["inputs_sha256"] != sha256(Path(__file__).with_name("inputs.py"))
            or [r["trial"] for r in source["episodes"]] != list(range(1, 51))):
        raise ValueError("Unrecognized cache")
    parts = {k: [] for k in ("x", "state", "y", "valid", "anchors", "events")}
    offset = 0
    for trial in ids:
        path = cache / f"{trial:02d}.pt"
        if sha256(path) != source["episodes"][trial-1]["cache_sha256"]:
            raise ValueError(f"Cache hash mismatch: {path}")
        ep = torch.load(path, weights_only=True, map_location="cpu")
        anchors, events, valid = windows(ep["y"])
        for k in ("x", "state", "y"):
            parts[k].append(ep[k])
        parts["valid"].append(valid)
        parts["anchors"].append(offset + anchors)
        parts["events"].append(offset + events)
        offset += len(ep["y"])
    data = {k: torch.cat(v) for k, v in parts.items()}
    if not len(data["events"]):
        raise ValueError("No gripper transitions")
    stats = normalize(data["state"], data["y"], data["valid"])
    data["state"] = (data["state"] - stats["state_mean"]) / stats["state_std"]
    data["y"] = (data["y"] - stats["action_mean"]) / stats["action_std"]
    return {k: v.cuda() for k, v in data.items()}, stats


def sample(data, rng):
    def draw(key, count):
        pool = data[key]
        return pool[torch.randint(len(pool), (count,), device=pool.device, generator=rng)]
    t = torch.cat((draw("anchors", BATCH - BATCH//8), draw("events", BATCH//8)))
    indices = torch.cat((t, t + HORIZON))
    keys = ("x", "state", "y", "valid")
    if "weights" in data:
        keys += ("weights",)
    return [data[k][indices] for k in keys]


def schedule(step, steps):
    warmup = max(1, steps // 20)
    if step <= warmup:
        return PEAK_LR * step / warmup
    phase = (step - warmup) / (steps - warmup)
    return PEAK_LR * (.05 + .95 * .5 * (1 + math.cos(math.pi * phase)))


def fit(out, data, stats, config, logger):
    out.mkdir(parents=True, exist_ok=False)
    seed, steps = config["seed"], config["steps"]
    torch.manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    policy = Policy().cuda()
    predictor = None if config["variant"] == "no_future" else Predictor().cuda()
    params = list(policy.parameters())
    if predictor is not None:
        params.extend(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=WEIGHT_DECAY, fused=True)
    backbone = SpatialFeatures(WEIGHTS)
    config.update(optimized_parameters=sum(p.numel() for p in params),
                  inference_parameters=sum(p.numel() for m in (policy, backbone) for p in m.parameters()),
                  training_frames=len(data["y"]), pairs=len(data["anchors"]), near_switch=len(data["events"]))
    (out / "protocol.json").write_text(json.dumps(config, indent=2) + "\n")
    logger.info("%s | %d trials | %d pairs | %d updates", out, len(config["train_trials"]),
                config["pairs"], steps)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    sums = torch.zeros(4, device="cuda")
    last = 0
    with (out / "train.jsonl").open("x") as log:
        for step in range(1, steps + 1):
            lr = schedule(step, steps)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            now, later, future, z = losses(policy, predictor, *sample(data, rng))
            (now + later + future).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            sums += torch.stack((now.detach(), later.detach(), future.detach(), norm))
            if step in (1, 100, steps) or step % 250 == 0:
                a, b, c, g = (sums / (step-last)).tolist()
                row = dict(step=step, lr=lr, l1_now=a, l1_next=b, mse_future=c, grad_norm=g,
                           latent_std=z.detach().std(0).mean().item(), seconds=time.monotonic()-start)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                logger.info("%s | step %d | action %.5f + %.5f | latent %.6f | %.1f s",
                            out.name, step, a, b, c, row["seconds"])
                sums.zero_()
                last = step
    # Self-contained inference artifact. No dependency on a local pretrained file at replay.
    file = out / "policy.pt"
    torch.save(dict(config=config, stats=stats, policy=policy.cpu().state_dict(),
                    backbone=backbone.state_dict()), file)
    if predictor is not None:
        torch.save(predictor.cpu().state_dict(), out / "predictor.pt")
    info = dict(policy_sha256=sha256(file), seconds=time.monotonic()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), policy_bytes=file.stat().st_size)
    (out / "complete.json").write_text(json.dumps(info, indent=2) + "\n")


def training_config(steps, module):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    return dict(method="Roll-JEPA small v1", horizon=HORIZON, block=BLOCK, width=WIDTH, lags=LAGS,
                  batch=BATCH, peak_lr=PEAK_LR, steps=steps, weight_decay=WEIGHT_DECAY,
                  action_spec=SPEC, fps=30, selection="fixed last step", python=sys.version,
                  command=shlex.join(["env", "PYTHONPATH="+os.environ["PYTHONPATH"], sys.executable,
                                      "-m", module, *sys.argv[1:]]),
                  torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  torchvision=str(torchvision.__version__), numpy=np.__version__, scipy=scipy.__version__,
                  h5py=h5py.__version__, cv2=cv2.__version__, backbone_sha256=WEIGHTS_SHA,
                  git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  code={f: sha256(Path(__file__).with_name(f)) for f in
                        ("train.py", "model.py", "inputs.py", "prepare.py")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    if args.steps < 1 or sha256(WEIGHTS) != WEIGHTS_SHA:
        parser.error("Check steps and ResNet weights")
    logger = configure_logging("tube_box_transfer", color=False)
    common = training_config(args.steps, "roll_jepa.train")
    for task in args.tasks:
        cache = args.run / "cache" / task
        for full in (False, True):
            variants = [v for v in args.variants if (v == "full50") == full]
            if not variants:
                continue
            ids, held = split(task, full)
            data, stats = dataset(cache, ids)
            for seed in args.seeds[:1] if full else args.seeds:
                for variant in variants:
                    config = dict(common, task=task, seed=seed, variant=variant, train_trials=ids,
                                  validation_trials=held, audit_sha256=SOURCES[task][2],
                                  manifest_sha256=sha256(cache / "manifest.json"))
                    fit(args.run / task / f"{variant}_{seed}", data, stats, config, logger)
            del data


if __name__ == "__main__":
    main()
