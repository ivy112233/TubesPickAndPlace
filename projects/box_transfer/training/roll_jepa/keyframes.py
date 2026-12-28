"""Training-only out-of-fold action prediction error (Wen et al., ICML 2021)."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.diagnostics import configure_logging
from .inputs import HORIZON
from .prepare import PROJECT, SOURCES, sha256
from .train import split

DESIGN = Path(__file__).with_name("e1_design.json")
PROTOCOL = json.loads(DESIGN.read_text())
E0 = PROJECT / PROTOCOL["E0"]


def examples(action, history):
    """Only a[t-history:t] predicts a[t]. Never build histories across episodes."""
    if action.ndim != 2 or action.shape[1] != 7 or not 0 < history < len(action):
        raise ValueError("Invalid action history")
    x = action.unfold(0, history, 1)[:-1].transpose(1, 2).flatten(1)
    return x, action[history:]


def crossfit(actions, cfg, logger):
    """Return chronological squared errors for every eligible frame and fold metadata."""
    ids = sorted(actions)
    if len(ids) < cfg["folds"] or cfg["folds"] < 2:
        raise ValueError("Need at least two nonempty folds")
    order = np.random.default_rng(cfg["seed"]).permutation(ids)
    scores, records = {}, []
    for i, group in enumerate(np.array_split(order, cfg["folds"])):
        held = sorted(group.tolist())
        fit = [t for t in ids if t not in held]
        pool = torch.cat([actions[t] for t in fit])
        mean, std = pool.mean(0), pool.std(0, unbiased=False).clamp_min(1e-5)

        def pair(trial):
            return examples((actions[trial] - mean) / std, cfg["history"])

        x, y = [torch.cat(v) for v in zip(*(pair(t) for t in fit))]
        seed = cfg["seed"] + i
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], cfg["hidden"]), nn.ReLU(),
                              nn.Linear(cfg["hidden"], 7))
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        for _ in range(cfg["epochs"]):
            for idx in torch.randperm(len(y)).split(cfg["batch"]):
                opt.zero_grad(set_to_none=True)
                loss = (model(x[idx]) - y[idx]).square().mean()
                loss.backward()
                opt.step()
        with torch.inference_mode():
            for t in held:
                inputs, target = pair(t)
                errors = (model(inputs) - target).square().sum(1)
                if not torch.isfinite(errors).all():
                    raise ValueError(f"Non-finite APE on {t}")
                scores[t] = errors.numpy()
        records.append(dict(seed=seed, fit=fit, held=held, mean=mean.tolist(), std=std.tolist()))
        logger.info("APE fold %d | fit %d | score %s", i + 1, len(fit), held)
    return scores, records


def step_weights(scores, cfg):
    """Global rank per task/split. Invalid history is never upweighted."""
    ids = sorted(scores)
    flat = np.concatenate([scores[t] for t in ids])
    if not np.isfinite(flat).all() or not 0 < cfg["percent"] < 100 or cfg["weight"] <= 1:
        raise ValueError("Invalid keyframe scores or protocol")
    k = len(flat) * cfg["percent"] // 100
    selected = np.argsort(-flat, kind="stable")[:k]
    weights = np.ones(len(flat), dtype=np.float32)
    weights[selected] = cfg["weight"]
    rng = np.random.default_rng(cfg["seed"])
    start, arrays = 0, {}
    for t in ids:
        w = weights[start:start+len(scores[t])]
        start += len(w)
        prefix = np.ones(cfg["history"], dtype=np.float32)
        arrays[f"ape_{t}"] = np.r_[np.zeros_like(prefix), scores[t]]
        arrays[f"E1_{t}"] = np.r_[prefix, w]
        arrays[f"shuffle_{t}"] = np.r_[prefix, rng.permutation(w)]
    return arrays


def chunk_weights(weight):
    """Assign a timestamp the same importance in all overlapping chunks."""
    return torch.nn.functional.pad(weight, (0, HORIZON-1)).unfold(0, HORIZON, 1)


def folder(run, task, full):
    return run / "ape" / task / ("full50" if full else "train45")


def prepare(run, task, full, logger):
    ids, validation = split(task, full)
    cache = E0 / "cache" / task
    meta = cache / "manifest.json"
    index = json.loads(meta.read_text())
    tag = "full50_42" if full else "roll_42"
    baseline = json.loads((E0 / task / tag / "protocol.json").read_text())
    if (baseline["manifest_sha256"] != sha256(meta) or baseline["train_trials"] != ids
            or baseline["validation_trials"] != validation):
        raise ValueError("E0 data changed")
    out = folder(run, task, full)
    out.mkdir(parents=True, exist_ok=False)
    actions = {}
    for t in ids:
        path = cache / f"{t:02d}.pt"
        if sha256(path) != index["episodes"][t-1]["cache_sha256"]:
            raise ValueError(f"Cache mismatch: {path}")
        # A relative target at offset >0 also encodes future expert actions.
        actions[t] = torch.load(path, weights_only=True, map_location="cpu")["y"][:, 0].clone()
    cfg = PROTOCOL["ape"]
    logger.info("%s | %d trials | %s", task, len(ids), out)
    scores, folds = crossfit(actions, cfg, logger)
    arrays = step_weights(scores, cfg)
    dest = out / "frames.npz"
    np.savez_compressed(dest, **arrays)
    record = dict(task=task, train_trials=ids, validation_trials=validation, folds=folds,
                  config=cfg, manifest_sha256=sha256(meta), design_sha256=sha256(DESIGN),
                  code_sha256=sha256(Path(__file__)), weights_sha256=sha256(dest),
                  frames={t: len(actions[t]) for t in ids},
                  selected={t: int((arrays[f"E1_{t}"] > 1).sum()) for t in ids})
    (out / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def load_weights(run, task, full, variant, data):
    root = folder(run, task, full)
    fname = root / "frames.npz"
    record = json.loads((root / "summary.json").read_text())
    ids, held = split(task, full)
    if (record["task"] != task or record["train_trials"] != ids or record["validation_trials"] != held
            or record["design_sha256"] != sha256(DESIGN) or record["code_sha256"] != sha256(Path(__file__))
            or record["manifest_sha256"] != sha256(E0 / "cache" / task / "manifest.json")
            or record["weights_sha256"] != sha256(fname)):
        raise ValueError("APE provenance mismatch")
    with np.load(fname) as arrays:
        weights = torch.cat([chunk_weights(torch.from_numpy(arrays[f"{variant}_{t}"])) for t in ids])
    weights = weights.to(data["valid"].device)
    if not torch.equal(weights > 0, data["valid"]):
        raise ValueError("APE and trajectory boundaries disagree")
    return weights, record["weights_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(3)
    args.run.mkdir(parents=True, exist_ok=False)
    (args.run / "design.json").write_bytes(DESIGN.read_bytes())
    for task in SOURCES:
        for full in (False, True):
            prepare(args.run, task, full, logger)


if __name__ == "__main__":
    main()
