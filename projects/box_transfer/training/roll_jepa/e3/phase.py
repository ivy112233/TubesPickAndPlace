"""Training-only, out-of-fold GAP phase indicators from measured robot motion."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from common.diagnostics import configure_logging
from tube_box_transfer.motion.relative_tcp import tcp_poses
from ..e2.events import E0
from ..prepare import SOURCES, sha256
from ..train import split

CONFIG = dict(seed=20261228, folds=3, grid=5, sigma_ticks=2, minimum_ticks=30,
              segments=dict(place=11, pick=13), alpha=1., beta=.002, hidden=32,
              epochs=16, batch=8, lr=.003, neighbor_bins=2, neighbor_weight=.25)


def motion(qpos, cfg):
    """Integrated spatial rotation vectors approximate additive angle differences."""
    xyz, quat = tcp_poses(qpos[:, :6])
    rot = Rotation.from_quat(quat)
    diff = np.column_stack((np.diff(xyz, axis=0), (rot[1:] * rot[:-1].inv()).as_rotvec(),
                            np.diff(qpos[:, 6])))
    if not np.isfinite(diff).all():
        raise ValueError("Nonfinite measured motion")
    smooth = gaussian_filter1d(diff, cfg["sigma_ticks"], axis=0, mode="nearest")
    grid = np.r_[np.arange(0, len(diff), cfg["grid"]), len(diff)]
    return grid, np.add.reduceat(smooth, grid[:-1], axis=0)


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)


def costs(delta, alpha, beta):
    """GAP Eq. 4 summed over [i,j), using prefix sums of normalized directions."""
    def ranges(x):
        s = np.vstack((np.zeros((1, x.shape[1])), x.cumsum(0)))
        return s[None, :, :] - s[:, None, :]

    result = 0.
    for x, scale in ((delta[:, :3], 1.), (delta[:, 3:6], alpha)):
        result -= scale * np.einsum("ijk,ijk->ij", unit(ranges(x)), ranges(unit(x)))
    grip = delta[:, 6:7]
    counts = ranges(np.sign(grip) == [-1, 0, 1])
    category = np.sign(ranges(grip)).astype(int) + 1
    return result - beta * np.take_along_axis(counts, category, axis=2)[:, :, 0]


def boundaries(grid, delta, segments, cfg):
    """Return the first motion-bin index of every segment except the first."""
    if len(grid) != len(delta)+1 or grid[-1] < cfg["minimum_ticks"] * segments:
        raise ValueError("Insufficient time for disjoint phases")
    cost = costs(delta, cfg["alpha"], cfg["beta"])
    cost[grid[None, :] - grid[:, None] < cfg["minimum_ticks"]] = np.inf
    best = np.full(len(grid), np.inf)
    best[0] = 0.
    parents = []
    for _ in range(segments):
        choices = best[:, None] + cost
        parents.append(choices.argmin(0))
        best = choices.min(0)
    if not np.isfinite(best[-1]):
        raise ValueError("No admissible segmentation on this grid")
    last = len(grid)-1
    result = []
    for prev in parents[:0:-1]:
        last = int(prev[last])
        result.append(last)
    return result[::-1]


def phase_targets(n, cuts, cfg):
    truth = torch.zeros(n)
    truth[cuts] = 1.
    distance = (torch.arange(n)[:, None] - torch.tensor(cuts)).abs().amin(1)
    weight = torch.ones(n)
    weight[(distance > 0) & (distance <= cfg["neighbor_bins"])] = cfg["neighbor_weight"]
    return truth, weight


def crossfit(records, cfg, logger):
    """Each bidirectional model only sees trajectories assigned to its training fold."""
    order = np.random.default_rng(cfg["seed"]).permutation(sorted(records))
    outputs, folds = {}, []
    for i, scores in enumerate(np.array_split(order, cfg["folds"])):
        held = sorted(scores.tolist())
        train = sorted(set(records) - set(held))
        if not held or not train:
            raise ValueError("Empty phase fold")
        seed = cfg["seed"] + i
        torch.manual_seed(seed)
        pool = torch.cat([records[t][1] for t in train])
        mean = pool.mean(0)
        std = pool.std(0, unbiased=False).clamp_min(1e-6)

        def features(t):
            return (records[t][1] - mean) / std

        inputs = pad_sequence([features(t) for t in train], batch_first=True)
        y, weight = [pad_sequence(v, batch_first=True) for v in zip(*(
            phase_targets(len(records[t][1]), records[t][2], cfg) for t in train))]
        positive = float((weight*(1-y)).sum() / (weight*y).sum())
        weight[y > 0] *= positive
        rnn = nn.LSTM(7, cfg["hidden"], bidirectional=True, batch_first=True)
        head = nn.Linear(2*cfg["hidden"], 1)
        opt = torch.optim.Adam([*rnn.parameters(), *head.parameters()], lr=cfg["lr"])

        def logits(x):
            return head(rnn(x)[0]).squeeze(-1)

        for _ in range(cfg["epochs"]):
            for group in torch.randperm(len(train)).split(cfg["batch"]):
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits(inputs[group]), y[group], weight[group], reduction="sum") / weight[group].sum()
                loss.backward()
                opt.step()
        with torch.inference_mode():
            for t in held:
                grid, _, _ = records[t]
                p = logits(features(t).unsqueeze(0))[0].sigmoid().numpy()
                rho = np.interp(np.arange(grid[-1]+1), grid[:-1], p).astype("f4")
                if not np.isfinite(rho).all():
                    raise ValueError("Nonfinite phase score")
                outputs[str(t)] = rho
        folds.append(dict(seed=seed, fit=train, held=held, mean=mean.tolist(), std=std.tolist(),
                          positive_weight=positive, last_batch_loss=float(loss.detach())))
        logger.info("CPD + BiLSTM | fold %d | fit %d | scored %d", i+1, len(train), len(held))
    return outputs, folds


def prepare(run, task, full, logger):
    ids, held = split(task, full)
    cache = E0 / "cache" / task
    manifest = json.loads((cache / "manifest.json").read_text())
    if manifest["validation"] != SOURCES[task][1] or manifest["audit_sha256"] != SOURCES[task][2]:
        raise ValueError("Invalid cache split")
    name = "full50" if full else "train45"
    dest = run / "phase" / task
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (name + ".npz")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    logger.info("GAP | %s | %s | %d trajectories", task, name, len(ids))
    records = {}
    for t in ids:
        file = cache / f"{t:02d}.pt"
        entry = manifest["episodes"][t-1]
        if entry["trial"] != t or entry["cache_sha256"] != sha256(file):
            raise ValueError(f"Cache mismatch: {file}")
        ep = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        grid, delta = motion(ep["qpos"].numpy(), CONFIG)
        if grid[-1]+1 != len(ep["y"]):
            raise ValueError("Different command and measurement lengths")
        cuts = boundaries(grid, delta, CONFIG["segments"][task], CONFIG)
        records[t] = (grid, torch.as_tensor(delta, dtype=torch.float32), cuts)
    outputs, folds = crossfit(records, CONFIG, logger)
    ends = {t: grid[cuts].tolist() for t, (grid, _, cuts) in records.items()}
    flat = np.concatenate(list(outputs.values()))
    peak = np.concatenate([outputs[str(t)][cuts] for t, cuts in ends.items()])
    with path.open("xb") as stream:
        np.savez_compressed(stream, **outputs)
    summary = dict(task=task, train_trials=ids, validation_trials=held, config=CONFIG, folds=folds,
                   method="https://arxiv.org/html/2602.12032v1#S4.SS2",
                   adaptations="Measured FK increments in m, spatial rotvec in rad, gripper width in m. "
                   "Gaussian smooth then sum on a 5-tick grid, include final shorter bin. "
                   "CPD Eq.4 uses additive rotation increments and zero cosine for zero vectors. "
                   "Fixed segment count. Out-of-fold offline one-layer BiLSTM on standardized increments. "
                   "Adam, right-padded masked BCE, balanced weighted mass per fit, adjacent negatives downweighted. "
                   "Scores are uncalibrated sigmoid values at bin starts interpolated linearly to 30 Hz. "
                   "Offline supervision only. No camera or robot inference dependency.",
                   transition_ticks=ends, frames=len(flat), mean=float(flat.mean()), std=float(flat.std()),
                   percentiles=np.percentile(flat, [5, 50, 95]).tolist(), mean_at_cuts=float(peak.mean()),
                   sha256=sha256(path), code_sha256=sha256(Path(__file__)),
                   manifest_sha256=sha256(cache / "manifest.json"))
    with path.with_suffix(".json").open("x") as stream:
        stream.write(json.dumps(summary, allow_nan=False, indent=2)+"\n")
    logger.info("%s %s | mean score %.3f | mean at CPD %.3f", task, name, flat.mean(), peak.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    logger = configure_logging("tube_box_transfer", color=False)
    for task in SOURCES:
        for full in (False, True):
            prepare(args.run, task, full, logger)


if __name__ == "__main__":
    main()
