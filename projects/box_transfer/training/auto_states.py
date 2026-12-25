"""Fit independent weak-limit HDP-HSMM chains without an expert phase count."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from discover_states import SEEDS, motion, tcp_motion
from discovery_data import HZ, TRAIN, VALID, records
from hdp_hsmm import chain, counts

METHODS = ("motion", "tcp", "svtcn", "m2v")
DEFAULT_SOURCE = Path("output/placement_policies/20261215_state_discovery")


def representation(source, data, method, seed, digest):
    if method in ("motion", "tcp"):
        transform = motion if method == "motion" else tcp_motion
        return {i: transform(q) for i, q in data.items()}
    # Reuse the projection only. No fixed-K HSMM or decoded path is loaded.
    folder = source / method / str(seed)
    meta = json.loads((folder / "protocol.json").read_text())
    if (meta["audit"] != digest or meta["train"] != list(TRAIN) or meta["validation"] != list(VALID)
            or meta["hz"] != HZ or meta["method"] != method or meta["seed"] != seed
            or meta["supervised"] != (method == "m2v")):
        raise ValueError(f"Unexpected projection metadata in {folder}")
    net = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, 32))
    net.load_state_dict(torch.load(folder / "projection.pt", map_location="cpu", weights_only=True))
    net.eval()
    result = {}
    with torch.no_grad(), np.load(folder / "transform.npz") as f:
        for i, x in data.items():
            v = (x-f["visual_mean"])/f["visual_scale"]
            z = nn.functional.normalize(net(torch.tensor(v, dtype=torch.float32)), dim=1).numpy()
            result[i] = (z-f["pca_mean"]) @ f["components"].T
    return result


def prepare(args, digest):
    for method in args.methods:
        key = "q" if method in ("motion", "tcp") else "visual"
        data = {}
        for i in TRAIN + VALID:
            with np.load(args.source / "observations" / f"{i}.npz") as f:
                if str(f["audit"]) != digest or f["hz"] != HZ:
                    raise ValueError(f"Observation mismatch for {i}")
                data[i] = f[key]
        for seed in args.seeds:
            x = representation(args.source, data, method, seed, digest)
            x = {i: seq[::args.stride].astype(float) for i, seq in x.items()}
            scaler = StandardScaler().fit(np.concatenate([x[i] for i in TRAIN]))
            folder = args.run / method / str(seed)
            folder.mkdir(parents=True)
            np.savez(folder / "features.npz", mean=scaler.mean_, scale=scaler.scale_,
                     **{str(i): scaler.transform(seq) for i, seq in x.items()})


def representative(samples):
    """Training-only medoid among draws with the most frequent occupied count."""
    ks = [sample[0] for sample in samples]
    mode = max(sorted(set(ks)), key=ks.count)
    candidates = [s for s in samples if s[0] == mode]
    # Bound pairwise comparisons for long chains.
    pool = [candidates[i] for i in np.linspace(0, len(candidates)-1, min(len(candidates), 15), dtype=int)]
    return max(pool, key=lambda s: sum(adjusted_rand_score(s[3], r[3]) for r in pool))


def train_one(folder, limit, seed, steps, alpha, gamma):
    dest = folder / str(limit)
    dest.mkdir()
    with np.load(folder / "features.npz") as f:
        seq = [f[str(i)] for i in TRAIN]
    history, samples = [], []
    for step, (model, z, ll) in enumerate(chain(seq, limit, seed, steps, alpha, gamma), 1):
        flat = np.concatenate(z)
        k = len(np.unique(flat))
        history.append((step, k, ll, counts(z, limit).sum()/len(z)))
        if step > steps//2:
            samples.append((k, step, model, flat))
    k, step, model, flat = representative(samples)
    np.savez(dest / "draw.npz", **asdict(model), occupied=k, step=step, train_path=flat)
    np.savetxt(dest / "trace.csv", history, delimiter=",", fmt=["%d", "%d", "%.8f", "%.5f"],
               header="step,occupied,train_logprob,mean_segments", comments="")
    # Validation observations become available to the decoder after selecting the draw.
    with np.load(folder / "features.npz") as f:
        paths = {str(i): model.decode(f[str(i)]) for i in TRAIN + VALID}
    np.savez_compressed(dest / "paths.npz", **paths)
    return folder.parent.name, limit, seed, k, step


def train(args):
    if args.steps < 2 or min(args.alpha, args.gamma) <= 0 or min(args.limits) < 2:
        raise ValueError("Invalid sampler settings")
    _, digest = records()
    args.run.mkdir(parents=True, exist_ok=False)
    meta = dict(vars(args), train=TRAIN, validation=VALID, hz=HZ/args.stride,
                audit=digest, burn_in=args.steps//2)
    (args.run / "protocol.json").write_text(json.dumps(meta, indent=2, default=str))
    prepare(args, digest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_one, args.run / method / str(seed), limit, seed,
                            args.steps, args.alpha, args.gamma)
                for method in args.methods for limit in args.limits for seed in args.seeds]
        for job in jobs:
            print(*job.result(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    p.add_argument("--limits", type=int, nargs="+", default=[32, 64])
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--stride", type=int, choices=(1, 2), default=2)
    p.add_argument("--alpha", type=float, default=6.)
    p.add_argument("--gamma", type=float, default=6.)
    p.add_argument("--workers", type=int, default=2)
    train(p.parse_args())
