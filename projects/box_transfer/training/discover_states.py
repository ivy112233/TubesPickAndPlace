"""Offline state discovery on complete placement episodes at their original speed."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn

from discovery_data import HZ, TRAIN, VALID, records, reference
from discovery_hsmm import fit

SEEDS = (42, 43, 44)
COUNTS = (4, 8, 12, 16)
METHODS = ("motion", "tcp", "pca", "svtcn", "pseudo", "m2v", "m2v_t")
SUPERVISED = ("m2v", "m2v_t")


def temporal_pairs(lengths, anchors, rng):
    """Sample offsets without ever borrowing a frame from another trial."""
    ends = np.cumsum(lengths)
    episode = np.searchsorted(ends, anchors, side="right")
    lo = np.r_[0, ends[:-1]][episode]
    hi = ends[episode]

    def sample(a, b):
        delta = rng.integers(a, b+1, size=anchors.shape)
        sign = rng.choice([-1, 1], size=anchors.shape)
        candidate = anchors + sign * delta
        return np.where((candidate >= lo) & (candidate < hi), candidate, anchors - sign*delta)

    if min(lengths) < 25:
        raise ValueError("svTCN needs at least 25 frames per episode")
    return sample(1, 6), sample(7, 12)


def label_triplets(labels, rng, steps, batch):
    groups = [np.flatnonzero(labels == v) for v in np.unique(labels)]
    classes = rng.integers(len(groups), size=(steps, batch))
    other = (classes + rng.integers(1, len(groups), size=classes.shape)) % len(groups)
    triples = np.empty((*classes.shape, 3), dtype=int)
    for i, group in enumerate(groups):
        if len(group) < 2:
            raise ValueError("Not enough positives")
        mask = classes == i
        a = rng.integers(len(group), size=mask.sum())
        p = (a + rng.integers(1, len(group), size=len(a))) % len(group)
        triples[mask, :2] = np.column_stack((group[a], group[p]))
        triples[other == i, 2] = rng.choice(group, size=(other == i).sum())
    return triples


def embedding(train, lengths, labels, folder, seed, temporal, steps=1000, batch=128):
    """Shared Siamese projection on frozen ImageNet features, unit length output."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = nn.Sequential(nn.Linear(train.shape[1], 256), nn.ReLU(), nn.Linear(256, 32)).to(device)
    x = torch.as_tensor(train, dtype=torch.float32, device=device)
    samples = []
    if temporal:
        a = rng.integers(len(x), size=(steps, batch))
        samples.append(np.stack((a, *temporal_pairs(lengths, a, rng)), axis=-1))
    if labels is not None:
        samples.append(label_triplets(labels, rng, steps, batch))
    batches = torch.as_tensor(np.concatenate(samples, axis=1), device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    losses = []
    for indices in batches:
        z = nn.functional.normalize(net(x[indices]), dim=-1)
        anchor, pos, neg = z.unbind(dim=1)
        loss = ((anchor-pos).square().sum(-1) - (anchor-neg).square().sum(-1) + .2).relu().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    torch.save(net.cpu().state_dict(), folder / "projection.pt")
    np.save(folder / "loss.npy", torch.stack(losses).cpu().numpy())
    return net.eval()


def motion(q):
    # Offline smoothing within one trial. No clock or future command features.
    smooth = gaussian_filter1d(q, sigma=1., axis=0)
    return np.column_stack((smooth, np.gradient(smooth, axis=0)*HZ))


def tcp_motion(q):
    from scipy.spatial.transform import Rotation
    from tube_box_transfer.motion.relative_tcp import tcp_poses

    xyz, quat = tcp_poses(q[:, :6])
    r = Rotation.from_quat(quat)
    omega = (r[1:] * r[:-1].inv()).as_rotvec() * HZ
    rates = np.column_stack((np.gradient(xyz, axis=0)*HZ, np.vstack((omega[0], omega)),
                             np.gradient(q[:, 6])*HZ))
    # Compress large excursions while preserving velocity signs in base_link.
    scales = np.array([.005]*3 + [.05]*3 + [.01])
    return np.column_stack((np.arcsinh(gaussian_filter1d(rates, 2., axis=0)/scales), q[:, 6]))


def features(data, method, folder, seed, labels=None):
    ids = TRAIN + VALID
    lengths = [len(data[i]["q"]) for i in ids]
    n = sum(lengths[:len(TRAIN)])
    params = {}
    if method in ("motion", "tcp"):
        transform = motion if method == "motion" else tcp_motion
        x = np.concatenate([transform(data[i]["q"]) for i in ids])
    else:
        visual = np.concatenate([data[i]["visual"] for i in ids])
        if method != "pca":
            scaler = StandardScaler().fit(visual[:n])
            visual = scaler.transform(visual)
            params.update(visual_mean=scaler.mean_, visual_scale=scaler.scale_)
            if method in SUPERVISED:
                rows, _ = records()
                labels = np.concatenate([reference(rows[i], data[i]["times"]) for i in TRAIN])
            net = embedding(visual[:n], lengths[:len(TRAIN)], labels, folder, seed, method != "m2v")
            with torch.no_grad():
                visual = nn.functional.normalize(net(torch.from_numpy(visual)), dim=1).numpy()
        pca = PCA(8, random_state=seed).fit(visual[:n])
        params.update(pca_mean=pca.mean_, components=pca.components_)
        x = pca.transform(visual)
    scale = StandardScaler().fit(x[:n])
    x = scale.transform(x.astype(float))
    np.savez(folder / "transform.npz", **params, mean=scale.mean_, scale=scale.scale_)
    return dict(zip(ids, np.split(x, np.cumsum(lengths)[:-1])))


def train(run, methods):
    _, digest = records()
    data = {}
    for i in TRAIN + VALID:
        with np.load(run / "observations" / f"{i}.npz") as f:
            if str(f["audit"]) != digest or f["hz"] != HZ:
                raise ValueError(f"Trial {i} cache mismatch")
            data[i] = {key: f[key] for key in ("times", "visual", "q")}
    for method in methods:
        for seed in SEEDS:
            folder = run / method / str(seed)
            folder.mkdir(parents=True, exist_ok=False)
            meta = dict(method=method, seed=seed, train=TRAIN, validation=VALID, audit=digest,
                        supervised=method in SUPERVISED, hz=HZ, counts=COUNTS)
            (folder / "protocol.json").write_text(json.dumps(meta, indent=2))
            if method != "pseudo":
                x = features(data, method, folder, seed)
            for k in COUNTS:
                if method == "pseudo":
                    # One self-training round, using only the matching train split.
                    source = run / "svtcn" / str(seed)
                    expected = json.loads(json.dumps(dict(meta, method="svtcn")))
                    if json.loads((source / "protocol.json").read_text()) != expected:
                        raise ValueError("Incompatible svTCN pseudo-labels")
                    with np.load(source / f"paths_{k}.npz") as paths:
                        pseudo = np.concatenate([paths[f"hsmm_{i}"] for i in TRAIN])
                    subdir = folder / str(k)
                    subdir.mkdir()
                    x = features(data, method, subdir, seed, pseudo)
                model = fit([x[i] for i in TRAIN], k, seed)
                np.savez(folder / f"model_{k}.npz", **asdict(model), transition=model.transition)
                paths = {f"{kind}_{i}": model.predict(seq, explicit=kind == "hsmm")
                         for kind in ("hmm", "hsmm") for i, seq in x.items()}
                np.savez_compressed(folder / f"paths_{k}.npz", **paths)
                print(method, seed, k, model.iterations, round(model.log_likelihood), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    train(args.run, args.methods)
