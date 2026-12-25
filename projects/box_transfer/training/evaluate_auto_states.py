"""Report occupied atoms, cross-chain agreement and held-out episode boundaries."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from discovery_data import HZ, TRAIN, VALID, records, reference
from discovery_hsmm import runs
from evaluate_discovery import scores, table
from hdp_hsmm import Draw, counts


def evaluate(run):
    spec = json.loads((run / "protocol.json").read_text())
    rows, digest = records()
    if (spec["audit"] != digest or spec["train"] != list(TRAIN) or spec["validation"] != list(VALID)
            or spec["hz"] * spec["stride"] != HZ):
        raise ValueError("Invalid protocol")
    truth = {}
    for i in VALID:
        with np.load(Path(spec["source"]) / "observations" / f"{i}.npz") as f:
            truth[i] = reference(rows[i], f["times"])

    metrics, states, segments, summary = [], [], [], []
    for method in spec["methods"]:
        for limit in spec["limits"]:
            train_labels, group = [], []
            for seed in spec["seeds"]:
                folder = run / method / str(seed) / str(limit)
                trace = np.loadtxt(folder / "trace.csv", delimiter=",", skiprows=1)
                ks = trace[spec["burn_in"]:, 1].astype(int)
                with np.load(folder / "draw.npz") as f:
                    k, step = int(f["occupied"]), int(f["step"])
                    draw = Draw(**{key: f[key] for key in Draw.__annotations__})
                    flat = f["train_path"]
                if (len(trace) != spec["steps"] or k != np.bincount(ks).argmax()
                        or k != len(np.unique(flat)) or trace[step-1, 1] != k):
                    raise ValueError(f"Inconsistent count in {folder}")
                with np.load(folder / "paths.npz") as f:
                    paths = {i: f[str(i)] for i in TRAIN + VALID}
                with np.load(folder.parent / "features.npz") as f:
                    for i in VALID:
                        np.testing.assert_array_equal(paths[i], draw.decode(f[str(i)]))
                train_labels.append(flat)
                z = np.split(flat, np.cumsum([len(paths[i]) for i in TRAIN])[:-1])
                edges = counts(z, limit)
                visits = edges.sum(axis=0)
                freq = np.bincount(flat, minlength=limit)
                coverage = np.sum([np.bincount(seq, minlength=limit) > 0 for seq in z], axis=0)
                common = int(np.sum(coverage > len(TRAIN)//2))
                # Map each 5 Hz prediction onto its two original 10 Hz ticks, including odd lengths.
                pred = {i: np.repeat(paths[i], spec["stride"])[:len(truth[i])] for i in VALID}
                meta = dict(method=method, limit=limit, seed=seed)
                row = dict(**meta, occupied=k, common=common, min_k=ks.min(), max_k=ks.max(),
                           cap_fraction=np.mean(ks == limit), selected_step=step,
                           validation_k=len(np.unique(np.concatenate(list(pred.values())))),
                           **scores(truth, pred))
                group.append(row)
                metrics.append(row)
                for s in np.flatnonzero(visits):
                    exits = edges[s].sum()
                    states.append(dict(**meta, state=s, train_episodes=coverage[s], visits=visits[s],
                                       fraction=freq[s]/len(flat), mean_s=(1+draw.rate[s])/spec["hz"],
                                       sd_s=np.sqrt(draw.rate[s])/spec["hz"], exits=exits,
                                       next_counts=json.dumps({str(j): int(edges[s, j])
                                                               for j in np.flatnonzero(edges[s])})))
                for i, path in pred.items():
                    start = 0
                    for state, length in zip(*runs(path)):
                        segments.append(dict(**meta, trial=i, state=state, start_s=start/HZ,
                                             end_s=(start+length)/HZ))
                        start += length
            aris = [adjusted_rand_score(a, b) for a, b in combinations(train_labels, 2)]
            avg = dict(method=method, limit=limit, occupied=" ".join(str(r["occupied"]) for r in group),
                       common=" ".join(str(r["common"]) for r in group),
                       train_agreement=np.mean(aris) if aris else None)
            for key in ("ari", "f1", "segments", "precision", "recall", "cap_fraction"):
                avg[key] = np.mean([r[key] for r in group])
            for event in ("open", "close", "push", "clear"):
                avg[event] = sum(r[event] for r in group)
            summary.append(avg)
            print(method, limit, avg["occupied"], "/", avg["common"], "ARI, F1, segments, push, clear",
                  *[round(avg[key], 3) for key in ("ari", "f1", "segments", "push", "clear")])
    for name, data in (("metrics", metrics), ("summary", summary), ("states", states), ("segments", segments)):
        table(run / f"{name}.csv", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    evaluate(p.parse_args().run)
