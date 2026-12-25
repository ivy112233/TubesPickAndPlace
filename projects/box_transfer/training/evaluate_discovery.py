"""Evaluate offline segmentation after training. Raw state IDs need no label mapping."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from discovery_data import EVENTS, HZ, TRAIN, VALID, records, reference
from discover_states import COUNTS, METHODS, SEEDS, SUPERVISED
from discovery_hsmm import runs


def boundaries(path):
    return np.flatnonzero(np.diff(path)) + 1


def matches(truth, prediction, tolerance):
    """One-to-one matches. Maximize count first, then minimize total absolute error."""
    delta = np.abs(truth[:, None] - prediction[None, :])
    penalty = (tolerance + 1) * (len(truth) + 1)
    ii, jj = linear_sum_assignment(np.where(delta <= tolerance, delta, penalty))
    good = delta[ii, jj] <= tolerance
    return ii[good], jj[good]


def scores(truth, paths):
    tp = fp = fn = 0
    hits = np.zeros(len(EVENTS)-1, int)
    for i in VALID:
        actual, pred = boundaries(truth[i]), boundaries(paths[i])
        ii, jj = matches(actual, pred, HZ//2)
        hits[ii] += 1
        tp += len(ii)
        fp += len(pred) - len(jj)
        fn += len(actual) - len(ii)
    ari = adjusted_rand_score(*[np.concatenate([xs[i] for i in VALID]) for xs in (truth, paths)])
    return dict(ari=ari, precision=tp/max(1, tp+fp), recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn),
                segments=(tp+fp)/len(VALID)+1, **dict(zip(EVENTS[1:], hits.tolist())))


def temporal_checks(model, hmm):
    """Compare training parameters to held-out HMM runs before explicit duration decoding."""
    durations, origin, dest, states = [], [], [], []
    for i in VALID:
        ids, lengths = runs(hmm[i])
        durations.extend(lengths)
        states.extend(ids)
        origin.extend(ids[:-1])
        dest.extend(ids[1:])
    train_edges = np.concatenate([runs(hmm[i])[0][1:] for i in TRAIN])
    pooled = np.concatenate([runs(hmm[i])[1] for i in TRAIN])
    mode = np.bincount(train_edges).argmax()
    estimate = model["transition"][origin].argmax(axis=1)
    return dict(next_acc=np.mean(estimate == np.asarray(dest)), mode_acc=np.mean(mode == np.asarray(dest)),
                duration_mae_s=np.abs(model["duration_mean"][states] - durations).mean()/HZ,
                pooled_mae_s=np.abs(np.mean(pooled) - durations).mean()/HZ)


def describe(model, paths, hmm, truth, meta):
    k = len(model["initial"])
    train = np.concatenate([paths[i] for i in TRAIN])
    val = np.concatenate([paths[i] for i in VALID])
    labels = np.concatenate([truth[i] for i in VALID])
    exits = np.bincount(np.concatenate([runs(hmm[i])[0][:-1] for i in TRAIN]), minlength=k)
    for j in range(k):
        counts = np.bincount(labels[val == j], minlength=len(EVENTS))
        yield dict(**meta, state=j, initial=model["initial"][j], train_fraction=np.mean(train == j),
                   validation_fraction=np.mean(val == j), train_runs=model["segment_counts"][j],
                   train_exits=exits[j],
                   mean_s=model["duration_mean"][j]/HZ, std_s=model["duration_std"][j]/HZ,
                   top_event=EVENTS[counts.argmax()] if counts.sum() else "",
                   purity=counts.max()/max(1, counts.sum()),
                   **{f"to_{s}": p if exits[j] else "" for s, p in enumerate(model["transition"][j])},
                   **{f"frames_{e}": c for e, c in zip(EVENTS, counts)})


def table(path, rows):
    with path.open("w", newline="") as f:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(run):
    rows, digest = records()
    truth = {}
    for i in TRAIN + VALID:
        with np.load(run / "observations" / f"{i}.npz") as f:
            truth[i] = reference(rows[i], f["times"])
    # Supervised clock baseline exploits the reproducible timing of the expert script.
    ticks = np.median([boundaries(truth[i]) for i in TRAIN], axis=0)
    clock = {i: np.searchsorted(ticks, np.arange(len(truth[i])), side="right") for i in VALID}
    baseline = scores(truth, clock)
    (run / "clock.json").write_text(json.dumps(dict(ticks=ticks.tolist(), **baseline), indent=2))
    print("clock", baseline)
    metrics, states, summary, segments, gaussians = [], [], [], [], []
    for method, k in itertools.product(METHODS, COUNTS):
        group, ids = [], []
        for seed in SEEDS:
            folder = run / method / str(seed)
            protocol = json.loads((folder / "protocol.json").read_text())
            if (protocol["audit"] != digest or protocol["train"] != list(TRAIN)
                    or protocol["validation"] != list(VALID) or protocol["hz"] != HZ
                    or protocol["method"] != method or protocol["seed"] != seed):
                raise ValueError(f"Inconsistent provenance for {folder}")
            with np.load(folder / f"model_{k}.npz") as f:
                model = dict(f)
            with np.load(folder / f"paths_{k}.npz") as f:
                hmm, hsmm = [{i: f[f"{name}_{i}"] for i in TRAIN + VALID} for name in ("hmm", "hsmm")]
            meta = dict(method=method, supervised=method in SUPERVISED, k=k, seed=seed)
            for name, paths in (("hmm", hmm), ("hsmm", hsmm)):
                row = dict(**meta, decoder=name, **scores(truth, paths))
                if name == "hsmm":
                    row.update(temporal_checks(model, hmm))
                metrics.append(row)
            group.append(dict(**metrics[-1], hmm_f1=metrics[-2]["f1"], hmm_ari=metrics[-2]["ari"]))
            ids.append(np.concatenate([hsmm[i] for i in VALID]))
            states.extend(describe(model, hsmm, hmm, truth, meta))
            if method == "motion":
                with np.load(folder / "transform.npz") as transform:
                    mu = model["means"] * transform["scale"] + transform["mean"]
                    sd = np.sqrt(model["covs"].diagonal(axis1=1, axis2=2)) * transform["scale"]
                names = [f"q{i}_rad" for i in range(1, 7)] + ["jaw_m"]
                names += [f"{name}_per_s" for name in names]
                for j in range(k):
                    gaussians.append(dict(**meta, state=j, **dict(zip(names, mu[j])),
                                          **{f"sd_{name}": v for name, v in zip(names, sd[j])}))
            for i in VALID:
                start = 0
                for s, length in zip(*runs(hsmm[i])):
                    segments.append(dict(**meta, trial=i, state=s, start_s=start/HZ,
                                         end_s=(start+length)/HZ, duration_s=length/HZ))
                    start += length
        stability = np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(ids, 2)])
        avg = dict(method=method, supervised=method in SUPERVISED, k=k, seed_ari=stability)
        for key in ("ari", "f1", "precision", "recall", "hmm_ari", "hmm_f1", "segments",
                    "next_acc", "mode_acc", "duration_mae_s", "pooled_mae_s", *EVENTS[1:]):
            avg[key] = np.mean([row[key] for row in group])
        for key in ("ari", "f1"):
            avg[key + "_sd"] = np.std([row[key] for row in group])
        summary.append(avg)
        print(method, k, *(round(avg[v], 3) for v in ("ari", "f1", "hmm_f1", "seed_ari",
                                                      "segments", "next_acc", "duration_mae_s")))
    for name, data in (("metrics", metrics), ("summary", summary), ("states", states),
                       ("segments", segments), ("motion_gaussians", gaussians)):
        table(run / f"{name}.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    evaluate(parser.parse_args().run)
