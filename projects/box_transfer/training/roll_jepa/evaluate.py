"""Dense paired replay of all original ACT validation trials, never the 50-trial refits."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from .inference import ReplayPolicy
from .metrics import score
from .prepare import SOURCES, manifest, sha256
from .train import SEEDS, split


def paired(a, b):
    """Exact percentile bootstrap over five paired episodes, averaging seeds first."""
    diff = np.mean(a, axis=0) - np.mean(b, axis=0)
    if diff.shape != (5,):
        raise ValueError("Expected five independent episode indices")
    indices = list(itertools.product(range(5), repeat=5))
    boot = diff[indices].mean(axis=1)
    return dict(mean=float(diff.mean()), ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                by_trial=diff.tolist())


def summarize(rows, held):
    result, matrices = {}, {}
    for model in ("act", "roll", "no_future", "hold"):
        selected = {(r["seed"], r["trial"]): r for r in rows if r["model"] == model}
        seeds = sorted({s for s, i in selected})
        keys = set(next(iter(selected.values()))) - {"model", "trial", "seed", "task", "sha256"}
        result[model] = {}
        matrices[model] = {}
        for k in sorted(keys):
            m = np.array([[selected[s, i][k] for i in held] for s in seeds], dtype=float)
            matrices[model][k] = m
            present = np.isfinite(m)
            # For missed crossings describe observed delays and report the denominator.
            by_seed = [float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None for x in m]
            result[model][k] = dict(mean=float(m[present].mean()) if present.any() else None,
                                    n=int(present.sum()), by_seed=by_seed,
                                    seed_sd=float(np.std(by_seed, ddof=1))
                                    if len(seeds) > 1 and present.all() else None)
    result["delta"] = {
        other: {key: paired(matrices["roll"][key], matrices[other][key])
                for key in ("xyz8_mm", "xyz8_p95_mm", "gripper8_mm", "so3_8_deg", "command_xyz_mm",
                            "command_push_y_mm", "event_xyz_mm", "push_end_y_mm")}
        for other in ("act", "no_future")}
    return result


@torch.inference_mode()
def infer(model, ep):
    state = ep["state"].to(model.device)
    x = ep["x"].to(model.device)
    pred, z = model.from_features(x, state)
    # Diagnostic only. Reuse frame 0 at all times, holding qpos history and goal fixed.
    frozen, _ = model.from_features(x[:1].expand_as(x), state)
    return pred.cpu().numpy(), frozen.cpu().numpy(), z.cpu().numpy()


def evaluate(run, task, act, device, logger):
    _, rows, held = manifest(task)
    cache = run / "cache" / task
    index = json.loads((cache / "manifest.json").read_text())
    if act["validation_trials"] != held or act["audit_sha256"] != index["audit_sha256"]:
        raise ValueError("ACT split/audit mismatch")
    records, episodes = [], {}
    by_id = {r["trial"]: r for r in rows}

    def measure(trial, pred):
        ep = episodes[trial]
        return score(task, by_id[trial], ep["time_ns"].numpy(), ep["y"].numpy(),
                     pred, ep["qpos"].numpy())

    for trial in held:
        path = cache / f"{trial:02d}.pt"
        meta = index["episodes"][trial-1]
        baseline = next(r for r in act["predictions"] if r["trial"] == trial)
        npy = run / "act" / task / baseline["path"]
        if (meta["hdf5_sha256"] != baseline["hdf5_sha256"] or sha256(path) != meta["cache_sha256"]
                or sha256(npy) != baseline["sha256"]):
            raise ValueError("ACT, cache or prediction fingerprint mismatch")
        ep = torch.load(path, map_location="cpu", weights_only=True)
        episodes[trial] = ep
        hold = np.zeros_like(ep["y"].numpy())
        hold[:, :, 6] = ep["qpos"].numpy()[:, 6:7]
        for label, pred in (("act", np.load(npy)[:, :16]), ("hold", hold)):
            records.append(dict(task=task, model=label, seed=act["seed"] if label == "act" else 0,
                                trial=trial, sha256=baseline["sha256"] if label == "act" else "",
                                **measure(trial, pred)))

    for variant in ("roll", "no_future"):
        for seed in SEEDS:
            folder = run / task / f"{variant}_{seed}"
            model = ReplayPolicy(folder / "policy.pt", task, device)
            cfg = model.config
            if (cfg["variant"] != variant or cfg["seed"] != seed or cfg["steps"] != 4000
                    or (cfg["train_trials"], cfg["validation_trials"]) != split(task, False)
                    or cfg["manifest_sha256"] != sha256(cache / "manifest.json")):
                raise ValueError("Unexpected model, trial split or data digest")
            output = folder / "predictions"
            output.mkdir(exist_ok=True)
            for trial, ep in episodes.items():
                pred, frozen, z = infer(model, ep)
                path = output / f"{trial:02d}.npy"
                np.save(path, pred, allow_pickle=False)
                stats = measure(trial, pred)
                static = measure(trial, frozen)
                records.append(dict(task=task, model=variant, seed=seed, trial=trial, sha256=sha256(path),
                                    **stats, static_rgb_xyz8_mm=static["xyz8_mm"],
                                    static_rgb_gripper8_mm=static["gripper8_mm"],
                                    latent_std=float(z.std(axis=0).mean()),
                                    static_rgb_drift_mm=float(np.linalg.norm(
                                        (pred[:, :8, :3] - frozen[:, :8, :3]) * 1000, axis=-1).mean())))
            logger.info("%s | %s | %d trajectories replayed", task, folder.name, len(episodes))
    return records, summarize(records, held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(4)
    run = args.run
    act = json.loads((run / "act/manifest.json").read_text())
    report = run / "report"
    report.mkdir(exist_ok=True)
    rows, summary = [], {}
    for task in SOURCES:
        records, summary[task] = evaluate(run, task, act[task], args.device, logger)
        rows.extend(records)
    with (report / "per_trial.csv").open("w") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (report / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    logger.info("Saved %d paired replay rows in %s", len(rows), report)


if __name__ == "__main__":
    main()
