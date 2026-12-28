"""Reload both final refits, check causal replay parity and time single queries."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from common.diagnostics import configure_logging
from train_placement import CAMERAS, read_trial
from .inference import ReplayPolicy
from .inputs import HORIZON, LAGS
from .prepare import SOURCES, manifest, sha256


def measure(run, task, device, cache_root=None):
    folder = run / task / "full50_42"
    cache_dir = (cache_root or run / "cache") / task
    model = ReplayPolicy(folder / "policy.pt", task, device)
    cfg = model.config
    if (cfg["variant"] != "full50" or cfg["train_trials"] != list(range(1, 51))
            or cfg["validation_trials"] or cfg["steps"] != 4000
            or cfg["manifest_sha256"] != sha256(cache_dir / "manifest.json")):
        raise ValueError("Expected a complete refit")
    # Trial 2 is a training trial in both tasks. No accuracy is estimated here.
    root, rows, _ = manifest(task)
    row = next(r for r in rows if r["trial"] == 2)
    episode = read_trial(root / "episodes" / row["hdf5"])
    rgb = np.stack([episode[c] for c in CAMERAS], axis=1)
    cache = torch.load(cache_dir / "02.pt", map_location="cpu", weights_only=True)

    def query(t, raw):
        history = episode["qpos"][max(0, t - max(LAGS)):t+1]
        return model.predict(rgb[t], history, row["goal_xyxy"], row["source_size"], raw=raw)

    indices = np.linspace(0, len(rgb)-1, 64, dtype=int)
    replay = np.stack([query(t, True) for t in indices])
    reference = model.from_features(cache["x"][indices], cache["state"][indices])[0].cpu().numpy()
    diff = np.abs(replay - reference).max(axis=(0, 1))
    if not np.allclose(replay, reference, rtol=.001, atol=.0001):
        raise ValueError(f"Single-query and cached predictions diverged: {diff}")
    elapsed = []
    for t in np.linspace(0, len(rgb)-1, 256, dtype=int):
        start = time.perf_counter_ns()
        pred = query(t, False)  # contains a blocking device-to-host copy
        elapsed.append((time.perf_counter_ns() - start) * 1e-6)
        if pred.shape != (HORIZON, 7) or not np.all((pred[:, 6] >= 0) & (pred[:, 6] <= .09)):
            raise ValueError("Output dimensions or clipped width invalid")
    return dict(sha256=sha256(folder / "policy.pt"), trial=2, parity_queries=len(indices),
                max_abs_difference_m_rad_m=diff.tolist(), median_ms=float(np.median(elapsed)),
                p95_ms=float(np.percentile(elapsed, 95)), samples_ms=elapsed,
                device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                torch_threads=torch.get_num_threads(), parameters=cfg["inference_parameters"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cache-root", type=Path, help="Use the original cache for a paired experiment")
    args = parser.parse_args()
    torch.set_num_threads(3)
    logger = configure_logging("tube_box_transfer", color=False)
    result = {}
    for task in SOURCES:
        rec = result[task] = measure(args.run, task, args.device, args.cache_root)
        logger.info("%s %s | median %.3f ms | P95 %.3f ms", task, rec["device"],
                    rec["median_ms"], rec["p95_ms"])
    out = args.run / "report"
    out.mkdir(exist_ok=True)
    (out / f"verify_{args.device}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
