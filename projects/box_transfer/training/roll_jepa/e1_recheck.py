"""Post-study reproducibility check of the unweighted path, never used for selection."""
import argparse
import json
from pathlib import Path

import torch

from common.diagnostics import configure_logging
from .e1_train import reference
from .keyframes import E0
from .prepare import SOURCES, sha256
from .train import dataset, fit, split, training_config


def compare(original, new):
    def tensors(folder):
        saved = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
        result = {key: saved[key] for key in ("stats", "policy", "backbone")}
        result["predictor"] = torch.load(folder / "predictor.pt", map_location="cpu", weights_only=True)
        return result

    a, b = tensors(original), tensors(new)
    result = {}
    for group in a:
        if a[group].keys() != b[group].keys():
            raise ValueError("Inconsistent model keys")
        pairs = [(v, b[group][k]) for k, v in a[group].items()]
        result[group] = dict(count=len(pairs), identical=sum(torch.equal(x, y) for x, y in pairs),
                             max_abs=max(float((x.double()-y.double()).abs().max()) for x, y in pairs))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    common = training_config(4000, "roll_jepa.e1_recheck")
    out = args.run / "e0_repeat"
    out.mkdir(exist_ok=False)
    results = {}
    for task in SOURCES:
        cache = E0 / "cache" / task
        ids, held = split(task, False)
        data, stats = dataset(cache, ids)
        cfg = dict(common, task=task, seed=42, variant="roll", train_trials=ids,
                   validation_trials=held, audit_sha256=SOURCES[task][2],
                   manifest_sha256=sha256(cache / "manifest.json"))
        reference(task, "roll_42", cfg)
        folder = out / task / "roll_42"
        fit(folder, data, stats, cfg, logger)
        del data
        results[task] = compare(E0 / task / "roll_42", folder)
        logger.info("%s | E0 repeat vs original | %s", task, results[task])
    (out / "parity.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
