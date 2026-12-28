"""Fit E1 and the within-episode shuffled control under the frozen E0 budget."""
import argparse
import json
from pathlib import Path

from common.diagnostics import configure_logging
from .inputs import WEIGHTS, WEIGHTS_SHA
from .keyframes import DESIGN, E0, load_weights
from .prepare import SOURCES, sha256
from .train import SEEDS, dataset, fit, split, training_config


def reference(task, name, cfg):
    folder = E0 / task / name
    before = json.loads((folder / "protocol.json").read_text())
    keys = ("task", "seed", "variant", "train_trials", "validation_trials", "steps", "batch",
            "peak_lr", "weight_decay", "horizon", "block", "width", "lags", "fps", "selection",
            "action_spec", "manifest_sha256", "audit_sha256", "backbone_sha256")
    mismatches = [k for k in keys if before[k] != json.loads(json.dumps(cfg[k]))]
    digest = sha256(folder / "policy.pt")
    if mismatches or digest != json.loads((folder / "complete.json").read_text())["policy_sha256"]:
        raise ValueError(f"E0 checkpoint or protocol changed: {folder}, {mismatches}")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--placebo", action="store_true", help="Train only the shuffled-weight control")
    args = parser.parse_args()
    if sha256(args.run / "design.json") != sha256(DESIGN) or sha256(WEIGHTS) != WEIGHTS_SHA:
        parser.error("Protocol or backbone mismatch")
    experiment = "shuffle" if args.placebo else "E1"
    out = args.run / "placebo" if args.placebo else args.run
    logger = configure_logging("tube_box_transfer", color=False)
    common = training_config(4000, "roll_jepa.e1_train")
    common["code"].update({f: sha256(DESIGN.with_name(f)) for f in ("keyframes.py", "e1_train.py")})
    common.update(experiment=experiment, design_sha256=sha256(DESIGN))
    for task in SOURCES:
        cache = E0 / "cache" / task
        for full in ([False] if args.placebo else [False, True]):
            ids, held = split(task, full)
            data, stats = dataset(cache, ids)
            data["weights"], digest = load_weights(args.run, task, full, experiment, data)
            variant = "full50" if full else "roll"
            for seed in SEEDS[:1] if full else SEEDS:
                name = f"{variant}_{seed}"
                cfg = dict(common, task=task, seed=seed, variant=variant, train_trials=ids,
                           validation_trials=held, audit_sha256=SOURCES[task][2],
                           manifest_sha256=sha256(cache / "manifest.json"), ape_sha256=digest)
                cfg["e0_sha256"] = reference(task, name, cfg)
                fit(out / task / name, data, stats, cfg, logger)
            del data


if __name__ == "__main__":
    main()
