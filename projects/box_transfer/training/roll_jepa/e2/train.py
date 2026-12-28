"""Fit E2 or its paired random-window control using the original E0 optimizer."""
import argparse
import json
from pathlib import Path

from common.diagnostics import configure_logging
from ..e1_train import reference
from ..inputs import WEIGHTS, WEIGHTS_SHA
from ..prepare import SOURCES, sha256
from ..train import SEEDS, dataset, fit, split, training_config
from .events import DESIGN, E0, E1, load_weights


def check_e1(task, name, cfg):
    root = E1 / task / name
    other = json.loads((root / "protocol.json").read_text())
    digest = sha256(root / "policy.pt")
    keys = ("task", "train_trials", "validation_trials", "variant", "steps", "batch", "seed",
            "peak_lr", "weight_decay", "audit_sha256", "e0_sha256", "manifest_sha256")
    if (other["experiment"] != "E1" or any(cfg[k] != other[k] for k in keys)
            or any(other["code"][k] != cfg["code"][k] for k in
                   ("train.py", "model.py", "inputs.py", "prepare.py"))
            or digest != json.loads((root / "complete.json").read_text())["policy_sha256"]):
        raise ValueError(f"Changed E1 reference or optimizer: {root}")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--control", action="store_true", help="Fit the matched random-window control")
    args = parser.parse_args()
    if sha256(args.run / "design.json") != sha256(DESIGN) or sha256(WEIGHTS) != WEIGHTS_SHA:
        parser.error("Study plan or backbone has changed")
    out = args.run / ("control" if args.control else "models")
    logger = configure_logging("tube_box_transfer", color=False)
    common = training_config(4000, "roll_jepa.e2.train")
    common["code"].update({name: sha256(DESIGN.parent.parent / name) for name in
                           ("e2/events.py", "e2/train.py", "keyframes.py", "e1_train.py")})
    common.update(experiment="random_window" if args.control else "E2", design_sha256=sha256(DESIGN))
    for task in SOURCES:
        cache = E0 / "cache" / task
        for full in ([False] if args.control else [False, True]):
            ids, held = split(task, full)
            data, stats = dataset(cache, ids)
            variant = "full50" if full else "roll"
            for seed in SEEDS[:1] if full else SEEDS:
                name = f"{variant}_{seed}"
                data["weights"], digest = load_weights(
                    args.run, task, full, data["valid"], seed if args.control else None)
                cfg = dict(common, task=task, seed=seed, variant=variant, train_trials=ids,
                           validation_trials=held, audit_sha256=SOURCES[task][2],
                           manifest_sha256=sha256(cache / "manifest.json"), events_sha256=digest)
                cfg["e0_sha256"] = reference(task, name, cfg)
                cfg["e1_sha256"] = check_e1(task, name, cfg)
                fit(out / task / name, data, stats, cfg, logger)
            del data


if __name__ == "__main__":
    main()
