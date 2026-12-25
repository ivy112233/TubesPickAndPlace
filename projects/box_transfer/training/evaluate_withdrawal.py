"""Compare Y errors after temporal aggregation for every paired training seed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_withdrawal import CLEAR, HORIZON, RUN, V2, Y, adapt, clear_examples, fit, load_checkpoint, read_split


def ensemble_error(errors, ticks):
    # Every contributing chunk points at the same expert command at the given tick.
    # Its fixed TCP anchor cancels in the difference. Weight oldest queries first.
    if min(ticks) < HORIZON-1:
        raise ValueError("Expected a full history at the start of withdrawal")
    ages = np.arange(HORIZON-1, -1, -1)
    return np.average(errors[ticks[:, None]-ages, ages], axis=1,
                      weights=np.exp(-.01*np.arange(HORIZON)))


@torch.no_grad()
def score(model, stats, validation):
    errors = {}
    for trial, v in validation.items():
        frames = np.where(v["phase"][:, 0].cpu().numpy() == CLEAR)[0]
        pred = torch.cat([model.decode(v["q"][i:i+256], v["raw"][i:i+256], v["marker"][i:i+256])[0]
                          for i in range(0, len(v["q"]), 256)])
        dy = (pred[..., Y]*stats["action_std"][Y]+stats["action_mean"][Y]-v["expert"][..., Y])*1000
        errors[trial] = abs(ensemble_error(dy.cpu().numpy(), frames))
    return dict(mae_mm=float(np.concatenate(list(errors.values())).mean()),
                per_trial_mm={k: float(v.mean()) for k, v in errors.items()})


def check(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    settings = json.loads((out/"validation.json").read_text())
    model, stats, ck = load_checkpoint(V2/"act/best.pt")
    model.requires_grad_(False)
    validation = {i: read_split(RUN/"cache", [i]) for i in ck["validation_trials"]}
    training = adapt(read_split(RUN/"cache", ck["train_trials"]), model)
    batch = clear_examples(model, stats, training)
    results = {"V2": score(model, stats, validation)}
    del model, ck, training
    for key in ("V3-A", "V3-B"):
        results[key] = {}
        model, stats, ck = load_checkpoint(out/key/"act/final.pt")
        model.requires_grad_(False)
        for seed in settings["seeds"]:
            # Only the first seed has a saved checkpoint. Refit the other small heads.
            if seed != ck["seed"]:
                fit(model, batch, key == "V3-B", seed, settings["steps"])
            results[key][seed] = score(model, stats, validation)
        del model, ck
    print(results)
    (out/"temporal.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    check(parser.parse_args().run)
