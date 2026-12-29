"""E2 optimizer and matched zero-initialized D455 inputs. No hardware."""
import argparse
import json
from pathlib import Path
import time

import torch

from common.diagnostics import configure_logging
from ..e2.events import E0, load_weights
from ..e3.train import reference
from ..inputs import SpatialFeatures, WEIGHTS, WEIGHTS_SHA
from ..model import Policy, Predictor, losses
from ..prepare import SOURCES, sha256
from ..train import SEEDS, PEAK_LR, WEIGHT_DECAY, dataset, sample, schedule, split, training_config
from .cache import DESIGN, E2, PLAN
from .data import expand, replace, manifest_path
from .features import ACTIVE


def fit(out, data, stats, config, logger):
    out.mkdir(parents=True, exist_ok=False)
    seed, steps = config["seed"], config["steps"]
    torch.manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    policy = expand(Policy()).cuda()
    predictor = Predictor().cuda()
    params = list(policy.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=WEIGHT_DECAY, fused=True)
    backbone = SpatialFeatures(WEIGHTS)
    config.update(optimized_parameters=sum(p.numel() for p in params),
                  inference_parameters=sum(p.numel() for m in (policy, backbone) for p in m.parameters()),
                  training_frames=len(data["y"]), pairs=len(data["anchors"]), near_switch=len(data["events"]))
    (out / "protocol.json").write_text(json.dumps(config, indent=2) + "\n")
    logger.info("%s | %d trials | %d pairs | %d updates", out, len(config["train_trials"]),
                config["pairs"], steps)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    sums = torch.zeros(4, device="cuda")
    last = 0
    with (out / "train.jsonl").open("x") as log:
        for step in range(1, steps + 1):
            lr = schedule(step, steps)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            now, later, future, z = losses(policy, predictor, *sample(data, rng))
            (now + later + future).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            sums += torch.stack((now.detach(), later.detach(), future.detach(), norm))
            if step in (1, 100, steps) or step % 250 == 0:
                a, b, c, g = (sums / (step-last)).tolist()
                row = dict(step=step, lr=lr, l1_now=a, l1_next=b, mse_future=c, grad_norm=g,
                           latent_std=z.detach().std(0).mean().item(), seconds=time.monotonic()-start)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                logger.info("%s | step %d | action %.5f + %.5f | latent %.6f | %.1f s",
                            out.name, step, a, b, c, row["seconds"])
                sums.zero_()
                last = step
    # Self-contained inference artifact. No dependency on a local pretrained file at replay.
    file = out / "policy.pt"
    torch.save(dict(config=config, stats=stats, policy=policy.cpu().state_dict(),
                    backbone=backbone.state_dict()), file)
    torch.save(predictor.cpu().state_dict(), out / "predictor.pt")
    info = dict(policy_sha256=sha256(file), seconds=time.monotonic()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), policy_bytes=file.stat().st_size)
    (out / "complete.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--labels", nargs="+", choices=list(ACTIVE), default=list(ACTIVE))
    parser.add_argument("--tasks", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--resume-complete", action="store_true", help="Skip only verified matching finished fits")
    args = parser.parse_args()
    run = args.run
    if (sha256(run/"design.json") != sha256(DESIGN) or sha256(WEIGHTS) != WEIGHTS_SHA
            or list(ACTIVE) != PLAN["variants"] or (run/"SHA256SUMS").exists()):
        parser.error("Run sealed, plan or backbone changed")
    logger = configure_logging("tube_box_transfer", color=False)
    common = training_config(4000, "roll_jepa.e4.train")
    code = ["e2/events.py", "keyframes.py", "e3/train.py", "e4/train.py", "e4/cache.py",
            "e4/tracker.py", "e4/features.py", "e4/data.py"]
    common["code"].update({p: sha256(DESIGN.parents[1]/p) for p in code})
    common["design_sha256"] = sha256(DESIGN)
    for task in args.tasks:
        cache = E0/"cache"/task
        for full in (False, True):
            labels = [m for m in args.labels if not full or m != "E4-0"]
            if not labels:
                continue
            ids, held = split(task, full)
            data, stats = dataset(cache, ids)
            extra = replace(run, task, ids, data, stats)
            data["weights"], digest = load_weights(E2, task, full, data["valid"])
            state = data.pop("state")
            variant = "full50" if full else "roll"
            for label in labels:
                active = extra.clone()
                active[:, ACTIVE[label]:] = 0
                data["state"] = torch.cat([state, active], dim=1)
                for seed in SEEDS[:1] if full else SEEDS:
                    name = f"{variant}_{seed}"
                    cfg = dict(common, experiment=label, task=task, seed=seed, variant=variant,
                               train_trials=ids, validation_trials=held, audit_sha256=SOURCES[task][2],
                               manifest_sha256=sha256(cache/"manifest.json"), events_sha256=digest,
                               camera_sha256=sha256(manifest_path(run, task)), active=ACTIVE[label])
                    cfg["e2_sha256"] = reference(task, name, cfg)
                    root = run/"models"/label/task/name
                    if args.resume_complete and (root/"complete.json").exists():
                        last = json.loads((root/"complete.json").read_text())
                        old = json.loads((root/"protocol.json").read_text())
                        if (sha256(root/"policy.pt") != last["policy_sha256"]
                                or any(old[k] != v for k,v in json.loads(json.dumps(cfg)).items()
                                       if k not in ("command",))):
                            raise ValueError(f"Resume mismatch: {root}")
                        continue
                    fit(root, data, stats, cfg, logger)
            del data, stats, state, extra, active


if __name__ == "__main__":
    main()
