"""Matched current-frame and history-only experiments. No live controller connection."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from phase_data import RUN, HORIZON, PHASES, baseline_hash
from phase_transition import PhaseTransition, history_indices, observation
from train_phase_goal import read_split
from train_placement import load_checkpoint

V3 = RUN.parent / "20261214_template_act_v3"
PARENT = V3/"V3-B/act/final.pt"


def frozen():
    digest = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    model, stats, ck = load_checkpoint(PARENT)
    source = json.loads((RUN/"cache/source.json").read_text())
    if (digest != json.loads((V3/"replay.json").read_text())["V3-B"]["sha256"]
            or source != dict(parent=baseline_hash(), audit=ck["audit_sha256"],
                              phases=list(PHASES), horizon=HORIZON)
            or model.phases != PHASES or ck["validation_trials"] != [1,18,27,35,45]
            or sorted(ck["validation_trials"]+ck["train_trials"]) != list(range(1, 51))):
        raise ValueError("Unexpected baseline or split")
    return model.requires_grad_(False), stats, ck, digest


@torch.no_grad()
def features(model, data):
    result = []
    for i in range(0, len(data["q"]), 256):
        q, raw, marker = [data[k][i:i+256] for k in ("q", "raw", "marker")]
        goal, _, _, logits = model.heads(q, raw, marker)
        result.append(observation(q, raw, goal, logits))
    return torch.cat(result)


def train(out, steps, seeds, windows):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model, _, ck, digest = frozen()
    starts = []
    data = read_split(RUN/"cache", ck["train_trials"], starts)
    x, labels = features(model, data), data["phase"]
    weights = torch.bincount(labels[:, 0]).float().rsqrt()
    weights /= weights.mean()
    dimensions = dict(features=x.shape[1], classes=len(PHASES), horizon=HORIZON)
    info = dict(parent_sha256=digest, dimensions=dimensions, steps=steps, seeds=seeds, windows=windows,
                train_trials=ck["train_trials"], validation_trials=ck["validation_trials"], batch=128)
    out.mkdir(exist_ok=True, parents=True)
    (out/"protocol.json").write_text(json.dumps(info, indent=2))
    print("Train", x.shape, flush=True)
    for window in info["windows"]:
        history = history_indices(starts, len(x), window, x.device)
        for seed in seeds:
            torch.manual_seed(seed)
            head = PhaseTransition(**dimensions).cuda()
            opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.0001)
            lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
            generator = torch.Generator(device=x.device).manual_seed(seed)
            losses = []
            for step in range(1, steps+1):
                idx = torch.randint(len(x), (info["batch"],), device=x.device, generator=generator)
                pred = head(x[history[idx]])
                loss = F.cross_entropy(pred.flatten(0,1), labels[idx].flatten(), weight=weights,
                                       ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                opt.step()
                lr.step()
                losses.append(loss.detach())
                if step % 500 == 0 or step == steps:
                    avg = torch.stack(losses).mean()
                    if not torch.isfinite(avg):
                        raise ValueError("Nonfinite loss")
                    print(window, seed, step, float(avg), flush=True)
                    losses.clear()
            torch.save(dict(parent_sha256=digest, dimensions=dimensions, window=window,
                            seed=seed, weights=head.state_dict()), out/f"history{window}_{seed}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    parser.add_argument("--windows", type=int, nargs="+", default=[1,8,16,31])
    args = parser.parse_args()
    if (args.steps < 1 or min(args.windows) < 1 or len(set(args.windows)) != len(args.windows)
            or len(set(args.seeds)) != len(args.seeds) or args.run.joinpath("protocol.json").exists()):
        parser.error("Use a new directory, positive steps, distinct positive windows and unique seeds")
    train(args.run, args.steps, args.seeds, args.windows)
