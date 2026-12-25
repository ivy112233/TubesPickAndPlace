"""Cache frozen ACT inference on the audited demonstrations, without teacher forcing."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from joint_goal_act import BASELINE, PROJECT, labels, marker_features, progress_targets
from placement_matrix import BASE, MATRIX, ROOT
from relative_tcp import add_relative_chunks
from train_placement import ACT, act_inputs, load_checkpoint, make_batch, read_trial

RUN = ROOT / "20261214_phase_goal_act"
PHASES = ("carry", "open", "retreat_open", "square", "approach_face", "push", "clear",
          "wait_for_box_to_settle")
HORIZON = ACT["num_queries"]


def baseline_hash():
    return json.loads((MATRIX/"checkpoints.json").read_text())["relative_tcp_act"]["sha256"]


def phase_labels(record):
    row = labels(record)
    with (PROJECT/"datasets/place_on_table"/record["source"]/"stages.csv").open() as f:
        events = list(csv.DictReader(f))
    with h5py.File(BASE/"episodes"/record["hdf5"]) as f:
        times = f["time_ns"][:]
    names = [e["stage"] for e in events if e["stage"] in PHASES]
    stamps = [int(e["source_stamp_ns"]) for e in events if e["stage"] in PHASES]
    ticks = np.searchsorted(times, stamps)
    if (tuple(names) != PHASES or ticks[0] != 0 or ticks[-1] >= len(times)
            or np.any(np.diff(ticks) <= 0) or np.any(np.diff(times) <= 0)):
        raise ValueError(f"Unexpected stage alignment in {record['source']}: {ticks}")
    row["phase_ticks"] = dict(zip(names, ticks.tolist()))
    phase = np.searchsorted(ticks[1:], np.arange(len(times)), side="right")
    return row, phase


@torch.no_grad()
def prepare(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    audit = (BASE/"audit.json").read_bytes()
    records = json.loads(audit)["episodes"]
    if hashlib.sha256(BASELINE.read_bytes()).hexdigest() != baseline_hash():
        raise ValueError("Baseline digest mismatch")
    act, stats, meta = load_checkpoint(BASELINE)
    if (meta["audit_sha256"] != hashlib.sha256(audit).hexdigest()
            or meta["config"] != ACT or meta["action_representation"] != "relative_tcp"
            or meta["validation_trials"] != [1,18,27,35,45]
            or sorted(meta["train_trials"] + meta["validation_trials"]) != list(range(1,51))
            or sorted(r["trial"] for r in records) != list(range(1,51))):
        raise ValueError("Baseline, split or audit mismatch")
    cache = run/"cache"
    cache.mkdir(parents=True, exist_ok=False)
    rows = []
    for record in records:
        i = record["trial"]
        row, phase = phase_labels(record)
        rows.append(row)
        ep = read_trial(BASE/"episodes"/record["hdf5"])
        add_relative_chunks(ep, HORIZON)
        n = len(phase)
        future = np.arange(n)[:, None] + np.arange(HORIZON)
        blocks = []
        for start in range(0, n, 64):
            batch = make_batch({i:ep}, [(i,t) for t in range(start, min(start+64,n))], "act")
            q, images = act_inputs(batch, stats)
            blocks.append((q, marker_features(images[:,0]), act(q, images)))
        q, marker, raw = [torch.cat(xs).cpu() for xs in zip(*blocks)]
        if not all(torch.isfinite(x).all() for x in (raw, q, marker)):
            raise ValueError(f"Non-finite inputs for {i}")
        data = dict(q=q, marker=marker, raw=raw, target=torch.tensor(row["target_m"]).float().expand(n,-1),
                    expert=torch.from_numpy(ep["relative_chunks"]),
                    progress=torch.from_numpy(progress_targets(ep,row)),
                    phase=torch.from_numpy(np.where(future < n, phase[future.clip(max=n-1)], -100)))
        torch.save(data, cache/f"{i}.pt")
        print(f"cached {i}: {n} frames", flush=True)
    (run/"labels.json").write_text(json.dumps(rows, indent=2))
    (cache/"source.json").write_text(json.dumps(dict(audit=meta["audit_sha256"], parent=baseline_hash(),
                                                     phases=PHASES, horizon=HORIZON), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    prepare(parser.parse_args().run)
