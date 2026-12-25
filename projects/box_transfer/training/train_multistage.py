"""Train staged ACTs for 多阶段任务学习 V1/V2：FSM+ACT."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import torch

from phase_data import BASE, BASELINE, PROJECT, ROOT, baseline_hash, phase_labels
from relative_tcp import add_relative_chunks
from train_placement import ACT, CAMERAS, SIZE, read_trial, train

NAME = "多阶段任务学习 V1：FSM+ACT"
RUN = ROOT / "20261215_multistage_v1"
# Start event inclusive, next event exclusive. Open and clear belong to the FSM.
STAGES = {"carry": ("carry", "open"), "reposition": ("retreat_open", "push"),
          "push": ("push", "clear")}
HORIZON = ACT["num_queries"]
V2_NAME = "多阶段任务学习 V2：FSM+ACT"
V2_RUN = ROOT / "20261215_multistage_v2_retreat"
V2_STAGES = dict(carry=("carry", "close_command"), reposition=("close_command", "push"),
                 push=("push", "wait_for_box_to_settle"))


def stage_slice(ticks, name, stages=STAGES):
    start, stop = stages[name]
    # HDF5 observation t is paired with the command held at t+1. Keep both
    # timestamps strictly before the next event, including on the last chunk.
    # close_command already denotes a label index, so there is no extra shift.
    begin, end = ticks[start], ticks[stop] - (stop != "close_command")
    if begin < 0 or end - begin < 8:
        raise ValueError(f"Invalid {name} window {begin}:{end}")
    return slice(begin, end)


def stage_episode(episode, ticks, name, stages=STAGES):
    window = stage_slice(ticks, name, stages)
    if window.stop >= len(episode["action"]):
        raise ValueError("Stage outside episode")
    segment = {k: episode[k][window] for k in ("qpos", "action", *CAMERAS)}
    if len(segment["qpos"]) != window.stop - window.start or any(
            len(v) != len(segment["qpos"]) for v in segment.values()):
        raise ValueError("Inconsistent episode streams")
    add_relative_chunks(segment, HORIZON)
    if stages == V2_STAGES and name != "reposition":
        if name == "carry":
            opened = np.flatnonzero(segment["action"][:, 6] >= .070)
            if len(opened) < 5 or not np.all(np.diff(opened) == 1) or opened[-1] != len(segment["action"])-1:
                raise ValueError("Incomplete opening event")
            event, axis = int(opened[0]), 6
            if not 32 <= event < ticks["retreat_open"] - window.start:
                raise ValueError("Expected release before retreat")
            if ticks["open"] - (window.start + event) not in (0, 1):
                raise ValueError("Opening command and annotated release differ")
            segment["first_open"] = True
        else:
            event, axis = ticks["clear"]-window.start, 1
        if not 12 <= event <= len(segment["action"])-5:
            raise ValueError("Truncated transition")
        segment.update(transition_tick=event, transition_axis=axis)
    return segment


def audit_segments(stages=STAGES):
    audit = (BASE / "audit.json").read_bytes()
    digest = hashlib.sha256(audit).hexdigest()
    records = json.loads(audit)["episodes"]
    if hashlib.sha256(BASELINE.read_bytes()).hexdigest() != baseline_hash():
        raise ValueError("Relative TCP baseline digest mismatch")
    ckpt = torch.load(BASELINE, map_location="cpu", weights_only=True)
    train_ids, val_ids = ckpt["train_trials"], ckpt["validation_trials"]
    if (ckpt["audit_sha256"] != digest or ckpt["config"] != ACT
            or ckpt["action_representation"] != "relative_tcp"
            or ckpt["input_size_wh"] != list(SIZE) or ckpt["fps"] != 30
            or val_ids != [1, 18, 27, 35, 45] or sorted(train_ids + val_ids) != list(range(1, 51))
            or sorted(r["trial"] for r in records) != list(range(1, 51))):
        raise ValueError("Incompatible baseline, audit or split")
    rows = []
    for record in records:
        row, _ = phase_labels(record)
        row["hdf5"] = record["hdf5"]
        row["windows"] = {}
        with h5py.File(BASE / "episodes" / row["hdf5"]) as f:
            if (f.attrs["fps"] != 30 or not np.array_equal(f.attrs["goal_bbox_xyxy_px"], record["goal_xyxy"])
                    or not np.array_equal(f.attrs["goal_image_size_px"], record["source_size"])):
                raise ValueError(f"Input metadata mismatch in {row['source']}")
            if stages == V2_STAGES:
                # The first closing instruction already belongs to ACT-2.
                with (PROJECT/"datasets/place_on_table"/row["source"]/"stages.csv").open() as file:
                    stamp, = [int(e["source_stamp_ns"]) for e in csv.DictReader(file) if e["stage"] == "close"]
                ticks = row["phase_ticks"]
                close = int(np.searchsorted(f["time_ns"][:], stamp))
                retreat = ticks["retreat_open"]
                closing = np.flatnonzero(f["action"][retreat:ticks["square"], 6] < .010)
                if not len(closing):
                    raise ValueError("Missing closing command")
                cmd = retreat + int(closing[0])
                if close - cmd not in (0, 1) or not np.allclose(f["action"][retreat:cmd, 6], .090):
                    raise ValueError("Closing command and annotated exit differ")
                ticks.update(close=close, close_command=cmd)
            for name in stages:
                part = stage_slice(row["phase_ticks"], name, stages)
                jaw = f["action"][part, 6]
                if stages == V2_STAGES and name == "carry":
                    if not np.allclose([jaw[0], jaw[-1]], [.05, .09]):
                        raise ValueError("Missing release command")
                elif name != "reposition" and not np.allclose(jaw, jaw[0]):
                    raise ValueError(f"Unexpected gripper change in {name} of {row['source']}")
                row["windows"][name] = [part.start, part.stop]
        rows.append(row)
    return digest, train_ids, val_ids, rows


def stage_spec(protocol, name, progress=False):
    version = protocol.get("name")
    if version not in (NAME, V2_NAME):
        raise ValueError("Unknown or mismatched multistage experiment")
    phases = V2_STAGES if version == V2_NAME else STAGES
    extra = {}
    source = protocol
    if progress and name == "push":
        if version != V2_NAME:
            raise ValueError("Push progress requires V2")
        extra["progress"] = "asinh([goal_y-y, peak_y-y] / 5mm)"
    elif name == protocol.get("reuse", {}).get("stage"):
        source = protocol["reuse"]
    return dict(experiment=source["name"], stage=name, events=list(phases[name]),
                segments_sha256=source["segments_sha256"], **extra)


def stage_path(run, name, progress=False):
    folder = "push_progress" if progress and name == "push" else name
    return run/folder/"act/best.pt"


def reuse_push(protocol, rows, run):
    source = json.loads((run/"protocol.json").read_text())
    segments = (run/"segments.json").read_bytes()
    if (source["name"] != V2_NAME or source["segments_sha256"] != hashlib.sha256(segments).hexdigest()
            or source["stages"]["push"] != list(V2_STAGES["push"])
            or any(source[key] != protocol[key] for key in ("audit_sha256", "train_trials", "validation_trials"))
            or [(r["trial"], r["windows"]["push"]) for r in rows] !=
               [(r["trial"], r["windows"]["push"]) for r in json.loads(segments)]):
        raise ValueError("Different push training data")
    protocol["reuse"] = dict(name=V2_NAME, stage="push", run=run.name,
                             segments_sha256=source["segments_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--reuse-push", type=Path, help="Copy a matching V2 push model after training")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error("Steps and batch size must be positive")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    v2 = args.version == 2
    if args.reuse_push and not v2:
        parser.error("--reuse-push requires --version 2")
    experiment, stages = (V2_NAME, V2_STAGES) if v2 else (NAME, STAGES)
    args.output = args.output or (V2_RUN if v2 else RUN)
    digest, train_ids, val_ids, rows = audit_segments(stages)
    args.output.mkdir(parents=True, exist_ok=False)
    segments = json.dumps(rows, indent=2).encode()
    (args.output / "segments.json").write_bytes(segments)
    counts = {name: {split: sum(b-a for r in rows if r["trial"] in ids
                                for a, b in [r["windows"][name]])
                     for split, ids in (("train", train_ids), ("validation", val_ids))}
              for name in STAGES}
    protocol = dict(name=experiment, audit_sha256=digest, segments_sha256=hashlib.sha256(segments).hexdigest(),
                    baseline_sha256=baseline_hash(), train_trials=train_ids, validation_trials=val_ids,
                    config=ACT, seed=42, steps_per_stage=args.steps, batch_size=args.batch_size,
                    frames=counts, stages=stages, goal="D455 green rectangle only",
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    if v2:
        if args.reuse_push:
            reuse_push(protocol, rows, args.reuse_push)
        protocol.update(trained=["carry", "reposition"] if args.reuse_push else list(stages),
                        event_sampling="carry 1/8 first open + 1/8 [-32,+4], push 1/4 [-12,+4]",
                        carry_selection="normalized_mae + jaw_mae_at_offsets_minus32_and_0 / 40mm",
                        auxiliary="0.25 masked prior SmoothL1 k=0..7, carry jaw / push Y",
                        push_selection="normalized_mae + 0.1 * normalized first-step event MAE [-8,+4]")
    (args.output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    print(experiment, counts, flush=True)
    # Decode each dual-camera episode only once. Windows are views into the RGB arrays.
    train_names = protocol.get("trained", list(stages))
    data = {name: {} for name in train_names}
    for i, row in enumerate(rows, 1):
        episode = read_trial(BASE / "episodes" / row["hdf5"])
        for name in train_names:
            data[name][row["trial"]] = stage_episode(episode, row["phase_ticks"], name, stages)
        if i % 5 == 0:
            print(f"Loaded {i}/{len(rows)}", flush=True)
    for name in train_names:
        folder = args.output / name
        folder.mkdir()
        spec = stage_spec(protocol, name)
        print(f"Training {name}", flush=True)
        train("act", folder, digest, data.pop(name), train_ids, val_ids, args.steps,
              args.batch_size, stage_spec=spec)
        print(f"Verified {name}", (folder / "act/verified.json").read_text(), flush=True)
    if args.reuse_push:
        parent = stage_path(args.reuse_push, "push")
        meta = torch.load(parent, map_location="cpu", weights_only=True)
        if (meta["stage_spec"] != stage_spec(protocol, "push") or
                meta["step"] != json.loads((parent.parent/"verified.json").read_text())["step"]):
            raise ValueError("Unverified push model")
        shutil.copytree(args.reuse_push/"push", args.output/"push")
        protocol["reuse"]["checkpoint_sha256"] = hashlib.sha256(parent.read_bytes()).hexdigest()
        (args.output/"protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
