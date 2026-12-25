"""Paired expert-state comparison and feedback-driven FSM replay. No hardware."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from ensemble_reset import reset_ensemble
from multistage_fsm import CONFIRM, TIMEOUT, feedback_replay, fit_references
from relative_tcp import add_relative_chunks, tcp_poses
from train_multistage import (BASE, BASELINE, HORIZON, NAME, RUN, STAGES, audit_segments,
                              stage_slice, stage_spec)
from train_placement import ACT, load_checkpoint, make_batch, predict, read_trial


def load_stage(path, name, protocol, progress=False):
    model, stats, meta = load_checkpoint(path)
    config = dict(ACT, push_progress=True) if progress and name == "push" else ACT
    if (meta["kind"] != "act" or meta["config"] != config or meta["action_representation"] != "relative_tcp"
            or any(protocol[k] != meta[k] for k in ("audit_sha256", "train_trials", "validation_trials"))):
        raise ValueError(f"Incompatible checkpoint {path}")
    if name in STAGES:
        expected = stage_spec(protocol, name, progress)
        if meta.get("stage_spec") != expected or meta["step"] != json.loads(
                (path.parent/"verified.json").read_text())["step"]:
            raise ValueError(f"Unverified or mismatched stage {name}")
    return model, stats


def feedback_routes(run, rows, protocol):
    episodes = BASE / "episodes"
    ref = fit_references(episodes, rows, protocol["train_trials"])
    report = dict(reference=ref, confirm_ticks=CONFIRM, timeout_ticks=TIMEOUT)
    routes = {}
    for split in ("train", "validation"):
        by_trial = {}
        for r in rows:
            i = r["trial"]
            if i in protocol[split + "_trials"]:
                with h5py.File(episodes / r["hdf5"]) as f:
                    q = f["observations/qpos"][:]
                routes[i], by_trial[i] = feedback_replay(episodes, r, ref, q)
        finished = sum(r["final"] == "done" for r in by_trial.values())
        report[split] = dict(done=finished, total=len(by_trial), trials=by_trial)
        print("FSM", split, finished, "/", len(by_trial), flush=True)
    (run/"feedback.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return routes


@torch.inference_mode()
def predict_ticks(loaded, episode, ticks, batch_size=16):
    model, stats = loaded
    result = []
    for k in range(0, len(ticks), batch_size):
        batch = make_batch({0: episode}, [(0, t) for t in ticks[k:k+batch_size]], "act")
        result.append(predict("act", model, batch, stats).cpu().numpy())
    actions = np.concatenate(result)
    if actions.shape != (len(ticks), HORIZON, 7) or not np.isfinite(actions).all():
        raise ValueError("Invalid ACT predictions")
    return actions


def ensemble_xyz(chunks):
    # Absolute coordinates, or errors where the common measured anchors cancel.
    return np.stack([reset_ensemble(chunks[..., k]) for k in range(3)], axis=1)


def metrics(err, stage):
    """Equal 32-point sampling for 8-step MAE. No padding, no cross-stage history."""
    points = np.linspace(0, len(err)-8, 32, dtype=int)
    mae = abs(err[points, :8]).mean(axis=(0, 1), dtype=np.float64)
    delta = ensemble_xyz(err)*1000
    axis = 0 if stage == "carry" else 1
    return dict(xyz8_mm=1000*mae[:3].mean(), rot8_deg=np.degrees(mae[3:6]).mean(),
                jaw8_mm=1000*mae[6], ensemble_xyz_mm=abs(delta).mean(),
                endpoint_axis_mm=abs(delta[-1, axis]), signed_endpoint_mm=delta[-1, axis],
                last15_axis_mm=abs(delta[-15:, axis]).mean())


def handoff_metrics(targets, expert, route, blend=8):
    """Compare the same first 16 push commands, with/without a ramp from the last XYZ."""
    switch = np.flatnonzero((route[:-1] == "reposition") & (route[1:] == "push"))
    if not len(switch):
        return None
    start = switch[0] + 1
    end = start + 2*blend
    if end > len(route) or not (route[start:end] == "push").all():
        return None
    previous = targets[start-1]
    direct = targets[start:end]
    alpha = np.minimum(np.arange(1, len(direct)+1) / blend, 1.)[:, None]
    ramp = previous + alpha*(direct-previous)

    def measure(path):
        step = np.linalg.norm(np.diff(path, axis=0, prepend=previous[None]), axis=1)*1000
        return dict(first_mm=step[0], max_mm=step.max(),
                    xyz_mae_mm=abs(path-expert[start:end]).mean()*1000)

    return dict(tick=int(start), direct=measure(direct), ramp=measure(ramp))


def score_trial(row, route, episode, policies):
    """Use fixed expert segments for model comparison and inferred ones for FSM checks."""
    add_relative_chunks(episode, HORIZON)
    truth = episode["relative_chunks"]
    baseline = predict_ticks(policies["baseline"], episode, np.arange(len(truth)))
    anchors = tcp_poses(episode["qpos"][:, :6])[0]
    targets = np.full_like(anchors, np.nan)
    results = []
    for name in STAGES:
        window = stage_slice(row["phase_ticks"], name)
        observed = np.flatnonzero(route == name)
        # A single pass through the state machine cannot return to a previous policy.
        if len(observed) and np.any(np.diff(observed) != 1):
            raise ValueError("Non-contiguous FSM stage")
        ticks = np.union1d(np.arange(window.start, window.stop), observed)
        pred = predict_ticks(policies[name], episode, ticks)
        planned = pred[np.searchsorted(ticks, np.arange(window.start, window.stop))]
        for kind, chunks in (("baseline", baseline[window]), ("multistage", planned)):
            results.append(dict(trial=row["trial"], stage=name, model=kind,
                                **metrics(chunks-truth[window], name)))
        # Feedback-only routing is evaluated independently of the ideal boundaries.
        # Each stage starts a new temporal ensemble, including at reposition -> push.
        if len(observed):
            selected = pred[np.searchsorted(ticks, observed)]
            targets[observed] = ensemble_xyz(anchors[observed, None] + selected[..., :3])
    active = np.isin(route, list(STAGES))
    if not np.array_equal(np.isfinite(targets).all(axis=1), active):
        raise ValueError("FSM dispatch mismatch")
    expert = anchors + truth[:, 0, :3]
    routed = dict(active_ticks=int(active.sum()),
                  xyz_mae_mm=1000*abs(targets[active]-expert[active]).mean() if active.any() else None,
                  handoff=handoff_metrics(targets, expert, route))
    return results, routed


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
            if k not in ("model", "trial", "stage")}


def evaluate(run):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    protocol = json.loads((run/"protocol.json").read_text())
    digest, train_ids, val_ids, rows = audit_segments()
    if (digest != protocol["audit_sha256"] or train_ids != protocol["train_trials"]
            or val_ids != protocol["validation_trials"] or protocol["name"] != NAME
            or hashlib.sha256(json.dumps(rows, indent=2).encode()).hexdigest() != protocol["segments_sha256"]
            or rows != json.loads((run/"segments.json").read_text())):
        raise ValueError("Data split or stage boundaries changed since training")
    paths = {"baseline": BASELINE, **{k: run/k/"act/best.pt" for k in STAGES}}
    policies = {k: load_stage(path, k, protocol) for k, path in paths.items()}
    routes = feedback_routes(run, rows, protocol)
    results, routed = [], {}
    for row in rows:
        i = row["trial"]
        if i not in val_ids:
            continue
        episode = read_trial(BASE / "episodes" / row["hdf5"])
        trial, routed[i] = score_trial(row, routes[i], episode, policies)
        results.extend(trial)
        print("Trial", i, routed[i], flush=True)
    summary = {name: {kind: average([r for r in results if r["stage"] == name and r["model"] == kind])
                      for kind in ("baseline", "multistage")} for name in STAGES}
    with (run/"per_trial.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    hashes = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in paths.items()}
    report = dict(paired=summary, feedback_routing=routed, checkpoint_sha256=hashes)
    (run/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    evaluate(parser.parse_args().run)
