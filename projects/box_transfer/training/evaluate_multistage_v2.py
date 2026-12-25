"""Evaluate the retreat-inclusive V2. All inputs are recorded observations."""
import argparse
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from compare_relative_goal import live_rgb
from ensemble_reset import reset_ensemble
from evaluate_multistage import (average, ensemble_xyz, handoff_metrics, load_stage, metrics,
                                 predict_ticks)
from multistage_fsm import PROJECT, fit_references
from relative_tcp import add_relative_chunks, tcp_poses
from train_multistage import (BASE, CAMERAS, HORIZON, V2_NAME, V2_RUN, V2_STAGES,
                              audit_segments, stage_path, stage_slice)
from train_placement import read_trial
from tube_box_transfer.policy.multistage import EventFSM, StationTrialV2, push_progress

TRACES = ("20261215_135843_act-relative_a4ea3d79", "20261215_140204_act-relative_80c2ea60")


def feedback_routes(run, rows, protocol):
    """Score the scheduler on feedback alone. No policy credit for recorded actions."""
    episodes = BASE/"episodes"
    ref = fit_references(episodes, rows, protocol["train_trials"])
    report = dict(reference=ref, timeout_ticks=EventFSM.timeouts)
    routes = {}
    for split in ("train", "validation"):
        trials = {}
        for row in rows:
            i = row["trial"]
            if i not in protocol[split+"_trials"]:
                continue
            with h5py.File(episodes/row["hdf5"]) as f:
                q = f["observations/qpos"][:]
                goal = f.attrs["goal_bbox_xyxy_px"].reshape(2, 2).mean(0)
            p, quat = tcp_poses(q[:, :6])
            m = EventFSM(ref, goal)
            routes[i] = np.array([m.step(t, p[t]*1000, quat[t], q[t, 6]*1000) for t in range(len(q))])
            labels = dict(reposition="close_command", push="push", done="wait_for_box_to_settle")
            errors = {k: m.entries[k] - row["phase_ticks"][v] for k, v in labels.items() if k in m.entries}
            trials[i] = dict(entries=m.entries, final=m.stage, reason=m.reason,
                             open_feedback=m.opened_tick, timing_error_ticks=errors)
            if "reposition" in m.entries:
                t = m.entries["reposition"]
                trials[i].update(exit_y_mm=float(p[t, 1]*1000), exit_jaw_mm=float(q[t, 6]*1000))
        done = sum(v["final"] == "done" for v in trials.values())
        report[split] = dict(done=done, total=len(trials), trials=trials)
        print("Feedback", split, done, "/", len(trials), flush=True)
    (run/"feedback.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return routes, ref


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def release_audit(ref, positions, pred):
    """Apply the same binary decode and support check as StationTrialV2."""
    machine = EventFSM(ref, [0, 0])
    actual = positions[:len(pred)]*1000
    targets = ensemble_xyz(actual[:, None, :]+1000*pred[..., :3])
    support = np.array([machine.supported(p) and machine.supported(q)
                        for p, q in zip(actual, targets)])
    request = machine.requests_open(pred[:, 0, 6])
    command = first(support & request)
    return dict(first_request=first(request), first_supported=first(support), command=command,
                command_xyz_mm=None if command is None else actual[command].tolist(),
                max_raw_jaw_mm=float(pred[:, 0, 6].max()*1000),
                first_z_guard=first(np.minimum(actual[:, 2], targets[:, 2]) < 110))


def replay_trace(folder, policy, ref):
    """The lossless D455 image already contains the goal drawn by the station."""
    q, frames = [], [[], []]
    with closing(sqlite3.connect(f"file:{folder}/act_trace.sqlite3?mode=ro", uri=True)) as db:
        for tick, state, d455, wrist in db.execute(
                "SELECT tick,qpos_f32,d455_png,d435_png FROM ticks ORDER BY tick"):
            if tick != len(q):
                raise ValueError("Missing trace tick")
            q.append(np.frombuffer(state, dtype=np.float32))
            for dest, blob in zip(frames, (d455, wrist)):
                dest.append(live_rgb(cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)))
    ep = dict(qpos=np.stack(q), action=np.zeros_like(q))
    ep.update({k: np.stack(v) for k, v in zip(CAMERAS, frames)})
    pred = predict_ticks(policy, ep, np.arange(len(q)))
    audit = release_audit(ref, tcp_poses(ep["qpos"][:, :6])[0], pred)
    return dict(ticks=len(q), **audit)


def push_windows(y, pred, clear):
    """Compare histories with identical, already recorded observations."""
    start = first(y[clear:] < y[clear] - .5)
    if start is None:
        raise ValueError("No measured withdrawal")
    result = {}
    for window in (8, 16, 24, 32, 40, 50):
        target = reset_ensemble(y[:, None]+pred[:, :window, 1]*1000)
        delta = target - y
        result[window] = dict(peak_mm=float(target.max()-y.max()), at_clear_mm=float(delta[clear]),
                              min_dy_mm=float(delta[clear-15:clear+start].min()))
    return result


def score_trial(row, route, episode, policies, ref, *, visual_inputs=None):
    """Score fixed windows plus the real causal handoffs, resetting old plans each time."""
    add_relative_chunks(episode, HORIZON)
    truth = episode["relative_chunks"]
    xyz = tcp_poses(episode["qpos"][:, :6])[0]
    targets = np.full_like(xyz, np.nan)
    ticks = row["phase_ticks"]
    results, events = [], {}
    for name in V2_STAGES:
        if visual_inputs is not None:
            episode["visual_subgoals"] = visual_inputs[name]
        part = stage_slice(ticks, name, V2_STAGES)
        ideal = np.arange(part.start, part.stop)
        routed = np.flatnonzero(route == name)
        if not len(routed) or np.any(np.diff(routed) != 1):
            raise ValueError(f"Missing or fragmented stage {name}")
        indices = np.union1d(ideal, routed)
        if name == "push" and "push_progress_mean" in policies[name][1]:
            with h5py.File(BASE/"episodes"/row["hdf5"]) as f:
                goal = f.attrs["goal_bbox_xyxy_px"].reshape(2, 2).mean(0)
            y = xyz[indices, 1]*1000
            episode["push_progress"] = np.zeros((len(xyz), 2), dtype=np.float32)
            episode["push_progress"][indices] = push_progress(
                y, np.maximum.accumulate(y), EventFSM(ref, goal).end_y)
        predictions = predict_ticks(policies[name], episode, indices)
        selected = predictions[np.searchsorted(indices, routed)]
        planned = predictions[np.searchsorted(indices, ideal)]
        targets[routed] = ensemble_xyz(xyz[routed, None] + selected[..., :3])
        if name == "push":
            targets[routed, 1] = xyz[routed, 1] + reset_ensemble(StationTrialV2.push_offsets(selected[..., 1]))
        errors = planned-truth[part]
        results.append(dict(trial=row["trial"], stage=name, **metrics(errors, name)))
        if name == "carry":
            audit = release_audit(ref, xyz, planned)
            commanded = first(episode["action"][:, 6] >= .070)
            audit.update(expert_command=commanded,
                         on_or_before_command=audit["command"] is not None and audit["command"] <= commanded,
                         raw_at_command_mm=float(planned[commanded, 0, 6]*1000))
            events["release"] = audit
            # Identical endpoints to V1, before opening or withdrawal respectively.
            events["release_x_mae_mm"] = metrics(errors[:stage_slice(ticks, name).stop], name)["endpoint_axis_mm"]
        elif name == "reposition":
            events["first_close_raw_mm"] = float(selected[0, 0, 6]*1000)
            events["first_close_target_mm"] = float(np.clip(events["first_close_raw_mm"], 0., 90.))
        else:
            end = stage_slice(ticks, name).stop - part.start
            events["raw_push_y_mae_mm"] = metrics(errors[:end], name)["endpoint_axis_mm"]
            clear = ticks["clear"]
            y = 1000*xyz[routed, 1]
            events["push_windows"] = push_windows(y, selected, clear-routed[0])
            if "visual" in policies:
                visual = predict_ticks(policies["visual"], episode, routed)
                events["visual_windows"] = push_windows(y, visual, clear-routed[0])
            delta = (targets[:, 1]-xyz[:, 1])*1000
            y_error = delta - truth[:, 0, 1]*1000
            events["push_y_mae_mm"] = float(abs(y_error[part.start+end-1]))
            events["routed_y_mae_mm"] = float(abs(y_error[routed]).mean())
            # A negative direction at the stationary turning point can initiate
            # withdrawal. Report separately from following a moving hand later.
            observed = first(xyz[clear:, 1] < xyz[clear, 1]-.0005)
            if observed is None:
                raise ValueError("Demonstration did not withdraw")
            motion = clear+observed
            reverse = delta[routed[0]:motion] < -.2
            # Require three consecutive reverse commands for this diagnostic only.
            first_reverse = first(reverse[:-2] & reverse[1:-1] & reverse[2:])
            events["withdrawal"] = dict(expert_clear=clear, observed_retreat=motion,
                first_reverse=None if first_reverse is None else int(routed[0])+first_reverse,
                y_remaining_at_reverse_mm=None if first_reverse is None else float(
                    (xyz[clear, 1]-xyz[routed[0]+first_reverse, 1])*1000),
                min_stationary_dy_mm=float(delta[clear-15:motion].min()),
                at_clear_dy_mm=float(delta[clear]),
                peak_error_mm=float(1000*(targets[routed, 1].max()-xyz[routed, 1].max())),
                target_retreat_mm=float(1000*(targets[routed, 1].max()-targets[routed[-1], 1])))
    expert = xyz + truth[:, 0, :3]
    active = np.isin(route, list(V2_STAGES))
    if not np.array_equal(np.isfinite(targets).all(axis=1), active):
        raise ValueError("Dispatch mismatch")
    events["handoff"] = handoff_metrics(targets, expert, route)
    events["routed_xyz_mae_mm"] = float(abs(targets[active]-expert[active]).mean()*1000)
    return results, events


def evaluate(run, feedback_only=False, progress=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    protocol = json.loads((run/"protocol.json").read_text())
    digest, train_ids, val_ids, rows = audit_segments(V2_STAGES)
    if (digest != protocol["audit_sha256"] or train_ids != protocol["train_trials"]
            or val_ids != protocol["validation_trials"] or protocol["name"] != V2_NAME
            or hashlib.sha256(json.dumps(rows, indent=2).encode()).hexdigest() != protocol["segments_sha256"]
            or rows != json.loads((run/"segments.json").read_text())):
        raise ValueError("Data split or stages changed since training")
    routes, ref = feedback_routes(run, rows, protocol)
    if feedback_only:
        return
    paths = {k: stage_path(run, k, progress) for k in V2_STAGES}
    hashes = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in paths.items()}
    if progress and json.loads((run/"push_progress/protocol.json").read_text())["reference"] != ref:
        raise ValueError("The progress model was fitted on another reference")
    if ("reuse" in protocol and hashlib.sha256(stage_path(run, "push").read_bytes()).hexdigest()
            != protocol["reuse"]["checkpoint_sha256"]):
        raise ValueError("Copied push weights differ")
    policies = {k: load_stage(path, k, protocol, progress) for k, path in paths.items()}
    if progress:
        policies["visual"] = load_stage(stage_path(run, "push"), "push", protocol)
    results, events = [], {}
    for row in rows:
        i = row["trial"]
        if i not in val_ids:
            continue
        episode = read_trial(BASE/"episodes"/row["hdf5"])
        trial, events[i] = score_trial(row, routes[i], episode, policies, ref)
        results.extend(trial)
        print("Trial", i, events[i]["release"], events[i]["withdrawal"], flush=True)
    summary = {k: average([r for r in results if r["stage"] == k]) for k in V2_STAGES}
    with (run/"per_trial.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    traces = {}
    for name in TRACES:
        folder = PROJECT/"output/placement_validation"/name
        if (folder/"act_trace.sqlite3").is_file():
            traces[name] = replay_trace(folder, policies["carry"], ref)
            print(name, traces[name], flush=True)
    report = dict(checkpoint_sha256=hashes, push_progress=progress, push_window=StationTrialV2.push_window,
                  push_lookahead=StationTrialV2.lookahead, push_lead=StationTrialV2.lead,
                  stages=summary, events=events,
                  v1_recordings=traces)
    (run/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=V2_RUN)
    parser.add_argument("--feedback-only", action="store_true")
    parser.add_argument("--progress", action="store_true", help="Select the progress-conditioned push model")
    args = parser.parse_args()
    evaluate(args.run, args.feedback_only, args.progress)
