"""Compare visual goal response and push commands on recorded robot and expert states."""
import argparse
import csv
import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from diffusers import DDIMScheduler
from scipy.spatial.transform import Rotation

from check_placement_goal import marked_rgb
from compare_relative_goal import live_rgb
from placement_matrix import ABSOLUTE_ORIGIN, BASE, MATRIX, REPRESENTATIONS
from relative_tcp import tcp_poses
from train_placement import CAMERAS, SIZE, load_checkpoint, predict

PROJECT = Path(__file__).resolve().parents[1]
VALIDATION = PROJECT / "output/placement_validation"
GOALS = {"upper": [121, 178, 219, 271], "lower": [112, 209, 210, 302]}
TRACES = {"red": ("20261211_212943_act-relative_29622698", "upper"),
          "green": ("20261211_214245_act-relative_d30964eb", "lower"),
          "stall": ("20261211_190513_act_05e34bb2", "upper")}
HELD = [1, 18, 27, 35, 45]
STEP = 8
DRAWS = 8


@dataclass
class Observation:
    source: str
    phase: str
    tick: int
    qpos: np.ndarray
    global_images: dict
    wrist: np.ndarray
    original: str
    reference: np.ndarray  # absolute target joints and jaw at t+7 (measured on robot, commanded for expert)


def carry_points(release):
    return [(phase, t) for phase, lo, hi in (("early", 0, .33), ("middle", .33, .67), ("late", .67, .98))
            for t in np.linspace(round(lo*release), round(hi*release)-STEP, 10, dtype=int)]


def read_live(source, trace, original, *, history_window=1):
    path = VALIDATION / trace
    goal = json.loads((path/"result.json").read_text())["goal_xyxy_px"]
    if goal != GOALS[original]:
        raise ValueError(f"Unexpected goal in {trace}")
    with (path/"actions.csv").open() as f:
        q = np.array([[float(r[f"actual_j{i}_rad"]) for i in range(1, 7)] + [float(r["actual_gripper_m"])]
                      for r in csv.DictReader(f)])
    if source == "stall":
        points = [("stall", t) for t in range(1560, 1741, 15)]
    else:
        release = np.flatnonzero(q[:, 6] > .07)[0]
        points = carry_points(release) + [("push", t) for t in range(1020, 1111, 10)]
    if history_window > 1:
        ticks = {i for _, t in points for i in range(max(0, t-history_window+1), t+1)}
        points = [("history", t) for t in sorted(ticks)]
    db = sqlite3.connect((path/"act_trace.sqlite3").as_uri()+"?mode=ro&immutable=1", uri=True)
    try:
        for phase, t in points:
            gs = {name: [] for name in GOALS}
            qs, ws = [], []
            for tick in (max(0, t-1), t):
                state, marked, wrist = db.execute(
                    "select qpos_f32,d455_png,d435_png from ticks where tick=?", (int(tick),)).fetchone()
                im, w = [cv2.imdecode(np.frombuffer(v, np.uint8), cv2.IMREAD_COLOR) for v in (marked, wrist)]
                mask = cv2.rectangle(np.zeros(im.shape[:2], np.uint8), tuple(goal[:2]),
                                     tuple(np.subtract(goal[2:], 1)), 255, 3)
                if not np.all(im[mask != 0] == (0, 255, 0)):
                    raise ValueError(f"Goal outline mismatch in {trace} at {tick}")
                background = cv2.inpaint(im, mask, 3, cv2.INPAINT_TELEA)
                for name, box in GOALS.items():
                    gs[name].append(marked_rgb(background, box))
                if not np.array_equal(gs[original][-1], live_rgb(im)):
                    raise ValueError(f"Original image reconstruction failed at {tick}")
                qs.append(np.frombuffer(state, "<f4"))
                ws.append(live_rgb(w))
            yield Observation(source, phase, int(t), np.stack(qs), {k: np.stack(v) for k, v in gs.items()},
                              np.stack(ws), original, q[t+STEP-1])
    finally:
        db.close()


def read_expert(records):
    for r in records:
        if r["trial"] not in HELD:
            continue
        with (PROJECT/"datasets/place_on_table"/r["source"]/"stages.csv").open() as f:
            stages = {s["stage"]: int(s["source_stamp_ns"]) for s in csv.DictReader(f)}
        with h5py.File(BASE/"episodes"/r["hdf5"]) as f:
            times = f["time_ns"][:]
            release, push, clear = np.searchsorted(times, [stages["open"], stages["push"], stages["clear"]])
            points = carry_points(release) + [("push", t) for t in np.linspace(push, clear-STEP, 10, dtype=int)]
            for phase, t in points:
                ticks = [max(0, t-1), t]
                images = [np.stack([cv2.resize(f["observations/images/"+c][i], SIZE, interpolation=cv2.INTER_AREA)
                                    for i in ticks]) for c in CAMERAS]
                yield Observation(f"trial_{r['trial']}", phase, int(t),
                                  np.stack([f["observations/qpos"][i] for i in ticks]),
                                  {"expert": images[0]}, images[1], "expert", f["action"][t+STEP-1])


def decode(rep, actions, measured):
    """Return base-frame XYZ (metres), rotation and absolute jaw width (metres)."""
    a = np.asarray(actions, dtype=float).reshape(-1, 7)
    if rep.endswith("joints"):
        joints = a[:, :6] + measured[:6] if rep == "relative_joints" else a[:, :6]
        xyz, quat = tcp_poses(joints)
        rot = Rotation.from_quat(quat)
    else:
        xyz, rot = a[:, :3], Rotation.from_rotvec(a[:, 3:6])
        if rep == "relative_tcp":
            anchor, quat = tcp_poses(measured[None, :6])
            xyz, rot = xyz+anchor, Rotation.from_quat(quat[0])*rot
        else:
            rot = ABSOLUTE_ORIGIN * rot
    return xyz, rot, a[:, 6]


def best_stage(rep, kind):
    root = MATRIX/rep/kind
    if kind == "act":
        return root
    return min((root, root/"refined"), key=lambda d: json.loads((d/"verified.json").read_text())["normalized_mae"])


@torch.inference_mode()
def score(rep, kind, observations, digest):
    stage = best_stage(rep, kind)
    model, stats, meta = load_checkpoint(stage/"best.pt")
    if (meta["audit_sha256"] != digest or meta["validation_trials"] != HELD or meta["kind"] != kind
            or meta.get("action_representation", "absolute_joints") != rep
            or meta["train_trials"] != sorted(set(range(1, 51))-set(HELD))
            or set(stats) != {"qpos_mean", "qpos_std", "action_mean", "action_std"}):
        raise ValueError(f"Checkpoint mismatch in {stage}")
    if rep == "absolute_tcp" and not np.allclose(meta["action_spec"]["fixed_xyzw"], ABSOLUTE_ORIGIN.as_quat()):
        raise ValueError("Absolute TCP orientation reference differs from the decoder")
    if kind == "dp":
        model.noise_scheduler = DDIMScheduler.from_config(model.noise_scheduler.config)
        model.num_inference_steps = 16
    del meta
    rows = []
    n = DRAWS if kind == "dp" else 1
    batch_size = 4 if kind == "dp" else 1  # match recorded ACT single-query arithmetic
    for offset in range(0, len(observations), batch_size):
        items = observations[offset:offset+batch_size]
        # A batch may straddle the robot/expert boundary.
        for live in (True, False):
            group = [s for s in items if (s.original != "expert") == live]
            if not group:
                continue
            def tensor(x):
                return torch.from_numpy(np.stack(x)).cuda().repeat_interleave(n, dim=0)
            batch = {"qpos": tensor([s.qpos for s in group]),
                     CAMERAS[1]: tensor([s.wrist for s in group]).permute(0,1,4,2,3).float()/255}
            for goal in (GOALS if live else ("expert",)):
                batch[CAMERAS[0]] = tensor([s.global_images[goal] for s in group]).permute(0,1,4,2,3).float()/255
                torch.manual_seed(42000+offset)
                actions = predict(kind, model, batch, stats)[:, STEP-1].cpu().numpy().reshape(len(group), n, 7)
                if not np.isfinite(actions).all():
                    raise ValueError("Non-finite prediction")
                for s, a in zip(group, actions):
                    anchor, _, _ = decode("absolute_joints", s.qpos[-1], s.qpos[-1])
                    truth, rt, gt = decode("absolute_joints", s.reference, s.qpos[-1])
                    xyz, rot, grip = decode(rep, a, s.qpos[-1])
                    diff = (xyz-anchor)*1000
                    for i in range(n):
                        rows.append(dict(source=s.source, phase=s.phase, tick=s.tick, goal=goal,
                                         original=s.original, draw=i, dx_mm=diff[i,0], dy_mm=diff[i,1],
                                         dz_mm=diff[i,2], ref_dy_mm=(truth-anchor)[0,1]*1000,
                                         position_error_mm=np.linalg.norm(xyz[i]-truth[0])*1000,
                                         rotation_error_deg=np.rad2deg((rt[0].inv()*rot[i]).magnitude()),
                                         jaw_error_mm=abs(grip[i]-gt[0])*1000))
    return rows, stage


def check_recorded_act(rep, rows):
    """Compare original-frame TCP output with the exact action chunk logged on the robot."""
    checks = {}
    for source, (trace, _) in TRACES.items():
        if rep != ("absolute_joints" if source == "stall" else "relative_tcp"):
            continue
        uri = (VALIDATION/trace/"act_trace.sqlite3").as_uri()+"?mode=ro&immutable=1"
        db = sqlite3.connect(uri, uri=True)
        errors = []
        try:
            for r in rows:
                if r["source"] != source or r["goal"] != r["original"]:
                    continue
                q, b = db.execute("select qpos_f32,chunk_f32 from ticks where tick=?", (r["tick"],)).fetchone()
                anchor = np.frombuffer(q, "<f4")
                action = np.frombuffer(b, "<f4").reshape(50, 7)[STEP-1]
                target = decode(rep, action, anchor)[0][0]
                measured = tcp_poses(anchor[None, :6])[0][0]
                predicted = np.array([r[k] for k in ("dx_mm", "dy_mm", "dz_mm")])
                errors.append(np.linalg.norm(predicted-(target-measured)*1000))
        finally:
            db.close()
        checks[source] = dict(ticks=len(errors), maximum_xyz_difference_mm=max(errors))
        if max(errors) > .02:
            raise ValueError(f"Original-goal replay differs from logged ACT actions: {checks[source]}")
    return checks


def summarize(rows):
    groups = {}
    for r in rows:
        source = "heldout" if r["source"].startswith("trial_") else r["source"]
        key = f"{source}/{r['phase']}"
        frame = groups.setdefault(key, {}).setdefault((r["source"], r["tick"]), {})
        frame.setdefault(r["goal"], []).append(r)
    result = {}
    for key, frames in groups.items():
        original = [next(iter(f.values()))[0]["original"] for f in frames.values()]
        points = [f[g] for f, g in zip(frames.values(), original)]
        def means(field):
            return np.array([np.mean([v[field] for v in p]) for p in points])
        d = dict(frames=len(points), original_dy_median_mm=np.median(means("dy_mm")),
                 original_positive_y_frames=int(sum(means("dy_mm")>0)), reference_dy_median_mm=np.median(means("ref_dy_mm")),
                 position_error_mean_mm=np.mean(means("position_error_mm")),
                 rotation_error_mean_deg=np.mean(means("rotation_error_deg")), jaw_error_mean_mm=np.mean(means("jaw_error_mm")))
        if original[0] != "expert":
            effects = np.array([np.mean([b["dx_mm"]-a["dx_mm"] for a,b in zip(f["upper"], f["lower"])])
                                for f in frames.values()])
            d.update(lower_minus_upper_x_median_mm=np.median(effects), negative_x_frames=int(sum(effects<0)))
            for goal in GOALS:
                y = [np.mean([r["dy_mm"] for r in f[goal]]) for f in frames.values()]
                d[goal+"_dy_median_mm"] = np.median(y)
                d[goal+"_positive_y_frames"] = int(sum(v>0 for v in y))
        result[key] = d
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=REPRESENTATIONS, nargs="+", default=REPRESENTATIONS)
    parser.add_argument("--kind", choices=("act", "dp"), nargs="+", default=("act", "dp"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    audit = (BASE/"audit.json").read_bytes()
    obs = [s for source, (trace, goal) in TRACES.items() for s in read_live(source, trace, goal)]
    obs.extend(read_expert(json.loads(audit)["episodes"]))
    out = MATRIX/"replay"
    out.mkdir(exist_ok=True)
    for rep in args.representation:
        for kind in args.kind:
            rows, stage = score(rep, kind, obs, hashlib.sha256(audit).hexdigest())
            stem = out/f"{rep}_{kind}"
            with stem.with_suffix(".csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with (stage/"best.pt").open("rb") as f:
                digest = hashlib.sha256()
                for block in iter(lambda: f.read(1<<20), b""):
                    digest.update(block)
            summary = dict(checkpoint=str((stage/"best.pt").relative_to(MATRIX)), sha256=digest.hexdigest(),
                           goals=GOALS, traces=TRACES, step=STEP, draws=DRAWS if kind=="dp" else 1,
                           groups=summarize(rows))
            if kind == "act":
                summary["native_action_checks"] = check_recorded_act(rep, rows)
            stem.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False))
            print(rep, kind, len(rows), flush=True)


if __name__ == "__main__":
    main()
