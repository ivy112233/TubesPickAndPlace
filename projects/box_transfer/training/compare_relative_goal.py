"""Compare relative TCP ACT checkpoints on identical fixed-size D455 goal swaps."""
import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from check_placement_goal import marked_rgb
from export_placements import at, stream
from relative_tcp import tcp_poses
from train_placement import CAMERAS, SIZE, load_checkpoint, normalized_goal_center, predict


def write_rows(path, rows):
    with path.open("x", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_predictions(models, global_pair, wrist, qpos, boxes, size):
    batch = {"qpos": torch.from_numpy(np.stack([qpos, qpos])).cuda()[:, None],
             "goal_uv": torch.from_numpy(np.stack([normalized_goal_center(b, size) for b in boxes])).cuda()}
    if "release_x" in models:
        x_m = tcp_poses(np.asarray(qpos[:6])[None])[0][0, 0]
        batch["tcp_x_m"] = torch.full((2, 1), float(x_m), device="cuda")
    for camera, frames in zip(CAMERAS, [global_pair, (wrist, wrist)]):
        batch[camera] = torch.from_numpy(np.stack(frames)).cuda().permute(0, 3, 1, 2)[:, None].float()/255
    # At 30 Hz chunk index 29 is the end of the next second.
    values = {}
    for name, (model, stats, _) in models.items():
        dx = predict("act", model, batch, stats)[:, 29, 0].cpu().numpy()*1000
        values[name + "_true_mm"], values[name + "_alt_mm"] = map(float, dx)
    if "release_x" in models:
        model, stats, _ = models["release_x"]
        original_image = batch[CAMERAS[0]][:1].expand_as(batch[CAMERAS[0]])
        numeric_only = {**batch, CAMERAS[0]: original_image}
        dx = predict("act", model, numeric_only, stats)[:, 29, 0].cpu().numpy()*1000
        values["numeric_only_change_mm"] = float(dx[1]-dx[0])
    return values


def demo_pairs(args, models, records):
    val = models["old"][2]["validation_trials"]
    rows = []
    for rec in records:
        trial = rec["trial"]
        raw = args.recordings / rec["source"]
        info = json.loads((raw/"episode.json").read_text()) if "release_x" in models else None
        with (raw/"stages.csv").open() as stage_file:
            stages = {r["stage"]: int(r["source_stamp_ns"]) for r in csv.DictReader(stage_file)}
        stamps = stream(raw/"global_d455.frames.csv", ("video_index",), real_only=True)
        cap = cv2.VideoCapture(str(raw/"global_d455.mp4"))
        try:
            with h5py.File(args.dataset/"episodes"/rec["hdf5"]) as f:
                ticks = f["time_ns"][:]
                release, push = np.searchsorted(ticks, [stages["open"], stages["push"]])
                box = f.attrs["goal_bbox_xyxy_px"]
                size = f.attrs["goal_image_size_px"]
                shift = 31 if (box[1]+box[3])/2 <= 200 else -31
                other = box + [0, shift, 0, shift]
                for phase, t in (("start", 0), ("carry_25", release//4), ("carry_50", release//2),
                                 ("carry_75", 3*release//4), ("push", push)):
                    frame = int(at(stamps, ticks[t:t+1])[0, 0])
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = cap.read()
                    if not ok or tuple(size) != image.shape[1::-1]:
                        raise ValueError(f"D455 source mismatch in trial {trial} at {t}")
                    global_pair = [marked_rgb(image, b) for b in (box, other)]
                    archived, wrist = [cv2.resize(f["observations/images/"+c][t], SIZE,
                                                   interpolation=cv2.INTER_AREA) for c in CAMERAS]
                    if not np.array_equal(global_pair[0], archived):
                        raise ValueError(f"Archived D455 differs in trial {trial} at {t}")
                    qpos = f["observations/qpos"][t]
                    xyz, _ = tcp_poses(np.stack([qpos[:6], f["action"][t+29, :6]]))
                    row = dict(trial=trial, heldout=int(trial in val), phase=phase, tick=int(t),
                               shift_v_px=shift, expert_mm=float((xyz[1, 0]-xyz[0, 0])*1000))
                    if info is not None:
                        row.update(side=info["parameters"]["side"], color=info["collection_trial"]["color"])
                    row.update(paired_predictions(models, global_pair, wrist, qpos, (box, other), size))
                    rows.append(row)
        finally:
            cap.release()
    return rows


def live_rgb(frame):
    half = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.cvtColor(half, cv2.COLOR_BGR2RGB), SIZE, interpolation=cv2.INTER_AREA)


def live_pairs(run, other, models):
    meta = json.loads((run/"result.json").read_text())
    goal = meta["goal_xyxy_px"]
    if np.any(np.subtract(goal[2:], goal[:2]) != np.subtract(other[2:], other[:2])):
        raise ValueError("Live comparison boxes must have equal dimensions")
    rows = []
    uri = (run/"act_trace.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1"
    db = sqlite3.connect(uri, uri=True)
    try:
        query = "SELECT tick, qpos_f32, d455_png, d435_png FROM ticks WHERE tick % 15 = 0 ORDER BY tick"
        for t, state, d455, d435 in db.execute(query):
            image, wrist = [cv2.imdecode(np.frombuffer(blob, np.uint8), 1) for blob in (d455, d435)]
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.rectangle(mask, tuple(goal[:2]), tuple(np.subtract(goal[2:], 1)), 255, 3)
            if not np.all(image[mask > 0] == (0, 255, 0)):
                raise ValueError(f"Missing recorded green border at {t}")
            # Only this recording lacks unmarked frames. Restore its border for the alternate.
            restored = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
            images = [marked_rgb(restored, b) for b in (goal, other)]
            if not np.array_equal(images[0], live_rgb(image)):
                raise ValueError(f"Reconstructed recorded goal differs at {t}")
            qpos = np.frombuffer(state, "<f4")
            row = dict(tick=t, shift_v_px=other[1]-goal[1])
            row.update(paired_predictions(models, images, live_rgb(wrist), qpos, (goal, other), image.shape[1::-1]))
            rows.append(row)
    finally:
        db.close()
    return rows


def summarize(rows, names=("old", "uv")):
    summary = {"n": len(rows)}
    for name in names:
        orig, alt, shift = (np.array([r[k] for r in rows]) for k in
                            (name+"_true_mm", name+"_alt_mm", "shift_v_px"))
        effect = (alt-orig)*31/shift
        metrics = dict(median_dx_down31_mm=float(np.median(effect)),
                       mean_dx_down31_mm=float(effect.mean()), negative_count=int(np.sum(effect < 0)))
        if "expert_mm" in rows[0]:
            expert = np.array([r["expert_mm"] for r in rows])
            metrics.update(mae_true_mm=float(np.abs(orig-expert).mean()),
                           mae_alt_vs_original_expert_mm=float(np.abs(alt-expert).mean()))
        if name == "release_x":
            numeric = np.array([r["numeric_only_change_mm"] for r in rows])*31/shift
            metrics["numeric_only_median_mm"] = float(np.median(numeric))
        summary[name] = metrics
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "recordings", "old", "uv", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--release-x", type=Path)
    parser.add_argument("--live-release-tick", type=int, help="Recorded release tick for live carry thirds")
    parser.add_argument("--live", type=Path)
    parser.add_argument("--alternate", type=int, nargs=4)
    args = parser.parse_args()
    if bool(args.live) != bool(args.alternate):
        parser.error("--live and --alternate are used together")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    models = {k: load_checkpoint(getattr(args, k)) for k in ("old", "uv")}
    old, uv = (m[2] for m in models.values())
    if args.release_x:
        models["release_x"] = load_checkpoint(args.release_x)
        if models["release_x"][2]["config"] != dict(old["config"], release_x_error=True):
            raise ValueError("Expected release-X conditioned ACT")
    if args.live_release_tick is not None and (not args.live or args.live_release_tick < 3):
        parser.error("--live-release-tick requires a live recording and positive carry thirds")
    for key in ("audit_sha256", "seed", "train_trials", "validation_trials", "action_representation",
                "action_spec", "cameras", "input_size_wh", "training_steps", "batch_size", "fps", "initialization"):
        if any(old[key] != saved[key] for _, _, saved in models.values()):
            raise ValueError(f"Checkpoint mismatch in {key}")
    if old["action_representation"] != "relative_tcp" or uv["config"] != dict(old["config"], goal_center=True):
        raise ValueError("Expected matching relative TCP ACT models with one input change")
    same_normalization = all(torch.equal(v, saved["stats"][k])
                             for _, _, saved in models.values() for k, v in old["stats"].items())
    if not same_normalization:
        raise ValueError("Original state or action normalization differs")
    audit = (args.dataset/"audit.json").read_bytes()
    if hashlib.sha256(audit).hexdigest() != old["audit_sha256"]:
        raise ValueError("Dataset audit hash differs")
    rows = demo_pairs(args, models, json.loads(audit)["episodes"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output/"demo_pairs.csv", rows)
    res = dict(validation_trials=old["validation_trials"], train_trials=old["train_trials"],
               audit_sha256=old["audit_sha256"], demo_pairs=len(rows),
               training_steps=old["training_steps"], batch_size=old["batch_size"], seed=old["seed"],
               goal_uv_spec="Full-frame D455 cx/W, cy/H standardized over training trials",
               effect="Counterfactual change in raw one-second base-X target (mm) per +31 px in v")
    res["checkpoints"] = {}
    for name, (_, _, saved) in models.items():
        path = getattr(args, name)
        digest = hashlib.sha256()
        with path.open("rb") as ckpt_file:
            for block in iter(lambda: ckpt_file.read(4 * 1024**2), b""):
                digest.update(block)
        res["checkpoints"][name] = dict(path=str(path.resolve()), sha256=digest.hexdigest(),
                                        best_step=saved["step"], validation=saved["validation"])
    subsets = {"heldout": [r for r in rows if r["heldout"]], "all_demos": rows}
    if args.release_x:
        reds = [r for r in rows if r["color"] == "red" and r["side"] == "right"]
        subsets.update(right_red=reds, right_red_heldout=[r for r in reds if r["heldout"]])
        res["right_red_trials"] = sorted({r["trial"] for r in reds})
        res["right_red_validation_trials"] = sorted({r["trial"] for r in reds if r["heldout"]})
    for name, subset in subsets.items():
        res[name] = {p: summarize([r for r in subset if r["phase"] == p], models)
                     for p in ("start", "carry_25", "carry_50", "carry_75", "push")}
    if args.live:
        live = live_pairs(args.live, args.alternate, models)
        write_rows(args.output/"live_pairs.csv", live)
        res["live"] = dict(run=str(args.live.resolve()), pairs=len(live),
                           recorded=json.loads((args.live/"result.json").read_text())["goal_xyxy_px"],
                           alternate=args.alternate)
        intervals = [("carry", 0, 400), ("push", 1000, 1200), ("last", 1200, 1419)]
        if args.live_release_tick:
            op = args.live_release_tick
            res["live"]["release_tick"] = op
            intervals.extend([("early", 0, op//3-1), ("middle", op//3, 2*op//3-1)])
        for phase, low, high in intervals:
            subset = [r for r in live if low <= r["tick"] <= high]
            if subset:
                res["live"][phase] = summarize(subset, models)
    (args.output/"summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
