"""Export paired white-table picks, preserving the D455 source box as an ACT prompt."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np

from audit_placements import frame_count, require
from export_placements import CAMERAS, FPS, JOINTS, at, load_json, stream
from tube_box_transfer.placement_vision import boxes

STAGES = ("pickup_start_settled", "prepare_push", "back_above", "back_contact",
          "push_out", "push_clear", "grasp_above", "open_for_grasp", "grasp_pre",
          "grasp", "close_on_box", "lift", "handover", "handover_settled")
SIZE = (160, 120)


def export_camera(folder, camera, out, indices, capture, box, color):
    video = cv2.VideoCapture(str(folder/f"{camera}.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    n = capture["frames"][camera]["encoded"]
    with (folder/f"{camera}.frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    require(len(frames) == n and all(int(r["video_index"]) == i for i, r in enumerate(frames)), folder)
    require(indices.min() >= 0 and indices.max() < n, folder)
    buffer = np.empty((len(indices), SIZE[1], SIZE[0], 3), np.uint8)
    offset = 0
    first_box = None
    for k in range(n):
        require(video.grab(), (folder, camera, k))
        if offset >= len(indices) or indices[offset] != k:
            continue
        ok, frame = video.retrieve()
        require(ok and frame.shape == (480, 640, 3), (camera, k))
        if camera == CAMERAS[0]:
            if offset == 0:
                matched = [b for c, b in boxes(frame) if c == color and np.max(np.abs(np.subtract(b, box))) <= 5]
                require(len(matched) == 1, (folder, box, matched))
                first_box = matched[0]
            x, y, r, b = box
            cv2.rectangle(frame, (x,y), (r-1,b-1), (0,255,0), 3)
        rgb = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)[:, :, ::-1]
        while offset < len(indices) and indices[offset] == k:
            buffer[offset] = rgb
            offset += 1
    require(offset == len(indices) and not video.grab(), folder)
    video.release()
    out["observations/images/"+camera] = buffer
    out["video_indices/"+camera] = indices
    if camera == CAMERAS[0]:
        mask = np.zeros((480,640), np.uint8)
        cv2.rectangle(mask, (x,y), (r-1,b-1), 255, 3)
        solid = cv2.resize(mask, SIZE, interpolation=cv2.INTER_AREA) >= 175
        require(solid.sum() > 60 and np.all(buffer[:,solid,1] >= 175) and np.all(buffer[:,solid,::2] <= 80), folder)
    return first_box


def export(args):
    folder, root = args
    cv2.setNumThreads(1)
    meta = load_json(folder/"episode.json")
    capture = load_json(folder/"capture.json")
    sample = meta["cycle_sample"]
    trial = sample["trial"]
    require(meta["task"] == "pick_from_table" and meta["recording_start"] == STAGES[0]
            and capture["complete"] and capture["stop_reason"] == STAGES[-1]
            and load_json(folder/"result.json")["outcome"] == "success", folder)
    src = meta["source"]
    place = folder.parents[1]/"place_on_table"/folder.name
    mark = src["mark"]
    require(load_json(place/"episode.json")["cycle_id"] == meta["cycle_id"] == folder.name
            and load_json(place/"placement_mark/bbox.json")["bbox_xyxy_px"] == mark["bbox_xyxy_px"]
            and mark["camera"] == CAMERAS[0] and mark["image_size_px"] == [640,480]
            and src["color"] == sample["color"], folder)
    box = mark["bbox_xyxy_px"]
    require(0 < box[0] < box[2] < 640 and 0 < box[1] < box[3] < 480, folder)
    with (folder/"stages.csv").open() as f:
        stages = list(csv.DictReader(f))
    require(tuple(r["stage"] for r in stages) == STAGES, folder)
    stamps = np.array([int(r["source_stamp_ns"]) for r in stages])
    require(np.all(np.diff(stamps) > 0), folder)
    signals = {k: stream(folder/f"{k}.csv", fields) for k, fields in (
        ("joint_angles", JOINTS), ("gripper_feedback", ("width_m",)),
        ("tcp_pose", ("x_m","y_m","z_m","qx","qy","qz","qw")),
        ("action", (*JOINTS, "gripper_width_m")))}
    require(all(len(v[0]) == capture["samples"][k] for k,v in signals.items()), folder)
    action = signals.pop("action")
    cams = {c: stream(folder/f"{c}.frames.csv", ("video_index",), True) for c in CAMERAS}
    start = max(v[0][0] for v in (*signals.values(), *cams.values(), action))
    end = min(stamps[-1], *(v[0][-1] for v in (*signals.values(), *cams.values())))
    length = int((end-start)*FPS//10**9)
    require(length > 50, folder)
    ticks = start + np.arange(length+1, dtype=np.int64)*10**9//FPS
    now = ticks[:-1]
    qpos = np.column_stack([at(signals[k], now) for k in ("joint_angles", "gripper_feedback")]).astype("f4")
    targets = at(action, ticks[1:]).astype("f4")
    path = root/"episodes"/f"episode_{trial:02d}.hdf5"
    with h5py.File(path.with_suffix(".partial"), "w") as f:
        f.attrs.update(sim=False, source_episode=folder.name, fps=FPS, goal_bbox_xyxy_px=box,
                       goal_image_size_px=[640,480], collection_trial=json.dumps(sample), task=meta["task"])
        f["time_ns"] = now
        f["action"] = targets
        f["observations/qpos"] = qpos
        f["observations/qvel"] = np.diff(qpos, axis=0, prepend=qpos[:1])*FPS
        f["observations/tcp"] = at(signals["tcp_pose"], now)
        f["stage_id"] = np.searchsorted(stamps, ticks[1:], side="right")-1
        f.attrs["stage_names"] = json.dumps(STAGES)
        for cam, signal in cams.items():
            found = export_camera(folder, cam, f, at(signal, now)[:,0].astype(int),
                                  capture, box, sample["color"])
            if found is not None:
                observed = found
    path.with_suffix(".partial").replace(path)
    points = meta["resolved_table_points"]
    return dict(trial=trial, source=folder.name, split=sample["split"], color=sample["color"],
                weight=sample["weight_tier"], source_size=[640,480], goal_xyxy=box, first_seen=observed,
                stage_ticks=dict(zip(STAGES, np.searchsorted(ticks[1:], stamps).tolist())),
                observed_stage_ticks=dict(zip(STAGES, np.searchsorted(now, stamps).tolist())),
                push_end_y_mm=round(points["push_out"]["xyz_m"][1]*1000,3),
                p5_width_mm=round(float(qpos[-1,6])*1000,3), hdf5=path.name, marked_training_frames=length,
                raw_frames={k:v["encoded"] for k,v in capture["frames"].items()})


def render(args):
    folder, root, record = args
    x,y,r,b = record["goal_xyxy"]
    dest = root/"marked_d455"/f"trial_{record['trial']:02d}.mp4"
    subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-threads","1","-i",str(folder/"global_d455.mp4"),
                    "-vf",f"drawbox=x={x}:y={y}:w={r-x}:h={b-y}:color=lime:t=3", "-vsync","0",
                    "-c:v","libx264","-threads","2","-preset","veryfast","-crf","18",str(dest)], check=True)
    count = frame_count(dest)
    require(count == record["raw_frames"][CAMERAS[0]], dest)
    return dict(trial=record["trial"], video=dest.name, verified_frames=count)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--videos", action="store_true")
    cli.add_argument("--recordings", type=Path, default=Path("datasets/pick_from_table"))
    args = cli.parse_args()
    root = args.run
    root.mkdir(exist_ok=True, parents=True)
    if args.videos:
        rows = load_json(root/"audit.json")["episodes"]
        (root/"marked_d455").mkdir()
        jobs = [(args.recordings/r["source"],root,r) for r in rows]
        fn, dest = render, root/"videos.json"
    else:
        folders = sorted(args.recordings.glob("*/episode.json"))
        samples = [load_json(p)["cycle_sample"] for p in folders]
        require(sorted(s["trial"] for s in samples) == list(range(1,51)), "Expected one pick per trial")
        require(sorted(s["trial"] for s in samples if s["split"] == "validation") == [6,11,27,30,36], samples)
        (root/"episodes").mkdir(exist_ok=True)
        require(not (root/"audit.json").exists(), "Choose a new run")
        jobs = [(p.parent, root) for p in folders]
        fn, dest = export, root/"audit.json"
    rows = []
    with ProcessPoolExecutor(max_workers=5 if args.videos else 7) as pool:
        for r in pool.map(fn, jobs):
            print(r["trial"], r.get("verified_frames", r.get("marked_training_frames")), flush=True)
            rows.append(r)
    dest.write_text(json.dumps({"episodes":sorted(rows,key=lambda r:r["trial"])}, indent=2))


if __name__ == "__main__":
    main()
