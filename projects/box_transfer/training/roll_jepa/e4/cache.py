"""Rebuild only the D455 stream, from unmarked raw frames, with no post-action label input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from common.diagnostics import configure_logging
from export_placements import stream
from ..inputs import SpatialFeatures, WEIGHTS, WEIGHTS_SHA
from ..prepare import PROJECT, SOURCES, manifest, sha256
from .features import Startup, global_rgb, mark, place_prompt
from .tracker import Tracker

DESIGN = Path(__file__).with_name("design.json")
PLAN = json.loads(DESIGN.read_text())
E2 = PROJECT / PLAN["baseline"]
FOLDERS = dict(place="place_on_table", pick="pick_from_table")


def source(task, row):
    return PROJECT / "datasets" / FOLDERS[task] / row["source"]


def plan(row):
    trial = json.loads((source("place", row) / "episode.json").read_text())["collection_trial"]
    if trial["trial"] != row["trial"]:
        raise ValueError("Unexpected task plan")
    return [1., trial["push_mm"], trial["x_mm"]]


def calibration():
    _, rows, held = manifest("place")
    training = [r for r in rows if r["trial"] not in held]
    x = np.array([plan(r) for r in training])
    y = np.array([np.array(r["goal_xyxy"]).reshape(2,2).mean(0) for r in training])
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != 3 or len(training) != 45:
        raise ValueError("Invalid calibration split")
    return dict(fit=[r["trial"] for r in training], held=held, coefficients=coef.tolist(),
                training_rmse_px=np.mean((y-x@coef)**2, axis=0)**.5)


def clock(task, root, row):
    folder = source(task, row)
    stamps, raw = stream(folder/"global_d455.frames.csv", ("video_index",), True)
    with h5py.File(root/"episodes"/row["hdf5"]) as f:
        times = f["time_ns"][:]
        idx = np.searchsorted(stamps, times, side="right")-1
        indices = raw[idx, 0].astype(int)
        if (idx[0] < 0 or np.any(stamps[idx] > times) or np.any(np.diff(indices) < 0)
                or len(times) != row["marked_training_frames"]):
            raise ValueError("Invalid D455 alignment")
        if task == "pick" and not np.array_equal(indices, f["video_indices/global_d455"][:]):
            raise ValueError("Different camera indices")
    return indices, times-stamps[idx], dict(zip(raw[:,0].astype(int), stamps))


def frames(task, root, row, coef):
    folder = source(task, row)
    indices, delay, timestamps = clock(task, root, row)
    video = folder/"global_d455.mp4"
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    startup = Startup()
    try:
        for i in range(indices[0]):
            if not cap.grab():
                raise ValueError(folder)
            if task == "pick" and i in timestamps:
                startup.step(timestamps[i], cap.retrieve()[1])
        prompt = place_prompt(plan(row) @ np.array(coef)) if task == "place" else startup.locked
        if prompt is None:
            raise ValueError(f"No stable box before {folder}")
        tracker = Tracker(task, prompt)
        images = np.empty((len(indices), 120, 160, 3), np.uint8)
        tracks = np.empty((len(indices), 6), np.float32)
        index = indices[0]-1
        for tick, desired in enumerate(indices):
            if desired > index:
                while index < desired:
                    if not cap.grab():
                        raise ValueError("Missing frame")
                    index += 1
                ok, raw = cap.retrieve()
                if not ok:
                    raise ValueError("Missing D455 frame")
                marked = mark(raw, prompt)
                rgb = global_rgb(task, marked)
            images[tick] = rgb
            tracks[tick] = tracker.step(marked)
    finally:
        cap.release()
    return images, dict(prompt=prompt, indices=indices, delay_ns=delay, tracks=tracks)


def file_cache(path, row, key):
    return path/f"{row['trial']:02d}.{key}"


def sources():
    return {p.name: sha256(p) for p in (Path(__file__), DESIGN, DESIGN.with_name("tracker.py"),
            DESIGN.with_name("features.py"), DESIGN.parents[1]/"inputs.py")}


@torch.inference_mode()
def prepare(run, task, coef, net, logger, workers):
    path = run/"cache"/task
    path.mkdir(parents=True, exist_ok=True)
    if (path/"manifest.json").exists():
        raise FileExistsError(path)
    root, rows, held = manifest(task)
    records = []
    # Bound in-flight decoded trajectories even on hosts with many free CPU cores.
    with ThreadPoolExecutor(workers) as pool:
        pending = {}
        for i, row in enumerate(rows):
            for j in range(i, min(i+workers, len(rows))):
                if j not in pending:
                    pending[j] = pool.submit(frames, task, root, rows[j], coef)
            images, tracks = pending.pop(i).result()
            visual = torch.cat([net(batch.cuda()).cpu()
                                for batch in torch.from_numpy(images).split(192)])
            npz, pt = (file_cache(path, row, k) for k in ("npz", "pt"))
            with npz.open("xb") as f:
                np.savez_compressed(f, **tracks)
            with pt.open("xb") as f:
                torch.save(visual, f)
            folder = source(task, row)
            records.append(dict(trial=i+1, source=row["source"], frames=len(images),
                                prompt=tracks["prompt"], tracked=int((tracks["tracks"][:, 4]>0).sum()),
                                max_age_ns=int(tracks["delay_ns"].max()),
                                video_sha256=sha256(folder/"global_d455.mp4"),
                                frames_sha256=sha256(folder/"global_d455.frames.csv"),
                                tracks_sha256=sha256(npz), visual_sha256=sha256(pt)))
            del images, visual
            if i == 0 or (i+1)%5 == 0:
                logger.info("D455 | %s | %d/50", task, i+1)
    index = dict(task=task, episodes=records, held=held, sources=sources(), audit_sha256=SOURCES[task][2],
                 weights_sha256=WEIGHTS_SHA, calibration_sha256=sha256(run/"cache/calibration.json"))
    (path/"manifest.json").write_text(json.dumps(index, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tasks", nargs="+", choices=tuple(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    run = args.run
    logger = configure_logging("tube_box_transfer", color=False)
    if sha256(run/"design.json") != sha256(DESIGN) or sha256(WEIGHTS) != WEIGHTS_SHA:
        parser.error("Protocol or frozen weights changed")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net = SpatialFeatures(WEIGHTS).cuda().to(memory_format=torch.channels_last).eval()
    cal = calibration()
    cal["training_rmse_px"] = cal["training_rmse_px"].tolist()
    path = run/"cache/calibration.json"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(cal,indent=2)+"\n")
    if cal != json.loads(path.read_text()):
        raise ValueError("Calibration changed")
    for task in args.tasks:
        prepare(run, task, cal["coefficients"], net, logger, args.workers)


if __name__ == "__main__":
    main()
