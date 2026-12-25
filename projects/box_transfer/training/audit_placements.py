"""Audit the 50 formal trials and render full-length marked D455 video copies."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np

from export_placements import CAMERAS, JOINTS, load_json, stream


def require(ok: bool, message: object) -> None:
    if not ok:
        raise ValueError(message)


def frame_count(path: Path) -> int:
    return int(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)
    ], text=True).strip())


def audit_source(folder: Path, output: Path) -> dict:
    episode = load_json(folder / "episode.json")
    capture = load_json(folder / "capture.json")
    mark = load_json(folder / "placement_mark/bbox.json")
    result = load_json(folder / "result.json")
    trial = episode["collection_trial"]["trial"]
    require(capture["complete"] and capture["stop_reason"] == "box_settled", folder)
    require(episode["target"]["bbox_xyxy_px"] == mark["bbox_xyxy_px"] and
            result["settled_frame"] == mark["frame_index"] and mark["camera"] == CAMERAS[0], folder)
    x, y, right, bottom = mark["bbox_xyxy_px"]
    width, height = mark["image_size_px"]
    require(0 <= x < right <= width and 0 <= y < bottom <= height, folder)
    counts = {}
    for camera, model in zip(CAMERAS, ("d455", "d435")):
        require(episode["selected_cameras"][camera]["model"] == model, folder)
        with (folder / f"{camera}.frames.csv").open() as f:
            frames = list(csv.DictReader(f))
        counts[camera] = frame_count(folder / f"{camera}.mp4")
        require(counts[camera] == len(frames) == capture["frames"][camera]["encoded"] and
                all(int(r["video_index"]) == i for i, r in enumerate(frames)), folder)
        if camera == CAMERAS[0]:
            reference = frames[mark["frame_index"]]
            require(reference["is_fill"] == "0" and
                    int(reference["source_stamp_ns"]) == mark["source_stamp_ns"], folder)
    for name, fields in {"joint_angles": JOINTS, "gripper_feedback": ("width_m",),
                         "action": (*JOINTS, "gripper_width_m"),
                         "tcp_pose": ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")}.items():
        counts[name] = len(stream(folder / f"{name}.csv", fields)[0])
        require(counts[name] == capture["samples"][name], folder)

    dest = output / f"trial_{trial:02d}.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "2",
                    "-i", str(folder / "global_d455.mp4"), "-vf",
                    f"drawbox=x={x}:y={y}:w={right-x}:h={bottom-y}:color=lime:t=3",
                    "-vsync", "0", "-c:v", "libx264", "-threads", "2",
                    "-preset", "veryfast", "-crf", "18", str(dest)], check=True)
    require(frame_count(dest) == counts[CAMERAS[0]], dest)
    return dict(trial=trial, source=folder.name, counts=counts, goal_xyxy=mark["bbox_xyxy_px"],
                source_size=mark["image_size_px"], marked_raw_video=dest.name)


def audit_export(path: Path, record: dict) -> None:
    with h5py.File(path, "r") as f:
        require(f.attrs["source_episode"] == record["source"], path)
        n = len(f["time_ns"])
        require(n > 1 and np.all(np.diff(f["time_ns"][:]) > 0), path)
        for key in ("action", "observations/qpos", "observations/qvel"):
            require(f[key].shape == (n, 7) and np.isfinite(f[key][:]).all(), path)
        images = f["observations/images"]
        shape = images[CAMERAS[0]].shape
        require(shape == images[CAMERAS[1]].shape == (n, 240, 320, 3), path)
        require(list(f.attrs["goal_bbox_xyxy_px"]) == record["goal_xyxy"], path)
        width, height = record["source_size"]
        mask = np.zeros((height, width), np.uint8)
        x, y, r, b = record["goal_xyxy"]
        cv2.rectangle(mask, (x,y), (r-1,b-1), 255, 3)
        solid = cv2.resize(mask, (shape[2],shape[1]), interpolation=cv2.INTER_AREA) == 255
        require(np.any(solid), path)
        for i in range(0, n, 32):
            block = images[CAMERAS[0]][i:i+32]
            require(np.all(block[:, solid] == [0,255,0]), f"Missing green outline in {path} at {i}")
        record.update(hdf5=path.name, marked_training_frames=n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage", choices=["source", "export"])
    args = parser.parse_args()
    if args.stage == "source":
        videos = args.run / "marked_d455"
        videos.mkdir()
        selected, excluded = [], {}
        for folder in sorted(p for p in args.recordings.iterdir() if p.is_dir()):
            outcome = load_json(folder / "result.json")["outcome"]
            if outcome == "success":
                selected.append(folder)
            else:
                excluded[folder.name] = outcome
        ids = [load_json(p/"episode.json")["collection_trial"]["trial"] for p in selected]
        require(sorted(ids) == list(range(1, 51)), "Expected exactly one success for each trial 1–50")
        with ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(lambda p: audit_source(p, videos), selected))
        (args.run / "sources.json").write_text(json.dumps(dict(episodes=records, excluded=excluded), indent=2))
    else:
        report = load_json(args.run / "sources.json")
        episodes = args.run / "episodes"
        require(len(list(episodes.glob("episode_*.hdf5"))) == len(report["episodes"]) == 50, episodes)
        for i, record in enumerate(report["episodes"]):
            audit_export(episodes / f"episode_{i}.hdf5", record)
        (args.run / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
