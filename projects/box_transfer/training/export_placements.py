"""Convert completed P5-to-settle recordings to aligned single-arm HDF5 episodes."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


CAMERAS = ("global_d455", "wrist_d435_1")
JOINTS = tuple(f"joint{i}_rad" for i in range(1, 7))
FPS = 30


def load_json(path):
    return json.loads(path.read_text())


def stream(path, fields, real_only=False):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if not real_only or r["is_fill"] == "0"]
    timestamps = np.array([int(r["source_stamp_ns"]) for r in rows], dtype=np.int64)
    values = np.array([[float(r[k]) for k in fields] for r in rows], dtype=np.float64)
    if not len(rows) or np.any(np.diff(timestamps) < 0) or not np.isfinite(values).all():
        raise ValueError(f"Empty, unordered or invalid samples in {path}")
    return timestamps, values


def at(signal, grid):
    stamps, values = signal
    indices = np.searchsorted(stamps, grid, side="right") - 1
    if np.any(indices < 0):
        raise ValueError("No causal sample available")
    return values[indices]


def write_images(group, path, indices, size, mark):
    capture = cv2.VideoCapture(str(path))
    width, height = size
    dataset = group.create_dataset(path.stem, (len(indices), height, width, 3), 'u1',
                                   chunks=(1, height, width, 3), compression="lzf")
    last = -1
    try:
        for i, target in enumerate(indices):
            if target != last:
                while last < target:
                    if not capture.grab():
                        raise ValueError(f"Missing video frame {target} in {path}")
                    last += 1
                ok, image = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {last} from {path}")
                if mark:
                    if list(image.shape[1::-1]) != mark["image_size_px"]:
                        raise ValueError("Goal box and D455 dimensions differ")
                    x0, y0, x1, y1 = mark["bbox_xyxy_px"]
                    cv2.rectangle(image, (x0, y0), (x1-1, y1-1), (0, 255, 0), 3)
                rgb = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            dataset[i] = rgb
    finally:
        capture.release()


def export_one(folder, dest, size):
    import h5py

    manifest = load_json(folder/"episode.json")
    mark = load_json(folder/"placement_mark/bbox.json")
    if manifest["task"] != "place_on_table" or mark["camera"] != CAMERAS[0]:
        raise ValueError(f"Expected a marked placement episode at {folder}")
    joints = stream(folder/"joint_angles.csv", JOINTS)
    grip = stream(folder/"gripper_feedback.csv", ("width_m",))
    action = stream(folder/"action.csv", (*JOINTS, "gripper_width_m"))
    cameras = {c: stream(folder/f"{c}.frames.csv", ("video_index",), True) for c in CAMERAS}
    start = max(s[0][0] for s in (joints, grip, action, *cameras.values()))
    end = min(mark["source_stamp_ns"], *(s[0][-1] for s in (joints, grip, *cameras.values())))
    length = int((end-start)*FPS//1_000_000_000)
    if length < 2:
        raise ValueError(f"No usable synchronized interval in {folder}")
    ticks = start + np.arange(length+1, dtype=np.int64)*1_000_000_000//FPS
    now = ticks[:-1]
    qpos = np.column_stack([at(joints, now), at(grip, now)]).astype('f4')
    # An observation uses only information already available. The label is the
    # commanded target held at the end of the following control interval.
    actions = at(action, ticks[1:]).astype('f4')
    with h5py.File(dest, "x") as out:
        out.attrs.update(sim=False, fps=FPS, source_episode=folder.name,
                         goal_bbox_xyxy_px=mark["bbox_xyxy_px"], goal_image_size_px=mark["image_size_px"],
                         parameters=json.dumps(manifest["parameters"]),
                         collection_trial=json.dumps(manifest.get("collection_trial")))
        if manifest.get("mass_g") is not None:
            out.attrs["mass_g"] = manifest["mass_g"]
        out["time_ns"] = now
        out["action"] = actions
        obs = out.create_group("observations")
        obs["qpos"] = qpos
        obs["qvel"] = np.diff(qpos, axis=0, prepend=qpos[:1])*FPS
        images = obs.create_group("images")
        for camera, signal in cameras.items():
            indices = at(signal, now)[:, 0].astype(int)
            write_images(images, folder/f"{camera}.mp4", indices, size, mark if camera == CAMERAS[0] else None)
    return length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        output = Path(tmp)/"export"
        output.mkdir()
        episodes = 0
        for result in sorted(args.recordings.glob("*/result.json")):
            if load_json(result).get("outcome") != "success" or not load_json(result.parent/"capture.json")["complete"]:
                continue
            length = export_one(result.parent, output/f"episode_{episodes}.hdf5", (320, 240))
            print(f"{result.parent.name} -> episode_{episodes}.hdf5 ({length} steps)", flush=True)
            episodes += 1
        if not episodes:
            parser.error("No successful completed placements")
        output.rename(args.output)


if __name__ == "__main__":
    main()
