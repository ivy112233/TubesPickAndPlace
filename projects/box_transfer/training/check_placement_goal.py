"""Replay held-out carry observations with the recorded goal and a different table goal."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from export_placements import CAMERAS, at, stream
from train_placement import SIZE, load_checkpoint, make_batch, predict, read_trial


def marked_rgb(bgr: np.ndarray, box: list) -> np.ndarray:
    x, y, right, bottom = box
    marked = cv2.rectangle(bgr.copy(), (x, y), (right-1, bottom-1), (0, 255, 0), 3)
    rgb = cv2.cvtColor(cv2.resize(marked, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model, stats, saved = load_checkpoint(args.checkpoint)
    kind = saved["kind"]
    ids = saved["validation_trials"]
    records = {r["trial"]: r for r in json.loads((args.run/"audit.json").read_text())["episodes"]}
    centers = {i: np.array(records[i]["goal_xyxy"]).reshape(2, 2).mean(0) for i in ids}
    result = []
    for trial in ids:
        record = records[trial]
        alternate = max(ids, key=lambda i: np.linalg.norm(centers[i]-centers[trial]))
        raw = args.recordings / record["source"]
        h5 = args.run / "episodes" / record["hdf5"]
        data = read_trial(h5)
        with h5py.File(h5, "r") as f:
            ticks = f["time_ns"][:]
        with (raw/"stages.csv").open() as f:
            release = next(int(r["source_stamp_ns"]) for r in csv.DictReader(f) if r["stage"] == "open")
        # The early half of carry precedes release and any box entry into the goal.
        ts = np.linspace(0, np.searchsorted(ticks, release)//2, 6, dtype=int)
        points = [(trial, t) for t in ts]
        batch = make_batch({trial: data}, points, kind)
        camera = CAMERAS[0]
        history = batch["qpos"].shape[1]
        signal = stream(raw/f"{camera}.frames.csv", ("video_index",), real_only=True)
        capture = cv2.VideoCapture(str(raw/f"{camera}.mp4"))
        try:
            for t in np.unique(np.maximum(0, ts[:, None] - np.arange(history))):
                frame = int(at(signal, ticks[t:t+1])[0, 0])
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or not np.array_equal(marked_rgb(image, record["goal_xyxy"]), data[camera][t]):
                    raise ValueError(f"Source reconstruction differs at trial {trial}, tick {t}")
                data[camera][t] = marked_rgb(image, records[alternate]["goal_xyxy"])
        finally:
            capture.release()
        swapped = make_batch({trial: data}, points, kind)
        torch.manual_seed(42)
        correct = predict(kind, model, batch, stats)[:, :8, :6]
        torch.manual_seed(42)
        other = predict(kind, model, swapped, stats)[:, :8, :6]
        truth = torch.as_tensor(np.stack([data["action"][t:t+8, :6] for t in ts]), device="cuda")
        result.append(dict(trial=trial, alternative_trial=alternate, ticks=ts.tolist(),
                           correct_goal_deg=torch.rad2deg(correct-truth).abs().mean().item(),
                           swapped_goal_deg=torch.rad2deg(other-truth).abs().mean().item(),
                           prediction_change_deg=torch.rad2deg(correct-other).abs().mean().item()))
    path = args.checkpoint.parent / "goal_check.json"
    path.write_text(json.dumps(result, indent=2))
    print({k: np.mean([r[k] for r in result]) for k in result[0] if k.endswith("_deg")})


if __name__ == "__main__":
    main()
