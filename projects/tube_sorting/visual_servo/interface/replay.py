"""Read-only image/event replay and optional center inference, without devices."""

import json
from pathlib import Path

import cv2
import numpy as np

from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.types import Frame


def replay_task(task, *, model=None, output=None):
    task = Path(task)
    summary = json.loads((task/"summary.json").read_text())
    manifest = json.loads((task/"manifest.json").read_text())
    events = []
    truncated = False
    for line in (task/"events.jsonl").read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            truncated = True
    frames = []
    truncated_frames = False
    for line in (task/"frames.jsonl").read_text().splitlines():
        try:
            frames.append(json.loads(line))
        except ValueError:
            truncated_frames = True
    estimator = None
    if model:
        from tube_sorting.common.vision.grasp.center import LearnedCenter
        estimator = LearnedCenter(model)
    report = {"task_id": summary["task_id"], "execution_status": summary["execution_status"],
              "physical_outcome": summary["physical_outcome"], "event_count": len(events),
              "truncated_events": truncated, "truncated_frames": truncated_frames,
              "frames": [], "backend": "offline_replay"}
    for item in frames:
        path = (task/item["file"]).resolve()
        if not path.is_relative_to(task.resolve()):
            raise ValueError("Replay media path escapes the task directory")
        if item.get("encoding") == "npz":
            row = dict(item, readable=False)
            try:
                with np.load(path, allow_pickle=False) as arrays:
                    row.update(readable=True, arrays={k:list(arrays[k].shape) for k in arrays.files})
            except (OSError, ValueError) as error:
                row["read_error"] = str(error)
            report["frames"].append(row)
            continue
        image = cv2.imread(str(path))
        row = dict(item, readable=image is not None)
        if (estimator is not None and image is not None and item["role"] == "wrist"
                and image.shape[:2][::-1] == tuple(estimator.metadata["image_size"])):
            frame = Frame(item["role"], item["serial"], item["frame_number"], item["captured_at"], image)
            nearest = [e for e in events if e["kind"] == "center" and e.get("frame_number") == frame.number]
            hint = nearest[-1]["center_px"] if nearest else manifest["config"]["grasp"]["setpoint_px"]
            try:
                center = estimator.estimate(frame, hint, manifest["config"]["grasp"]["roi_size_px"])
                row.update(center_px=center.center_px.tolist(), confidence=center.confidence)
            except Exception as error:
                row["inference_error"] = str(error)
        report["frames"].append(row)
    if output:
        atomic_json(output, report)
    return report
