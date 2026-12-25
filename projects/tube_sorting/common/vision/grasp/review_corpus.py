"""Build an unreviewed mouth-center corpus from original V1.6 tracking frames."""

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np

from .center import roi_bounds, roi_size_from_pitch
from .learning import SCHEMA
from tube_sorting.common.recording.storage import atomic_json


def build_review_corpus(results, output, *, expected_serial, per_attempt=6,
                        max_per_session=80, session_splits=None):
    """Old tracker outputs are display hints only, never reviewed labels.

    Group by acquisition date, keeping all attempts from one day in one split.
    A supplied date-to-split map may tighten this if a setup spans several days.
    """
    results, output = Path(results).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite a review corpus")
    if per_attempt < 1 or max_per_session < 1:
        raise ValueError("Sampling limits must be positive")
    groups = defaultdict(list)
    skipped = Counter()
    for trace in sorted(results.rglob("tracking_trace.jsonl")):
        if trace.parent.name != "tapir_tracking":
            continue
        parts = trace.relative_to(results).parts
        day = parts[0]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            skipped["no_acquisition_date"] += 1
            continue
        attempt = trace.parent.parent
        metadata_path = attempt/"v1_manifest.json"
        if not metadata_path.exists():
            skipped["manifest_missing"] += 1
            continue
        metadata = json.loads(metadata_path.read_text())
        arguments = metadata.get("arguments", {})
        if metadata.get("camera_serials", {}).get("wrist") != str(expected_serial):
            skipped["camera_serial_mismatch"] += 1
            continue
        if arguments.get("box") != 1:
            skipped["not_source_box"] += 1
            continue
        rows = {}
        for line in trace.read_text().splitlines():
            try:
                row = json.loads(line)
                rows[int(row["frame"])] = row
            except (ValueError, KeyError):
                skipped["damaged_trace_line"] += 1
        candidates = []
        for path in sorted(trace.parent.glob("frame_*_raw.png")):
            match = re.fullmatch(r"frame_(\d+)_raw\.png", path.name)
            if match is None or int(match[1]) not in rows:
                continue
            row = rows[int(match[1])]
            hint = np.asarray(row.get("last_accepted_center_px"), dtype=float)
            if hint.shape != (2,) or not np.isfinite(hint).all():
                skipped["hint_missing"] += 1
                continue
            candidates.append((path, row, hint, arguments.get("slot")))
        if not candidates:
            continue
        indices = np.linspace(0, len(candidates)-1, min(per_attempt, len(candidates)), dtype=int)
        groups[day].extend(candidates[i] for i in sorted(set(indices)))
    days = sorted(groups)
    if len(days) < 3:
        raise ValueError("At least three acquisition-day groups are required for separate train/validation/test data")
    if session_splits is None:
        # Hold out whole recent days. No model or label determines the split.
        session_splits = {day:("test" if i == len(days)-1 else "validation" if i == len(days)-2 else "train")
                          for i, day in enumerate(days)}
    if any(session_splits.get(day) not in {"train", "validation", "test"} for day in days):
        raise ValueError("The split map must assign every acquisition date")
    records, seen_pixels = [], set()
    for day in days:
        candidates = groups[day]
        indices = np.linspace(0, len(candidates)-1, min(max_per_session, len(candidates)), dtype=int)
        for index in sorted(set(indices)):
            path, row, hint, slot = candidates[index]
            pixels = cv2.imread(str(path))
            if pixels is None or pixels.shape != (480, 640, 3):
                skipped["not_640x480_rgb"] += 1
                continue
            if not 0 <= hint[0] < 640 or not 0 <= hint[1] < 480:
                skipped["hint_outside_image"] += 1
                continue
            digest = hashlib.sha256(pixels.tobytes()).hexdigest()
            if digest in seen_pixels:
                skipped["duplicate_pixels"] += 1
                continue
            seen_pixels.add(digest)
            pitch = row.get("pitch_px")
            roi_size = roi_size_from_pitch(pitch) if isinstance(pitch, (float, int)) and np.isfinite(pitch) and pitch > 0 else 96
            records.append({
                "image":os.path.relpath(path, output.parent),
                "image_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                "image_pixels_sha256":digest,
                "session_id":f"v1_6_{day}", "split":session_splits[day],
                "status":"needs_review", "points_px":[[0., 0.]], "visible":[False],
                "reviewed_points":[False], "roi_xyxy":list(roi_bounds(hint, roi_size, pixels.shape)),
                "roi_size_px":roi_size, "legacy_pitch_px":pitch,
                "proposal_px":[hint.tolist()], "proposal_source":"legacy_tracker_not_ground_truth",
                "target_slot":slot, "camera_serial":str(expected_serial),
                "source_frame_number":row.get("source_frame_number"), "timestamp":row.get("timestamp"),
                "legacy_accepted":row.get("accepted"), "legacy_failure":row.get("reason"),
                "legacy_trace":os.path.relpath(path.parent/"tracking_trace.jsonl", output.parent),
            })
    counts = Counter(record["split"] for record in records)
    if any(counts[split] == 0 for split in ["train", "validation", "test"]):
        raise ValueError("Deduplication/filtering left an empty split; collect or select additional sessions")
    report = {"images":len(records), "per_split":dict(counts), "sessions":session_splits,
              "skipped":dict(skipped), "reviewed":0,
              "note":"Historical predictions are hints only; manually review every keypoint before training."}
    atomic_json(output, {"schema":SCHEMA, "image_size":[640,480], "keypoints":["mouth_center"],
                         "selection_report":report, "records":records})
    return report
