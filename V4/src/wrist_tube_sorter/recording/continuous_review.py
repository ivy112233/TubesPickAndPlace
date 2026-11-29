"""Offline annotated review video; optical flow never reads this compressed media."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap

import cv2
import numpy as np

from .continuous_rgb import load_capture, read_rgb
from .storage import atomic_json


def annotate(image, row, first_stamp, *, event=None, result=None, failure=None):
    """Render onto a copy, keeping original PNG pixels untouched."""
    view = image.copy()
    if result is not None:
        for key, color in (("prediction_px", (255, 255, 0)), ("center_px", (0, 255, 0))):
            if result.get(key) is not None:
                cv2.drawMarker(view, tuple(np.rint(result[key]).astype(int)), color,
                               cv2.MARKER_CROSS, 14, 1)
        for point in result.get("to_points_px", []):
            cv2.circle(view, tuple(np.rint(point).astype(int)), 2, (0, 255, 255), -1)
    cv2.rectangle(view, (0, 0), (view.shape[1], 60), (18, 18, 18), -1)
    elapsed = row["host_monotonic_s"]-first_stamp
    lines = [f"t={elapsed:.3f}s | index={row['index']} | HW frame={row['source_frame_number']}",
             f"phase={row['phase']}",
             f"SDK time(ms)={row['source_timestamp_ms']} | "
             f"exposure metadata(raw)={row['metadata'].get('actual_exposure')}"]
    for i, line in enumerate(lines):
        cv2.putText(view, line, (6, 15+18*i), cv2.FONT_HERSHEY_SIMPLEX, .4, (230, 230, 230), 1)
    if event is not None:
        detail = event.get("recovery", {}).get("event", event.get("phase", event["kind"]))
        cv2.putText(view, f"event={detail}".encode("ascii", "replace").decode()[:95],
                    (6, view.shape[0]-46), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 255), 1)
    if failure is not None and row["index"] >= failure["index"]:
        message = f"LK stopped at index {failure['index']}: {failure.get('error', 'rejected')}"
        for i, line in enumerate(textwrap.wrap(message, 88)[:2]):
            cv2.putText(view, line, (6, view.shape[0]-26+16*i),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 80, 255), 1)
    return view


def render_review(capture: Path, output: Path, *, replay: Path | None = None) -> dict:
    capture, output = Path(capture).resolve(), Path(output).resolve()
    if not (capture / "manifest.json").exists():
        capture = capture / "capture"
    manifest, rows, events = load_capture(capture)
    if not rows:
        raise ValueError("No original frames for review")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg unavailable; original PNGs and indices are still usable")
    output.mkdir(parents=True, exist_ok=False)
    updates, failure = {}, None
    if replay is not None:
        path = Path(replay)
        data = json.loads((path / "result.json" if path.is_dir() else path).read_text())
        if Path(data["summary"]["capture"]).resolve() != capture:
            raise ValueError("Replay and review must refer to the same original capture")
        updates = {item["index"]: item for item in data["updates"]}
        updates[data["summary"]["seed_index"]] = data["summary"]["seed"]
        failure = data["summary"]["first_failure"]
    relevant = sorted((e for e in events if e["kind"] in (
        "phase", "tracking_recovery", "hold", "exception", "experiment_end")),
        key=lambda e: e["host_monotonic_s"])
    gaps = np.diff([r["host_monotonic_s"] for r in rows])
    tail = float(np.median(gaps)) if len(gaps) else 1./manifest["camera"]["fps"]
    event_index, current_event = 0, None
    with tempfile.TemporaryDirectory(prefix=".review_frames_", dir=output) as folder:
        folder = Path(folder)
        entries = ["ffconcat version 1.0"]
        for i, row in enumerate(rows):
            while event_index < len(relevant) and relevant[event_index]["host_monotonic_s"] <= row["host_monotonic_s"]:
                current_event = relevant[event_index]
                event_index += 1
            view = annotate(read_rgb(row), row, rows[0]["host_monotonic_s"],
                            event=current_event, result=updates.get(row["index"]), failure=failure)
            name = f"frame_{i:08d}.png"
            if not cv2.imwrite(str(folder / name), view):
                raise OSError("Cannot write temporary annotated review frame")
            duration = gaps[i] if i < len(gaps) else tail
            # Older ffmpeg concat demuxers cannot set PNG's 25-Hz time
            # base. Stretch first, then rescale in a microsecond filter
            # time base so 30-Hz inputs do not collapse onto duplicate PTS.
            entries += [f"file '{name}'", f"duration {duration*1000:.9f}"]
            if i == 0:
                cv2.imwrite(str(output / "first_frame.jpg"), view)
        entries += [f"file '{name}'"]
        (folder / "frames.ffconcat").write_text("\n".join(entries)+"\n")
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "concat",
                   "-safe", "1", "-i", "frames.ffconcat",
                   "-vf", "settb=AVTB,setpts=(PTS-STARTPTS)/1000", "-vsync", "vfr",
                   "-enc_time_base", "1:1000000",
                   "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "20",
                   "-pix_fmt", "yuv420p", "-video_track_timescale", "1000000",
                   "-movflags", "+faststart", str(output / "review.mp4")]
        process = subprocess.run(command, cwd=folder, capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(f"ffmpeg review failed: {process.stderr[-3000:]}")
    report = {"source_capture": str(capture), "indexed_frames": len(rows),
              "recording_complete": manifest.get("recording_complete", False),
              "review_video": str(output / "review.mp4"),
              "time_axis": "host monotonic SDK receipt time; VFR with at most 40us concat quantization",
              "final_frame_hold_s": tail, "algorithm_input": "original indexed PNG only",
              "replay": None if replay is None else str(Path(replay).resolve()),
              "first_failure": failure}
    atomic_json(output / "review.json", report)
    return report
