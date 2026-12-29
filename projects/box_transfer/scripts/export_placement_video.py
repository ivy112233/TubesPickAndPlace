"""Export side-by-side ACT observations after control has stopped. No hardware imports."""
import argparse
from contextlib import closing
import logging
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

logger = logging.getLogger("tube_box_transfer.export_placement_video")


class PickupPreview:
    """Keep the displayed pickup views in RAM without queueing work during ACT."""

    def __init__(self):
        self.frames = []
        self.pending = None

    def sample(self, executor, stamp, image):
        if self.pending is None or self.pending.done():
            self.pending = executor.submit(self._compress, stamp, image)

    def _compress(self, stamp, image):
        try:
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                self.frames.append((stamp, encoded))
        except cv2.error as exc:
            logger.warning("跳过取盒预览帧。%s", exc)


def decode(blob, width):
    image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (480, width, 3):
        raise ValueError("相机记录的尺寸不符或图像损坏")
    return image


def timeline(rows, pickup, fps):
    """Timestamp the prelude relative to ACT tick zero, holding frames across gaps."""
    previous = None
    next_frame = 0
    for tick, started, left, right in rows:
        if previous is None:
            origin = started - tick / fps
            for stamp, jpg in pickup:
                index = round((stamp - origin) * fps)
                if index >= 0:
                    break
                if previous is None:
                    next_frame = index
                while next_frame < index:
                    yield previous
                    next_frame += 1
                previous = decode(jpg, 1280)
        pair = np.hstack((decode(left, 640), decode(right, 640)))
        while next_frame < tick:
            yield previous if previous is not None else pair
            next_frame += 1
        yield pair
        previous = pair
        next_frame += 1


def export_video(directory: Path, pickup=(), fps=30) -> Path:
    path = (directory/"act_trace.sqlite3").resolve()
    target = directory/"cameras.mp4"
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT tick, started_mono_s, d455_png, d435_png FROM ticks ORDER BY tick")
        with TemporaryDirectory(dir=directory) as tmp:
            movie = Path(tmp)/target.name
            command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-filter_threads", "1",
                       "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x480", "-r", str(fps),
                       "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-preset",
                       "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                       str(movie)]
            count = 0
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for image in timeline(rows, pickup, fps):
                    encoder.stdin.write(memoryview(image).cast("B"))
                    count += 1
            if encoder.returncode or not count or not movie.stat().st_size:
                raise RuntimeError(f"视频导出失败，帧数 {count}，ffmpeg 返回 {encoder.returncode}")
            movie.replace(target)
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="从已有 ACT 数据库导出策略阶段的双相机视频")
    cli.add_argument("directories", nargs="+", type=Path, help="一个或多个包含 act_trace.sqlite3 的验证目录")
    cv2.setNumThreads(1)
    for directory in cli.parse_args().directories:
        if (directory/"cameras.mp4").exists():
            print(f"保留已有视频 {directory/'cameras.mp4'}", flush=True)
            continue
        print(export_video(directory), flush=True)
