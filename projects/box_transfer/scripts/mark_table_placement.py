#!/usr/bin/env python3
"""Save a placed box's D455 bounding box and a goal overlay on the initial view."""
import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


def mark(directory: Path, frame_index=None, bbox=None, *, method="operator", initial_index=None):
    manifest = json.loads((directory / "episode.json").read_text())
    if manifest["task"] != "place_on_table" or "global_d455" not in manifest["selected_cameras"]:
        raise ValueError("需要本条 place_on_table 采集的 D455 视频")
    capture = json.loads((directory / "capture.json").read_text())
    if not capture["complete"]:
        raise ValueError("该条采集没有完整结束")
    dest = directory / "placement_mark"
    if dest.exists():
        raise FileExistsError(dest)
    with (directory / "global_d455.frames.csv").open() as f:
        real = [r for r in csv.DictReader(f) if r["is_fill"] == "0"]
    if not real:
        raise ValueError("缺少真实 D455 帧")
    by_index = {int(r["video_index"]): r for r in real}
    first = int(real[0]["video_index"])
    if initial_index is not None:
        if initial_index not in by_index:
            raise ValueError("参考图必须为真实 D455 帧")
        first = initial_index
    final = int(real[-1]["video_index"]) if frame_index is None else frame_index
    if final not in by_index:
        raise ValueError("请选用索引表中的非补帧图像")
    video = cv2.VideoCapture(str(directory / "global_d455.mp4"))
    def read(index):
        video.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = video.read()
        if not ok:
            raise ValueError(f"D455 视频中无法读取帧 {index}")
        return image
    try:
        initial, placed = read(first), read(final)
    finally:
        video.release()
    h, w = placed.shape[:2]
    if bbox is None:
        title = "Select the moved box after push, ENTER to save, ESC to cancel"
        try:
            x, y, width, height = cv2.selectROI(title, placed, fromCenter=False)
        finally:
            cv2.destroyAllWindows()
        bbox = (x, y, x + width, y + height)
    left, top, right, bottom = map(int, bbox)
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("框选已取消或矩形超出 D455 原图")
    label = dict(camera="global_d455", video="global_d455.mp4", image_size_px=[w, h],
                 frame_index=final, source_stamp_ns=int(by_index[final]["source_stamp_ns"]),
                 initial_frame_index=first, bbox_xyxy_px=[left, top, right, bottom],
                 coordinate_convention="top-left origin, right and bottom exclusive",
                 target="final placed box", annotation_method=method)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / "placement_mark"
        stage.mkdir()
        for name, img in [("final_box.png", placed), ("initial_goal.png", initial)]:
            cv2.rectangle(img, (left, top), (right-1, bottom-1), (0, 255, 0), 2)
            if not cv2.imwrite(str(stage / name), img):
                raise OSError(f"写入 {name} 失败")
        if (manifest.get("collection_trial") or {}).get("supplement"):
            goal_video = stage / "global_d455_goal.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "2",
                            "-i", str(directory / "global_d455.mp4"), "-vf",
                            f"drawbox=x={left}:y={top}:w={right-left}:h={bottom-top}:color=lime:t=3",
                            "-vsync", "0", "-c:v", "libx264", "-threads", "2",
                            "-preset", "veryfast", "-crf", "18", str(goal_video)], check=True)
            marked = cv2.VideoCapture(str(goal_video))
            try:
                if int(marked.get(cv2.CAP_PROP_FRAME_COUNT)) != capture["frames"]["global_d455"]["encoded"]:
                    raise ValueError("D455 全程标框副本与原始录制帧数不一致")
            finally:
                marked.release()
            label["marked_video"] = goal_video.name
        (stage / "bbox.json").write_text(json.dumps(label, indent=2))
        stage.rename(dest)
    return dest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("episode", type=Path)
    cli.add_argument("--frame", type=int, help="无遮挡的推盒后真实帧号，默认最后一帧")
    cli.add_argument("--bbox", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    args = cli.parse_args()
    print(mark(args.episode, args.frame, args.bbox))


if __name__ == "__main__":
    main()
