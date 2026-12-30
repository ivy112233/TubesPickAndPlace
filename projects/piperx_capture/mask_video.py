"""Unmasked overhead video, per-frame CAN pairing and offline pixel annotations."""
from datetime import datetime
import json
from pathlib import Path
from queue import Full, Queue
import shutil
import threading

import cv2
import numpy as np

from .live import Frame
from .mask import DEFAULT_MARGIN, MIN_SPACING, SPLIT, Mask, base_flange
from .signals import FPS, HEIGHT, TOP, WIDTH

FORMAT = "piperx_mask_video_v1"
RESERVE = 512 * 1024**2


def write_json(path, data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x") as f:
        f.write(text + "\n")


def suggest(rows):
    """Prefer quiet frames around three distinct horizontal wrist positions."""
    x = np.array([row["wrist_x_px"] for row in rows])
    left, right = np.percentile(x, (5, 95))
    if right-left < 2*MIN_SPACING:
        left, right = x.min(), x.max()
    if right-left < 2*MIN_SPACING:
        return []
    # Penalize motion across the wrist, including depth, around the selected frame.
    xyz = np.array([row["wrist_base_m"] for row in rows])
    idx = np.arange(len(rows))
    motion = np.linalg.norm(xyz[np.minimum(idx+4, len(rows)-1)]-xyz[np.maximum(idx-4, 0)], axis=1)
    chosen = []
    for i, target in enumerate(np.linspace(left, right, 3)):
        score = np.abs(x-target) + np.minimum(motion*450, 15)
        if chosen:
            score[x < x[chosen[-1]]+MIN_SPACING] = np.inf
        score[x > x.max()-(2-i)*MIN_SPACING] = np.inf
        if not np.isfinite(score).any():
            return []
        chosen.append(int(np.argmin(score)))
    return chosen


class ClipWriter:
    """The D455 producer hands off immutable frames. Encoding never holds the rig lock."""
    def __init__(self, parent, config, optics):
        self.geometry = Mask(config, optics)
        self.folder = Path(parent)/datetime.now().strftime("mask_video_%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True, exist_ok=False)
        self.check_space()
        write_json(self.folder/"calibration.json", config)
        self.queue = Queue(maxsize=2*FPS)
        self.rows = []
        self.skipped = 0
        self.error = None
        self.worker = threading.Thread(target=self.encode, name="mask-video")
        self.worker.start()

    def check_space(self):
        if shutil.disk_usage(self.folder).free < RESERVE:
            raise OSError("可用空间不足 512 MiB，请更换录像目录")

    def enqueue(self, frame):
        if self.error:
            return
        if frame.joints is None:
            self.skipped += 1
            return
        try:
            self.queue.put_nowait(frame)
        except Full:
            self.error = OSError("写盘跟不上，无法保证视频和关节数据配对")

    def encode(self):
        try:
            writer = cv2.VideoWriter(str(self.folder/"d455.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                     FPS, (WIDTH, HEIGHT))
            try:
                if not writer.isOpened():
                    raise OSError("无法启动 MJPEG 视频编码器")
                with (self.folder/"frames.jsonl").open("x") as out:
                    while True:
                        frame = self.queue.get()
                        if frame is None:
                            break
                        i = len(self.rows)
                        if i % FPS == 0:
                            self.check_space()
                            out.flush()
                        wrist = base_flange(frame.joints)[:3, 3]
                        row = dict(index=i, frame_number=frame.number, stamp_ns=frame.stamp,
                                   joints_rad=list(frame.joints), wrist_base_m=wrist.tolist(),
                                   wrist_x_px=self.geometry.wrist_x(wrist))
                        writer.write(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
                        out.write(json.dumps(row, allow_nan=False)+"\n")
                        self.rows.append(row)
            finally:
                writer.release()
        except Exception as exc:
            self.error = exc

    def close(self):
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except Full:
                continue
        self.worker.join()

    def finish(self):
        self.close()
        if self.error:
            raise self.error
        if not self.rows:
            raise ValueError("没有配对成功的帧，请等待设备就绪再录像")
        cap = cv2.VideoCapture(str(self.folder/"d455.avi"))
        try:
            if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(self.rows):
                raise OSError("视频帧数与关节记录不符，未完成保存")
        finally:
            cap.release()
        start, end = self.rows[0], self.rows[-1]
        info = dict(format=FORMAT, frames=len(self.rows), fps=FPS, size=[WIDTH, HEIGHT],
                    elapsed_s=(end["stamp_ns"]-start["stamp_ns"])*1e-9,
                    skipped_feedback=self.skipped, suggested_indices=suggest(self.rows))
        write_json(self.folder/"manifest.json", info)
        return self.folder


def read_clip(folder):
    folder = Path(folder)
    info = json.loads((folder/"manifest.json").read_text())
    if info.get("format") != FORMAT or info["size"] != [WIDTH, HEIGHT]:
        raise ValueError("请选择本项目保存的遮罩录像")
    cfg = json.loads((folder/"calibration.json").read_text())
    Mask(cfg)
    with (folder/"frames.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    if not rows or len(rows) != info["frames"]:
        raise ValueError("关节记录不完整")
    for i, row in enumerate(rows):
        q = np.asarray(row["joints_rad"], float)
        if (row["index"] != i or q.shape != (6,) or not np.isfinite(q).all()
                or (i and (rows[i-1]["stamp_ns"] >= row["stamp_ns"]
                           or rows[i-1]["frame_number"] >= row["frame_number"]))):
            raise ValueError("视频配对索引或关节记录异常")
    return cfg, rows


def apply_labels(config, rows, labels, *, simulated=False):
    """Lift measured palm corners (original 640x480 pixels) into the saved projection plane."""
    geometry = Mask(config, simulated=simulated)
    saved = []
    for sample in labels["samples"]:
        index = sample["index"]
        if type(index) is not int or not 0 <= index < len(rows):
            raise ValueError("标注帧索引超出范围")
        q = rows[index]["joints_rad"]
        wrist = base_flange(q)[:3, 3]
        uv = np.array(sample["palm_px"], float)
        if uv.shape != (4, 2) or not np.isfinite(uv).all():
            raise ValueError("每帧需要四个有序手掌顶点")
        z = float(sample.get("z_offset_m", -.05))
        geometry.corners[:, 2] = z
        palm = [[*geometry.plane_xy(p, wrist), z] for p in uv]
        saved.append(dict(wrist_x_px=geometry.wrist_x(wrist), palm_m=palm,
                          entry_px=sample["entry_px"]))
    result = dict(config, mask_method=SPLIT, entry_edge=labels["entry_edge"],
                  forearm_margin_px=labels.get("forearm_margin_px", DEFAULT_MARGIN),
                  arm_samples=sorted(saved, key=lambda s: s["wrist_x_px"]))
    if "preserve_robot" in labels:
        result["preserve_robot"] = labels["preserve_robot"]
    result.pop("wrist_polygon_m", None)
    mask = Mask(result, simulated=simulated)
    for sample in labels["samples"]:
        mask.stencil(rows[sample["index"]]["joints_rad"])
    return result


class Replay:
    """Read exactly the RGB and the angles of the requested frame, without hardware."""
    def __init__(self, folder):
        self.folder = Path(folder)
        config, self.rows = read_clip(self.folder)
        labels = self.folder/"labels.json"
        self.annotated = labels.is_file()
        self.config = config
        if self.annotated:
            data = json.loads(labels.read_text())
            self.config = apply_labels(config, self.rows, data)
            indices = [sample["index"] for sample in data["samples"]]
            self.suggestions = sorted(indices, key=lambda i: self.rows[i]["wrist_x_px"])
        else:
            self.suggestions = suggest(self.rows)
        self.optics = {TOP: self.config["camera"]}
        self.index = 0
        self.cached = None
        self.video = cv2.VideoCapture(str(self.folder/"d455.avi"))
        if not self.video.isOpened() or int(self.video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(self.rows):
            self.close()
            raise ValueError("视频和对应的关节帧数不匹配")

    def snapshot(self):
        if self.cached is None or self.cached[0] != self.index:
            i = self.index
            if int(self.video.get(cv2.CAP_PROP_POS_FRAMES)) != i:
                if not self.video.set(cv2.CAP_PROP_POS_FRAMES, i):
                    raise ValueError("视频定位失败")
            ok, image = self.video.read()
            if (not ok or image.shape != (HEIGHT, WIDTH, 3)
                    or int(self.video.get(cv2.CAP_PROP_POS_FRAMES)) != i+1):
                raise ValueError(f"视频第 {i+1} 帧读取失败")
            row = self.rows[i]
            frame = Frame(row["stamp_ns"], row["frame_number"], cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                          tuple(row["joints_rad"]), None)
            self.cached = i, frame
        return {TOP: self.cached[1]}, {}, ""

    def close(self):
        self.video.release()
