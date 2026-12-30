"""Bounded raw writer and offline, causal box_transfer-compatible export."""
from itertools import count
from contextlib import nullcontext
import json
import os
from pathlib import Path
from queue import Queue, Full
import shutil
from threading import Thread
import time

import cv2
import h5py
import numpy as np

from .mask import masked
from .recorded_mask import RecordedMasks
from .signals import (CAMERAS, CAMERA_TIMEOUT_NS, FIELDS, FPS, HEIGHT, IDS,
                      LEGACY_ROBOT, ROBOT, SERIALS, TIMEOUT_NS, TOP, WIDTH, Sample,
                      check_mode, previous, robot_row, ticks, validate)
from .synchronization import (NO_DEVICE_TIME, TIMING, VERSION, align, camera_times,
                              save_feedback)

SIZE = (320, 240)
DEFAULT_JPEG_QUALITY = 90
SOURCE = "next_measured_qpos"
# Keep enough space for the bounded queue and one further second of uncompressed frames.
RESERVE = 2 * FPS * WIDTH * HEIGHT * (3 * len(CAMERAS) + 1)
TRAIN_BYTES_PER_FRAME = SIZE[0] * SIZE[1] * 3 * len(CAMERAS)


def append(ds, value):
    n = len(ds)
    ds.resize(n+1, axis=0)
    ds[n] = value


def encode_jpeg(rgb, quality):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok or data.size == 0:
        raise OSError("JPEG 编码失败，终止本段")
    return data.reshape(-1)


def image_dataset(group):
    """Legacy files and lossless takes use rgb. Each rgb_jpeg row is one complete JPEG."""
    if ("rgb" in group) == ("rgb_jpeg" in group):
        raise ValueError(f"{group.name} 缺少图像或存储格式不明确")
    return group["rgb_jpeg" if "rgb_jpeg" in group else "rgb"]


def read_rgb(group, index):
    """Random frame access shared by the reviewer and exporter, always in RGB order."""
    data = image_dataset(group)[index]
    if "rgb_jpeg" in group:
        error = f"{group.name} 第 {index+1} 帧 JPEG 损坏"
        if (data.ndim != 1 or data.dtype != np.uint8 or len(data) < 4
                or data[:2].tobytes() != b"\xff\xd8" or data[-2:].tobytes() != b"\xff\xd9"):
            raise ValueError(error)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(error)
        data = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if data.shape != (HEIGHT, WIDTH, 3) or data.dtype != np.uint8:
        raise ValueError(f"{group.name} 第 {index+1} 帧尺寸或颜色格式异常")
    return data


class Take:
    """One producer at a time under the rig mutex. Only the worker touches HDF5."""

    def __init__(self, folder, calibration, *, simulated=False, epoch_offset=None,
                 jpeg_quality=DEFAULT_JPEG_QUALITY, reserve_training=True, p5_trial=None, handover=None,
                 replay=False, reference=False):
        if reference and not replay:
            raise ValueError("D455 参考片必须来自回放")
        self.reference = reference
        self.cameras = (TOP,) if reference else CAMERAS
        if replay and p5_trial is not None:
            raise ValueError("回放采集不能登记为人工示教")
        self.replay = replay
        if jpeg_quality is not None and (type(jpeg_quality) is not int or not 1 <= jpeg_quality <= 100):
            raise ValueError("JPEG 质量应为 1 至 100 的整数，无损模式请使用 None")
        self.jpeg_quality = jpeg_quality
        self.reserve_training = reserve_training
        self.folder = Path(folder)
        self.trial = None
        if p5_trial is not None:
            from .p5 import new_attempt
            self.trial = new_attempt(p5_trial, self.folder.name, handover)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.path = self.folder / "raw.h5"
        if calibration.get("sim") is not simulated:
            raise ValueError("标定来源与采集模式不匹配")
        calibration = dict(calibration, closed_m=0.0)
        self.offset = time.time_ns() - time.monotonic_ns() if epoch_offset is None else epoch_offset
        self.history = {k: [] for k in IDS}
        self.times = {k: [] for k in self.cameras}
        self.images = Queue(maxsize=FPS*len(CAMERAS))
        self.error = None
        self.finished = False
        self.writer = Thread(target=self._write, args=(calibration, simulated), name="raw-hdf5")
        self.writer.start()

    def _write(self, config, simulated):
        try:
            with h5py.File(self.path, "x") as f:
                f.attrs.update(outcome="interrupted", sim=simulated, fps=FPS,
                               sync_version=VERSION, epoch_offset_ns=self.offset,
                               serials=json.dumps(SERIALS), calibration=json.dumps(config))
                if self.trial is not None:
                    f.attrs["collection_trial"] = json.dumps(self.trial, ensure_ascii=False)
                if self.replay:
                    f.attrs["capture_kind"] = "d455_reference" if self.reference else "host_replay"
                    f.attrs["serials"] = json.dumps({k: SERIALS[k] for k in self.cameras})
                f.attrs["rgb_codec"] = "jpeg" if self.jpeg_quality is not None else "rgb8_lzf"
                if self.jpeg_quality is not None:
                    f.attrs["jpeg_quality"] = self.jpeg_quality
                groups = {}
                for key in self.cameras:
                    g = groups[key] = f.create_group(key)
                    for name in ("time_ns", "frame_number"):
                        g.create_dataset(name, (0,), maxshape=(None,), dtype="i8", chunks=(256,))
                    for name, dtype in (("timing", TIMING), ("robot", ROBOT)):
                        g.create_dataset(name, (0,), maxshape=(None,), dtype=dtype, chunks=(256,))
                    arrays = {}
                    if self.jpeg_quality is None:
                        arrays["rgb"] = (HEIGHT, WIDTH, 3)
                    else:
                        g.create_dataset("rgb_jpeg", (0,), maxshape=(None,), chunks=(256,),
                                         dtype=h5py.vlen_dtype(np.dtype("u1")))
                    if key == TOP and not self.reference:
                        arrays["mask"] = (HEIGHT, WIDTH)
                    for name, shape in arrays.items():
                        g.create_dataset(name, (0, *shape), maxshape=(None, *shape), dtype="u1",
                                         chunks=(1, *shape), compression="lzf")
                while True:
                    item = self.images.get()
                    if item is None:
                        break
                    key, stamp, number, rgb, stencil, timing, row = item
                    g = groups[key]
                    if key == TOP and len(g["time_ns"]) % FPS == 0:
                        # Reserve uncompressed training RGB for this take, including queued frames.
                        needed = RESERVE
                        if self.reserve_training:
                            needed += (len(g["time_ns"]) + 2*FPS) * TRAIN_BYTES_PER_FRAME
                        if shutil.disk_usage(self.folder).free < needed:
                            raise OSError("磁盘空间不足，请更换输出目录")
                        f.flush()
                    if self.jpeg_quality is None:
                        append(g["rgb"], rgb)
                    else:
                        append(g["rgb_jpeg"], encode_jpeg(rgb, self.jpeg_quality))
                    if key == TOP and not self.reference:
                        append(g["mask"], stencil)
                    append(g["timing"], timing)
                    append(g["robot"], row)
                    append(g["frame_number"], number)
                    append(g["time_ns"], stamp + self.offset)
        except Exception as exc:
            self.error = exc

    def feedback(self, key, sample: Sample):
        check_mode(key, sample.values, replay=self.replay)
        self._track(self.history[key], sample.stamp, TIMEOUT_NS[key], key)
        self.history[key].append(sample)

    @staticmethod
    def _track(stream, stamp, limit, key):
        if stream:
            last = stream[-1]
            if isinstance(last, Sample):
                last = last.stamp
            if not 0 <= stamp - last <= limit:
                raise ValueError(f"{key} 时间回跳或断流，终止本段")

    def frame(self, key, stamp, number, rgb, stencil=None, *, paired=None,
              pair_ns=None, ready_ns=None, device=NO_DEVICE_TIME):
        if self.error:
            raise self.error
        self._track(self.times[key], stamp, CAMERA_TIMEOUT_NS, key)
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError("彩色帧格式异常")
        if key == TOP and not self.reference:
            if (stencil is None or stencil.shape != rgb.shape[:2]
                    or not stencil.any() or stencil.all()):
                raise ValueError("D455 缺少有效的动态遮罩")
        elif stencil is not None:
            raise ValueError("只允许遮罩 D455")
        if paired is None:
            raise ValueError("缺少到帧时的机械臂反馈")
        pair_ns = stamp if pair_ns is None else pair_ns
        ready_ns = pair_ns if ready_ns is None else ready_ns
        if not stamp <= pair_ns <= ready_ns:
            raise ValueError("图像接收、配对和发布时刻顺序异常")
        validate(paired, pair_ns, replay=self.replay)
        timing = (stamp, pair_ns, ready_ns, *device)
        row = robot_row(paired, self.offset)
        try:
            self.images.put_nowait((key, stamp, number, rgb, stencil, timing, row))
        except Full as exc:
            raise RuntimeError("原图写入积压，终止本段") from exc
        self.times[key].append(stamp)

    def finish(self, outcome):
        """Called only after detaching from producers. An error never marks a take successful."""
        if self.finished:
            raise RuntimeError("片段已经结束")
        self.finished = True
        while self.writer.is_alive():
            try:
                self.images.put(None, timeout=0.1)
                break
            except Full:
                continue
        self.writer.join()
        if self.error:
            raise self.error
        allowed = (("pending_review", "interrupted") if self.trial is not None
                   else ("success", "failure", "interrupted"))
        if outcome not in allowed or (self.replay and outcome != "interrupted"):
            raise ValueError("未知示范结果")
        with h5py.File(self.path, "r+") as f:
            save_feedback(f, self.history)
            try:
                align(f, self.history, self.offset)
            except ValueError:
                if outcome != "interrupted":
                    raise
                return self.path
            finally:
                self.history.clear()
            if self.trial is not None:
                from .p5 import complete_attempt
                complete_attempt(f, self.trial, outcome)
            f.flush()
            f.attrs["outcome"] = outcome
        return self.path


def aligned_views(raw, grid):
    version = raw.attrs.get("sync_version")
    reference = raw.attrs.get("capture_kind") == "d455_reference"
    cameras = (TOP,) if reference else CAMERAS
    if version is not None and version != VERSION:
        raise ValueError("未知的时间同步格式")
    if version == VERSION:
        sync = raw["alignment"]
        offset = raw.attrs["epoch_offset_ns"]
        mono = grid - offset
        if (not np.array_equal(mono, sync["time_mono_ns"][:len(grid)])
                or tuple(json.loads(sync.attrs["camera_order"])) != cameras):
            raise ValueError("对齐时间轴或相机顺序不匹配")
    for col, key in enumerate(cameras):
        g = raw[key]
        stamps = g["time_ns"][:]
        if (len(image_dataset(g)) != len(stamps)
                or ("frame_number" in g and len(g["frame_number"]) != len(stamps))
                or (key == TOP and not reference and len(g["mask"]) != len(stamps))):
            raise ValueError("原图或遮罩与时间索引长度不符")
        if version is None:
            yield key, previous(stamps, grid, CAMERA_TIMEOUT_NS)
            continue
        rx, ready = camera_times(g, offset)
        indices = sync["frame_index"][:len(grid), col]
        expected = previous(ready, mono, CAMERA_TIMEOUT_NS)
        if (not np.array_equal(indices, expected) or np.any(mono-rx[expected] > CAMERA_TIMEOUT_NS)
                or not np.array_equal(mono-rx[expected], sync["frame_age_ns"][:len(grid), col])):
            raise ValueError(f"{key} 时间索引或帧延迟不匹配")
        yield key, indices


def model_rgb(key, rgb, stencil=None, *, clean_d455=False):
    """Shared transform for export and deployment. Input and output are RGB."""
    if key not in CAMERAS or rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("相机或 RGB 输入无效")
    if key == TOP and not clean_d455:
        if stencil is None or not stencil.any() or stencil.all():
            raise ValueError("D455 遮罩无效")
        rgb = masked(rgb, stencil)
    elif stencil is not None:
        raise ValueError("侧视和腕部图像不能使用遮罩")
    return cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)


def model_views(rgb, top_joints, mask, *, clean_d455=False):
    """Autonomous inference: use feedback paired with this D455 frame, even without a hand."""
    if clean_d455:
        return {k: model_rgb(k,rgb[k],clean_d455=True) for k in CAMERAS}
    stencil = mask.stencil(top_joints)
    return {k: model_rgb(k, rgb[k], stencil if k == TOP else None) for k in CAMERAS}


def _export(raw, out, cleaned=None):
    if raw.attrs["outcome"] != "success" or "capture_kind" in raw.attrs:
        raise ValueError("仅导出明确标记成功的示范")
    rows, grid = raw["robot"][:], raw["time_ns"][:]
    v2 = raw.attrs.get("sync_version") == VERSION
    if (rows.dtype != (ROBOT if v2 else LEGACY_ROBOT) or len(grid) < 2 or len(grid) != len(rows)
            or not np.array_equal(grid, ticks(grid[0], len(grid)))):
        raise ValueError("原始表结构或时间轴无效")
    measured = np.column_stack([rows[field] for field in (*FIELDS[9:15], "gap_m")]).astype("f4")
    if not np.isfinite(measured).all():
        raise ValueError("关节或夹爪反馈无效")
    qpos = measured[:-1]
    masks = RecordedMasks(raw)
    parameters = dict(action_source=SOURCE, cameras=list(CAMERAS), mask_camera=TOP,
                      serials=json.loads(raw.attrs["serials"]),
                      calibration=masks.config)
    if masks.geometry is not None:
        parameters["mask_source"] = "d455_relabel_frame_v2" if v2 else "d455_relabel_nearest_grid_v1"
    if cleaned is not None:
        from .d455_clean import validate_export
        validate_export(raw,cleaned,masks)
        parameters.update(mask_camera=None, mask_source="d455_clean_v1",clean_d455=True,
                          clean_recording_id=cleaned.attrs["recording_id"],
                          clean_method=cleaned.attrs["method"])
    if v2:
        parameters.update(sync_version=VERSION, epoch_offset_ns=int(raw.attrs["epoch_offset_ns"]))
    out.attrs.update(sim=bool(raw.attrs["sim"]), fps=FPS,
                     source_episode=Path(raw.filename).parent.name,
                     parameters=json.dumps(parameters),
                     collection_trial=raw.attrs.get("collection_trial", json.dumps(None)))
    out["time_ns"] = grid[:-1]
    out["action"] = measured[1:]
    obs = out.create_group("observations")
    obs["qpos"] = qpos
    if v2:
        obs["gripper_force_n"] = rows["gripper_force_n"][:-1].astype("f4")
        for field in ("gripper_status", "gripper_mode"):
            obs[field] = rows[field][:-1]
        sync = out.create_group("alignment")
        sync.attrs.update(raw["alignment"].attrs)
        for name, ds in raw["alignment"].items():
            sync[name] = ds[:-1]
        for field in ("j12_ns", "j34_ns", "j56_ns", "gripper_ns"):
            sync[field] = rows[field][:-1]
        sync["action_time_ns"] = grid[1:]
    obs["qvel"] = np.diff(qpos, axis=0, prepend=qpos[:1])*FPS
    images = obs.create_group("images")
    shape = (SIZE[1], SIZE[0], 3)
    for key, indices in aligned_views(raw, grid[:-1]):
        dataset = images.create_dataset(key, (len(qpos), *shape), "u1",
                                        chunks=(1, *shape), compression="lzf")
        last = -1
        for i, index in enumerate(indices):
            if i % FPS == 0:
                # Deferred exports may target a different disk. Leave room to close HDF5 cleanly.
                needed = min(FPS, len(indices) - i) * int(np.prod(shape)) + 8 * 1024**2
                if shutil.disk_usage(Path(out.filename).parent).free < needed:
                    raise OSError("训练目录磁盘空间不足，已保留原片，可稍后重新导出")
            if index != last:
                if key == TOP and cleaned is not None:
                    resized = model_rgb(key,cleaned["rgb"][index],clean_d455=True)
                else:
                    stencil = masks[index] if key == TOP else None
                    resized = model_rgb(key, read_rgb(raw[key], index), stencil)
                last = index
            dataset[i] = resized


def export(source, dest, *, clean_d455=None):
    """Publish a complete file without ever replacing an existing episode."""
    source, dest = Path(source), Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError(f"训练文件已存在  {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f".{dest.name}.{os.getpid()}.{time.monotonic_ns()}.partial")
    try:
        extra = h5py.File(clean_d455,"r") if clean_d455 is not None else nullcontext()
        with extra as cleaned, h5py.File(source, "r") as raw, h5py.File(temp, "x") as output:
            if cleaned is None:
                _export(raw, output)
            else:
                _export(raw,output,cleaned)
        os.link(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest


def export_session(session, output=None):
    """Export saved successes on demand. A restarted batch skips already published sources."""
    session = Path(session)
    dest = Path(output) if output else session / "training"
    sources = sorted((session / "raw").glob("*/raw.h5"))
    if not sources:
        raise ValueError("未找到 raw 子目录中的片段，请选择一次录制的 record_ 目录")
    done = set()
    for path in dest.glob("episode_*.hdf5"):
        with h5py.File(path, "r") as f:
            done.add(f.attrs.get("source_episode"))
    number = count()
    for raw in sources:
        if raw.parent.name in done:
            continue
        with h5py.File(raw, "r") as f:
            if f.attrs.get("outcome") != "success":
                continue
        for i in number:
            name = dest / f"episode_{i}.hdf5"
            if not os.path.lexists(name):
                yield export(raw, name)
                break


def next_path(session, kind):
    for i in count():
        path = (session / "raw" / f"{session.name}_take_{i:04d}" if kind == "raw" else
                session / "training" / f"episode_{i}.hdf5")
        if not path.exists():
            return path
