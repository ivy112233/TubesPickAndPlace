"""Device ownership and passive acquisition. Only entered by the explicit live commands."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import socket
import struct
import threading
import time

import numpy as np

from .mask import Mask
from .signals import (ADAPTER, CAMERAS, CAMERA_TIMEOUT_NS, FPS, HEIGHT, IDS, MODELS,
                      SERIALS, TOP, WIDTH, WRIST, Sample, decode, joints_at_frame, validate)
from .synchronization import NO_DEVICE_TIME

PROJECTS = Path(__file__).resolve().parents[1]
CHANNEL = "can1"


def resolve():
    from tube_sorting.common.hardware.can_binding import inventory
    devices = [d for d in inventory() if d["serial"] == ADAPTER]
    if len(devices) != 1 or devices[0]["channel"] != CHANNEL:
        raise RuntimeError("can1 未唯一绑定到 B 臂 USB-CAN，拒绝自动改用其他接口")
    link = devices[0]
    if (link["operstate"], link["state"], link["bitrate"]) != ("UP", "ERROR-ACTIVE", 1000000):
        raise RuntimeError("can1 需要 UP、ERROR-ACTIVE、1 Mbit/s")
    return link


@contextmanager
def lease(*, external_driver=False):
    uid = os.getuid()
    runtime = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    locks = [PROJECTS / "tube_sorting/data/.physical-runtime.lock"]
    for directory in {Path(runtime), Path(f"/run/user/{uid}"), Path("/tmp")}:
        if directory.is_dir():
            locks.append(directory / f"box-arm-driver-{uid}.lock")
    if external_driver:
        # box_transfer.piper_session owns this exact lock during motion.
        locks.remove(Path(runtime) / f"box-arm-driver-{uid}.lock")
    with ExitStack() as stack:
        for path in locks:
            handle = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"工位已被占用 {path}") from exc
        yield


def receiver(stack):
    link = resolve()
    bus = stack.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
    # Accept only the eight standard, non-RTR feedback identifiers.
    filters = b"".join(struct.pack("=II", k, 0xC00007FF) for k in IDS)
    bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
    bus.settimeout(0.1)
    bus.bind((CHANNEL,))
    if resolve() != link or socket.if_nametoindex(CHANNEL) != link["ifindex"]:
        raise RuntimeError("CAN 绑定发生变化")
    return bus


def start_camera(stack, key):
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(SERIALS[key])
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
    profile = pipe.start(cfg)
    stack.callback(pipe.stop)
    dev = profile.get_device()
    serial = dev.get_info(rs.camera_info.serial_number)
    name = dev.get_info(rs.camera_info.name).upper().split()[-1]
    stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    lens = stream.get_intrinsics()
    if (serial != SERIALS[key] or name != MODELS[key] or stream.fps() != FPS
            or stream.format() != rs.format.rgb8 or (lens.width, lens.height) != (WIDTH, HEIGHT)):
        raise RuntimeError(f"{key} 型号、序列号或 RGB 配置不匹配")
    return pipe, dict(serial=serial, size=[WIDTH, HEIGHT],
                      intrinsics=[lens.fx, lens.fy, lens.ppx, lens.ppy],
                      distortion=str(lens.model), coefficients=list(lens.coeffs))


def device_timing(frame, metadata) -> tuple:
    """Optional RealSense metadata. Missing values must not look like host timestamps."""
    def read(name: str) -> int:
        try:
            field = getattr(metadata, name)
            if frame.supports_frame_metadata(field):
                return int(frame.get_frame_metadata(field))
        except (AttributeError, RuntimeError, ValueError, OverflowError):
            pass
        return -1

    try:
        stamp = float(frame.get_timestamp())
        domain = str(frame.get_frame_timestamp_domain()).split(".")[-1].encode("ascii")
    except (AttributeError, RuntimeError, ValueError, OverflowError):
        stamp, domain = NO_DEVICE_TIME[:2]
    return stamp, domain, read("sensor_timestamp"), read("actual_exposure")


@dataclass(frozen=True)
class Frame:
    stamp: int
    number: int
    rgb: np.ndarray
    joints: tuple | None
    stencil: np.ndarray | None


class Rig:
    def __init__(self, keys=CAMERAS, *, calibration=False, replay=False):
        self.keys = keys
        self.replay = replay
        self.calibration = calibration
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.threads = []
        self.latest, self.frames = {}, {}
        self.error = self.take = self.mask = None
        self.clip = None

    def launch(self, target, *args):
        def run():
            try:
                target(*args)
            except Exception as exc:
                with self.lock:
                    if self.error is None:
                        self.error = exc
                self.stop.set()
        thread = threading.Thread(target=run, name=target.__name__)
        thread.start()
        self.threads.append(thread)

    def listen(self, bus):
        while not self.stop.is_set():
            try:
                data = bus.recv(16)
                rx_ns = time.monotonic_ns()
            except socket.timeout:
                continue
            key, dlc, payload = struct.unpack("=IB3x8s", data)
            if dlc != 8 or key not in IDS:
                raise ValueError("CAN 数据格式无效")
            values = decode(key, payload)
            with self.lock:
                sample = Sample(time.monotonic_ns(), values, rx_ns)
                self.latest[key] = sample
                if self.take is not None:
                    self.take.feedback(key, sample)

    def camera(self, key, pipe):
        previous_number = None
        while not self.stop.is_set():
            frames = pipe.wait_for_frames(3000)
            rx_ns = time.monotonic_ns()
            frame = frames.get_color_frame()
            if not frame:
                raise RuntimeError(f"{key} 无彩色帧")
            with self.lock:
                stamp = time.monotonic_ns()
                take = self.take
                paired = self.latest.copy() if take is not None else None
                clip = self.clip
                try:
                    validate(self.latest, stamp, calibration=self.calibration, replay=self.replay)
                    q = joints_at_frame(self.latest)
                except ValueError:
                    if take is not None:
                        raise
                    q = None
            number = frame.get_frame_number()
            if previous_number is not None and number <= previous_number:
                raise ValueError(f"{key} 帧序号回跳")
            previous_number = number
            rgb = np.asanyarray(frame.get_data()).copy()
            stencil = None
            if key == TOP and self.mask is not None and q is not None and not (self.replay and self.keys == (TOP,)):
                stencil = self.mask.stencil(q)
            if take is not None:
                import pyrealsense2 as rs
                device = device_timing(frame, rs.frame_metadata_value)
            with self.lock:
                self.frames[key] = Frame(stamp, number, rgb, q, stencil)
                if key == TOP and clip is not None and self.clip is clip:
                    clip.enqueue(self.frames[key])
                if take is not None and self.take is take:
                    take.frame(key, rx_ns, number, rgb, stencil, paired=paired, pair_ns=stamp,
                               ready_ns=time.monotonic_ns(), device=device)

    def _ready(self):
        now = time.monotonic_ns()
        validate(self.latest, now, calibration=self.calibration, replay=self.replay)
        for key in self.keys:
            if key not in self.frames or now - self.frames[key].stamp > CAMERA_TIMEOUT_NS:
                raise ValueError(f"{key} 未就绪或断流")
        if self.frames[TOP].joints is None:
            raise ValueError("等待与 D455 配对的关节反馈")
        if WRIST in self.keys and self.mask is None and self.frames[WRIST].joints is None:
            raise ValueError("等待与 D435i 配对的关节反馈")

    def snapshot(self):
        with self.lock:
            if self.error:
                raise self.error
            try:
                self._ready()
            except ValueError as exc:
                if self.take is not None:
                    raise
                return self.frames.copy(), self.latest.copy(), str(exc)
            return self.frames.copy(), self.latest.copy(), ""

    def attach_clip(self, clip):
        with self.lock:
            if self.error:
                raise self.error
            if not self.calibration or self.keys != (TOP,) or self.clip is not None:
                raise ValueError("遮罩录像仅支持独立的 D455 标定窗口")
            self._ready()
            self.clip = clip

    def detach_clip(self):
        with self.lock:
            clip, self.clip = self.clip, None
            return clip

    def attach(self, take):
        with self.lock:
            if self.replay != getattr(take, "replay", False):
                raise ValueError("录制模式不一致")
            if self.replay and self.keys != take.cameras:
                raise ValueError("回放相机配置不一致")
            if self.calibration:
                raise RuntimeError("标定窗口不能录制示教数据")
            if self.error:
                raise self.error
            self._ready()
            if self.take is not None or self.mask is None:
                raise RuntimeError("工位正在录制或缺少 D455 标定")
            self.take = take

    def detach(self):
        with self.lock:
            take, self.take = self.take, None
            return take

    def shutdown(self):
        self.stop.set()
        for t in self.threads:
            t.join()


@contextmanager
def open_rig(config, *, top_only=False, replay=False):
    if replay and config is None:
        raise ValueError("回放必须绑定相机标定")
    if top_only and config is not None and not replay:
        raise ValueError("单相机仅用于调整遮罩，录制需三台相机")
    with lease(external_driver=True) if replay else lease(), ExitStack() as stack:
        resolve()  # Check B station before claiming any RealSense stream.
        keys = (TOP,) if top_only else (CAMERAS if config is not None else (TOP, WRIST))
        rig = Rig(keys, calibration=config is None, replay=replay)
        cameras = {key: start_camera(stack, key) for key in rig.keys}
        rig.optics = {k: profile for k, (_, profile) in cameras.items()}
        if config is not None:
            rig.mask = Mask(config, rig.optics[TOP])
        bus = receiver(stack)
        stack.callback(rig.shutdown)
        rig.launch(rig.listen, bus)
        for key, (pipe, _) in cameras.items():
            rig.launch(rig.camera, key, pipe)
        try:
            yield rig
        finally:
            clip = rig.detach_clip()
            if clip is not None:
                clip.finish()
            pending = rig.detach()
            if pending is not None:
                pending.finish("interrupted")
