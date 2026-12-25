"""Two independently clocked RGB streams. Only --record, --live, --check or --check-cameras use devices.
Alignment uses one host's monotonic receive clock. No hardware trigger is assumed.
"""

from pathlib import Path
import csv, io, json, time, signal, os, multiprocessing as mp
from PIL import Image
import numpy as np
from clock_io import host_ns, wall_ns
from guide import Guard, require
from configuration import check_serials

W, H, FPS = 640, 480, 30
ROLES = ("wrist", "global")
FIELDS = "host_ns frame_number device_ms clock_domain offset length".split()


def save_json(p, data):
    path = Path(p)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def episode_path(root, num):
    return Path(root) / f"episode_{num:04d}"


def jpeg(image):
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=93, subsampling=0)
    return out.getvalue()


class Writer:
    def __init__(self, root, role):
        self.root = Path(root)
        self.role = role
        self.num = 0
        self.movie = self.meta = None

    def close(self):
        if self.movie:
            self.movie.close()
            self.meta.close()
            self.movie = self.meta = None
        self.num = 0

    def add(self, num, host_ns, number, stamp, clock, img):
        if self.num != num:
            self.close()
            if num:
                d = episode_path(self.root, num)
                d.mkdir(exist_ok=True)
                self.movie = (d / (self.role + ".mjpg")).open("xb")
                self.meta = (d / (self.role + ".csv")).open("x", encoding="utf8", newline="")
                self.rows = csv.writer(self.meta)
                self.rows.writerow(FIELDS)
                self.num = num
        if num:
            assert img.size == (W, H) and img.mode == "RGB"
            data = jpeg(img)
            offset = self.movie.tell()
            self.movie.write(data)
            self.rows.writerow([host_ns, number, stamp, clock, offset, len(data)])
            if number % 15 == 0:
                self.movie.flush()
                self.meta.flush()


def open_rs(rs, serial):
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.rgb8, FPS)
    profile = pipeline.start(cfg)
    try:
        dev = profile.get_device()
        value = dev.get_info(rs.camera_info.serial_number)
        require(value == serial, "camera serial mismatch")
        v = profile.get_stream(rs.stream.color).as_video_stream_profile()
        i = v.get_intrinsics()
        require((i.width, i.height, v.fps()) == (W, H, FPS), "unexpected RealSense profile")
        meta = dict(
            serial=value,
            name=dev.get_info(rs.camera_info.name),
            firmware=dev.get_info(rs.camera_info.firmware_version),
            width=W,
            height=H,
            fps=FPS,
            format="RGB8",
            codec="JPEG q93 4:4:4",
            fx=i.fx,
            fy=i.fy,
            cx=i.ppx,
            cy=i.ppy,
            distortion=str(i.model),
            coefficients=list(i.coeffs),
        )
        return pipeline, meta
    except BaseException:
        pipeline.stop()
        raise


def read_rs(pipeline):
    fs = pipeline.wait_for_frames(1200)
    t = host_ns()
    rgb = fs.get_color_frame()
    require(bool(rgb), "missing RGB frame")
    arr = np.asanyarray(rgb.get_data())
    require(arr.shape == (H, W, 3) and arr.dtype == np.uint8, "bad RGB image")
    return (
        t,
        int(rgb.get_frame_number()),
        float(rgb.get_timestamp()),
        str(rgb.get_frame_timestamp_domain()),
        Image.fromarray(arr),
    )


def worker(root, role, serial, active, heartbeat, simulate=False, expected=None):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    root = Path(root)
    out = Writer(root, role)
    pipe = None
    try:
        if simulate:
            from synthetic import FakePipeline

            pipe = FakePipeline(role)
            meta = dict(
                serial=serial, source="offline pipeline simulator", fps=FPS, width=W, height=H
            )
        else:
            import pyrealsense2 as rs

            pipe, meta = open_rs(rs, serial)
            require(
                expected and meta["name"].strip().split()[-1].lower() == expected.lower(),
                f"{role} unexpected camera model {meta['name']}, required {expected}",
            )
        save_json(root / (role + ".json"), meta)
        last_seq = -1
        last_ns = 0
        last_clock = None
        last_ms = None
        n = 0
        while active.value >= 0:
            t, k, ms, domain, img = read_rs(pipe)
            ep = active.value
            if ep < 0:
                break
            require(
                k > last_seq
                and t > last_ns
                and np.isfinite(ms)
                and (last_ms is None or ms > last_ms)
                and last_clock in (None, domain),
                role + " non-monotonic frame or clock reset",
            )
            last_seq, last_ns, last_ms, last_clock = k, t, ms, domain
            n += 1
            if n < 15:
                continue
            if n == 15:
                (root / (role + ".jpg")).write_bytes(jpeg(img))
            out.add(ep, t, k, ms, domain, img)
            heartbeat.value = t
    except BaseException as e:
        (root / (role + ".error.txt")).write_text(repr(e), encoding="utf8")
        raise
    finally:
        heartbeat.value = -1
        out.close()
        if pipe is not None:
            pipe.stop()


class Cameras:
    def __init__(self, root, serials, simulate=False, models=None):
        self.root = Path(root)
        self.serials = check_serials(serials)
        self.ctx = mp.get_context("spawn")
        self.active = self.ctx.RawValue("i", 0)
        self.heart = {role: self.ctx.RawValue("q", 0) for role in ROLES}
        self.proc = {}
        self.simulate = simulate
        self.models = models or {}

    def __enter__(self):
        try:
            for role in ROLES:
                p = self.ctx.Process(
                    target=worker,
                    args=(
                        self.root,
                        role,
                        self.serials[role],
                        self.active,
                        self.heart[role],
                        self.simulate,
                        self.models.get(role),
                    ),
                    name="PiPER-X_" + role,
                )
                p.start()
                self.proc[role] = p
                # Complete initialisation before opening the other USB camera.
                limit = time.monotonic() + 15.0
                while time.monotonic() < limit and self.heart[role].value == 0 and p.is_alive():
                    time.sleep(0.03)
                require(
                    self.heart[role].value > 0 and p.is_alive(),
                    "camera startup failed "
                    + role
                    + " "
                    + self.serials[role]
                    + " see "
                    + str(self.root),
                )
            self.verify()
            return self
        except BaseException:
            self.__exit__()
            raise

    def verify(self):
        now = host_ns()
        for role, t in self.heart.items():
            require(t.value > 0 and now - t.value < 300_000_000, "no recent " + role + " RGB frame")

    def __exit__(self, *_):
        self.active.value = -1
        for p in self.proc.values():
            p.join(3.0)
            if p.is_alive():
                p.terminate()
                p.join(2.0)
        self.ok = len(self.proc) == 2 and all(p.exitcode == 0 for p in self.proc.values())
