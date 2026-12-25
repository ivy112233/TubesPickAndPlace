"""Time-indexed capture shared by the two real workstation tasks."""

from bisect import bisect_left
import csv
from contextlib import ExitStack
import json
from pathlib import Path
from queue import Empty, Full, Queue
import shutil
from threading import Event, Thread
import time
from types import SimpleNamespace

import cv2

from tube_sorting.common.hardware.live_camera import LiveCamera
from tube_sorting.common.hardware.realsense_driver import WristCamera

FEEDBACK_IDS = range(0x2A1, 0x2A9)


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def align_frames(directory: Path, names) -> None:
    """Index nearest host-time state rows, without inventing samples beyond coverage."""
    with (directory / "arm_state.csv").open() as stream:
        times = [int(row["source_stamp_ns"]) for row in csv.DictReader(stream)]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("机械臂时间戳为空或非递增")
    with (directory / "alignment.csv").open("x", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["camera", "video_index", "source_stamp_ns", "state_index", "state_minus_frame_ns"])
        for name in names:
            with (directory / f"{name}.frames.csv").open() as frames:
                for row in csv.DictReader(frames):
                    stamp = int(row["source_stamp_ns"])
                    values = [name, row["video_index"], stamp]
                    if times[0] <= stamp <= times[-1]:
                        i = bisect_left(times, stamp)
                        if i and stamp - times[i - 1] <= times[i] - stamp:
                            i -= 1
                        out.writerow([*values, i, times[i] - stamp])
                    else:
                        out.writerow([*values, "", ""])


def feedback_rows(bus, stop: Event):
    """Parse feedback only. A separate SocketCAN listener spans SDK reconnects."""
    from pyAgxArm.protocols.can_protocol.drivers.piper.versions.v188.parser import Parser
    from pyAgxArm.protocols.can_protocol.drivers.effector.agx_gripper.default.parser import Parser as GripParser
    from pyAgxArm.utiles.fps import FPSManager

    # Piper X V189 inherits the V188 feedback parser.
    arm, jaw = Parser(FPSManager()), GripParser(FPSManager())
    samples = {}
    last_ns = 0
    while not stop.is_set():
        packet = bus.recv(timeout=.1)
        if packet is None or packet.is_error_frame or packet.is_remote_frame or len(packet.data) != 8:
            continue
        key = packet.arbitration_id
        # SocketCAN may queue unrelated frames between bind and filter setup.
        if packet.is_extended_id or key not in FEEDBACK_IDS:
            continue
        parser = jaw if key == 0x2A8 else arm
        samples[key] = parser.parse_packet(packet)
        stamp = round(packet.timestamp * 1e9)
        if stamp - last_ns < 10_000_000 or len(samples) != len(FEEDBACK_IDS):
            continue
        status, xy, zrx, ryz, j12, j34, j56, grip = [
            samples[i].msg for i in FEEDBACK_IDS]
        stamps = [round(samples[i].timestamp * 1e9) for i in FEEDBACK_IDS]
        if stamp - min(stamps) > 500_000_000:
            continue
        if grip.mode != "width":
            raise ValueError("夹爪反馈不是开度模式")
        last_ns = stamp
        yield [stamp, time.monotonic_ns(),
               j12.joint_1, j12.joint_2, j34.joint_3, j34.joint_4, j56.joint_5, j56.joint_6,
               xy.X_axis, xy.Y_axis, zrx.Z_axis, zrx.RX_axis, ryz.RY_axis, ryz.RZ_axis,
               grip.value, grip.force, grip.status_code, int(status.arm_status), int(status.motion_status),
               status.err_code, *stamps]


class Recording:
    """One LiveCamera and bounded encoder queue per device."""

    policy_names = {"global_d455": "global_d455", "wrist_d435_1": "wrist_d435i"}

    def __init__(self, directory: Path, cameras: dict, *, channel=None, verify_binding=None):
        self.directory = directory
        self.cameras = cameras
        self.channel = channel
        self.verify_binding = verify_binding
        self.policy_cameras = None
        self.policy_sinks = {}
        self.trial_directory = self.goal = self.trial_result = None
        self.actions = []
        self.live, self.latest, self.frames = {}, {}, {}
        self.errors = []
        self.stop = Event()
        self.accept_frames = Event()
        self.workers = []
        self.files = ExitStack()
        self.completed = False
        self.state_count = self.last_state_ns = self.max_state_gap_ns = 0
        self.stage_name = "ready"

    def worker(self, fn, *args):
        def run():
            try:
                fn(*args)
            except Exception as exc:
                self.errors.append(f"{fn.__name__} {type(exc).__name__} {exc}")
        thread = Thread(target=run, name=fn.__name__)
        thread.start()
        self.workers.append(thread)

    def table(self, name, header):
        stream = self.files.enter_context((self.directory / name).open("x", newline=""))
        writer = csv.writer(stream)
        writer.writerow(header)
        return writer

    def feedback(self):
        import can
        writer = self.table("arm_state.csv", [
            "source_stamp_ns", "host_monotonic_ns", *(f"j{i}_rad" for i in range(1, 7)),
            "flange_x_m", "flange_y_m", "flange_z_m", "roll_rad", "pitch_rad", "yaw_rad",
            "width_m", "force_n", "gripper_status", "arm_status", "motion_status", "err_code",
            *(f"{key}_ns" for key in ("status", "xy", "z_rx", "ry_rz", "j12", "j34", "j56", "gripper"))])
        filters = [dict(can_id=i, can_mask=0x7FF, extended=False) for i in FEEDBACK_IDS]
        with can.Bus(interface="socketcan", channel=self.channel, can_filters=filters) as bus:
            for row in feedback_rows(bus, self.stop):
                writer.writerow(row)
                if self.last_state_ns:
                    self.max_state_gap_ns = max(self.max_state_gap_ns, row[0] - self.last_state_ns)
                self.last_state_ns = row[0]
                self.state_count += 1

    def stage(self, name):
        self.stage_name = name
        self.stages.writerow([time.time_ns(), time.monotonic_ns(), name])
        print(f"录制阶段 {name}", flush=True)

    def action(self, stamp, joints, width):
        # No file I/O in the V8-C control tick.
        self.actions.append([stamp, self.stage_name, *([None]*6 if joints is None else joints), width])

    def attach_policy_cameras(self, cams):
        """Subscribe to the exact unannotated pair already polled by validate_placement."""
        self.policy_cameras = cams

    def policy_frame(self, key, rgb, image, received):
        self.policy_sinks[key](SimpleNamespace(
            timestamp=received, color=image, source_frame_number=rgb.get_frame_number(),
            source_timestamp_ms=rgb.get_timestamp(),
            metadata={"timestamp_domain": str(rgb.get_frame_timestamp_domain())}))

    def start_camera(self, name, spec):
        if self.policy_cameras is not None:
            for key, role in self.policy_names.items():
                if name == role:
                    import pyrealsense2 as rs
                    pipe = self.policy_cameras.streams[key]
                    self.save_intrinsics(name, spec["serial"], pipe, rs)
                    self.policy_sinks[key] = self.encoder_sink(name)
                    return
        settings = dict(width=640, height=480, fps=30, serial=spec["serial"])
        driver = WristCamera(**settings, **spec.get("controls", {}), with_depth=False,
                             expected_model=spec["model"], role=name)
        try:
            driver.start()
        except RuntimeError as exc:
            reason = exc.__cause__ or exc
            raise RuntimeError(f"{name} 启动失败，请检查 USB 或关闭占用相机的程序。{reason}") from exc
        try:
            live = self.live[name] = LiveCamera(driver, self.encoder_sink(name))
        except BaseException:
            driver.stop()
            raise
        live.capture()
        self.save_intrinsics(name, driver.serial, driver.pipeline, driver.rs)

    def encoder_sink(self, name):
        pending = Queue(maxsize=30)
        stats = self.frames[name] = dict(new=0, encoded=0, queue_drops=0, queue_peak=0,
                                         skipped_numbers=0, max_gap_ms=0.)

        def receive(frame):
            if not self.accept_frames.is_set():
                return
            # Convert the driver's monotonic receipt instant to the host Unix clock.
            mono_ns = round(frame.timestamp * 1e9)
            stamp = mono_ns + time.time_ns() - time.monotonic_ns()
            try:
                pending.put_nowait((frame, stamp, mono_ns))
            except Full:
                stats["queue_drops"] += 1
                return
            stats["queue_peak"] = max(stats["queue_peak"], pending.qsize())
            self.latest[name] = (stats["new"], stamp, frame.color)
            stats["new"] += 1

        self.worker(self.encode, name, pending)
        return receive

    def save_intrinsics(self, name, serial, pipeline, rs):
        # D455 may use inverse Brown-Conrady. Preserve the native projection model.
        stream = pipeline.get_active_profile().get_stream(rs.stream.color)
        intr = stream.as_video_stream_profile().get_intrinsics()
        info = dict(serial=serial, width=intr.width, height=intr.height, fps=stream.fps(),
                    matrix=[[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
                    distortion_model=str(intr.model), distortion=list(intr.coeffs))
        save_json(self.directory / f"{name}.intrinsics.json", info)

    def encode(self, name, pending):
        stats = self.frames[name]
        index = self.table(f"{name}.frames.csv", [
            "video_index", "source_stamp_ns", "is_fill", "host_monotonic_ns",
            "frame_number", "device_stamp_ms", "timestamp_domain", "actual_exposure", "gain_level"])
        writer = cv2.VideoWriter(str(self.directory / f"{name}.mp4"),
                                 cv2.VideoWriter_fourcc(*"avc1"), 30, (640, 480))
        previous = None
        try:
            if not writer.isOpened():
                raise RuntimeError(f"{name} 无法打开 H.264 编码器")
            while not self.stop.is_set() or not pending.empty():
                try:
                    frame, stamp, mono_ns = pending.get(timeout=.1)
                except Empty:
                    continue
                number = frame.source_frame_number
                if previous is None:
                    stats["first_ns"] = stamp
                else:
                    gap = (mono_ns - previous[0]) / 1e6
                    stats["max_gap_ms"] = max(stats["max_gap_ms"], gap)
                    if number is not None and previous[1] is not None:
                        stats["skipped_numbers"] += max(0, number - previous[1] - 1)
                previous = mono_ns, number
                if stats["encoded"] % 30 == 0 and shutil.disk_usage(self.directory).free < 512 * 1024**2:
                    raise RuntimeError("录像磁盘可用空间不足 512 MiB")
                writer.write(frame.color)
                index.writerow([stats["encoded"], stamp, 0, mono_ns, number, frame.source_timestamp_ms,
                                *(frame.metadata.get(k) for k in ("timestamp_domain", "actual_exposure", "gain_level"))])
                stats["encoded"] += 1
                stats["last_ns"] = stamp
        finally:
            writer.release()

    def check(self):
        if self.errors:
            raise RuntimeError(self.errors[0])
        for name in self.frames:
            if name in self.live and self.live[name].error:
                raise RuntimeError(f"{name} 相机异常") from self.live[name].error
            if name in self.latest and time.time_ns() - self.latest[name][1] > 500_000_000:
                raise RuntimeError(f"{name} 断流")
            if self.frames[name]["queue_drops"]:
                raise RuntimeError(f"{name} 编码队列已丢帧")
        if self.last_state_ns and time.time_ns() - self.last_state_ns > 500_000_000:
            raise RuntimeError("CAN 录制反馈过期")

    def __enter__(self):
        self.start_ns = time.time_ns()
        try:
            self.check()
            self.stages = self.table("stages.csv", ["source_stamp_ns", "host_monotonic_ns", "stage"])
            if self.channel:
                self.worker(self.feedback)
            for name, spec in self.cameras.items():
                self.start_camera(name, spec)
                self.check()
            if self.policy_cameras is not None:
                self.policy_cameras.on_frame = self.policy_frame
            self.accept_frames.set()
            deadline = time.monotonic() + 10
            while (any(s["encoded"] < 30 for s in self.frames.values())
                   or (self.channel and not self.state_count)):
                if self.policy_cameras is not None:
                    self.policy_cameras.refresh()
                self.check()
                if time.monotonic() > deadline:
                    raise TimeoutError("三路编码或机械臂反馈未就绪")
                time.sleep(.02)
            self.check()
            print("各路编码已就绪，机械臂反馈样本", self.state_count, flush=True)
            self.stage("capture_ready")
            return self
        except BaseException as exc:
            self.finish(exc)
            raise

    def finish(self, exc):
        self.accept_frames.clear()
        if self.policy_cameras is not None:
            self.policy_cameras.on_frame = None
        stop_ns = time.time_ns()
        self.stop.set()
        for name, camera in self.live.items():
            try:
                camera.stop()
                if camera.error:
                    self.errors.append(f"{name} {camera.error}")
            except Exception as error:
                self.errors.append(f"{name} {error}")
        for worker in self.workers:
            worker.join()
        if self.actions:
            self.table("action.csv", ["source_stamp_ns", "stage",
                       *(f"j{i}_rad" for i in range(1, 7)), "width_m"]).writerows(self.actions)
        self.files.close()
        bytes_per_s = 0.
        for name, stats in self.frames.items():
            path = self.directory / f"{name}.mp4"
            if not stats["encoded"]:
                stats["video_frames"] = 0
                self.errors.append(f"{name} 未写入视频帧")
                continue
            video = cv2.VideoCapture(str(path))
            try:
                n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                stats["video_frames"] = n
                if not n or n != stats["encoded"] or n != stats["new"] or not video.read()[0]:
                    self.errors.append(f"{name} 视频帧数或解码异常")
            finally:
                video.release()
            if stats["encoded"] > 1:
                duration = (stats["last_ns"] - stats["first_ns"]) / 1e9
                stats["fps"] = round((stats["encoded"] - 1) / max(.001, duration), 2)
                if path.exists():
                    stats["video_bytes"] = path.stat().st_size
                    bytes_per_s += stats["video_bytes"] / max(.001, duration)
            if stats["queue_drops"] or stats["max_gap_ms"] > 500:
                self.errors.append(f"{name} 编码队列丢帧或断流")
            print(f"{name} · {stats.get('fps', 0):.2f} FPS · {n} 帧 · 帧号跳过 {stats['skipped_numbers']}"
                  f" · 队列丢帧 {stats['queue_drops']} · 最大间隔 {stats['max_gap_ms']:.1f} ms", flush=True)
        if self.channel and (not self.state_count or self.max_state_gap_ns > 500_000_000
                             or stop_ns - self.last_state_ns > 500_000_000):
            self.errors.append("机械臂反馈缺失或断流")
        if self.state_count and self.frames:
            try:
                align_frames(self.directory, self.frames)
            except (OSError, ValueError, KeyError) as error:
                self.errors.append(f"对齐失败 {error}")
        mib_min = round(bytes_per_s * 60 / 1024**2, 2)
        print(f"本次视频约 {mib_min:g} MiB/分钟，机械臂反馈 {self.state_count} 行", flush=True)
        interruption = repr(exc) if exc else None
        if exc is None and not self.completed and self.policy_cameras is not None:
            if self.trial_result is None:
                interruption = "预览结束，未启动 V8-C 任务"
            else:
                report = self.trial_result
                interruption = (f"V8-C {report['outcome']}，回零 {report['home']['status']}，"
                                f"保持确认 {bool((report.get('hold') or {}).get('confirmed'))}")
        summary = dict(complete=bool(self.completed and exc is None and not self.errors),
                       validation=str(self.trial_directory) if self.trial_directory else None,
                       goal_xyxy_px=self.goal,
                       start_ns=self.start_ns, stop_ns=stop_ns, frames=self.frames,
                       video_mib_per_min=mib_min,
                       arm_samples=self.state_count, max_state_gap_ms=self.max_state_gap_ns / 1e6,
                       errors=self.errors, interruption=interruption)
        save_json(self.directory / "capture.json", summary)
        if exc is None and not summary["complete"]:
            reason = "，".join(filter(None, [interruption, *self.errors]))
            raise RuntimeError(f"录制未完整结束 {reason}")

    def __exit__(self, kind, exc, tb):
        self.finish(exc)
