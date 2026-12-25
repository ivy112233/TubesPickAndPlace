"""Source-indexed RGB, feedback and actually dispatched commands for a CAN expert."""
import csv
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from threading import Event, Thread
import time

import cv2
import numpy as np

from .piper_can import ARM_JOINTS, PiperCanArm, fresh

FLAGS = ("voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
         "sensor_status", "driver_error_status", "driver_enable_status", "homing_status")


@contextmanager
def color_stream(serial, profile):
    import pyrealsense2 as rs

    w, h, fps = map(int, profile.split("x"))
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
    pipe.start(cfg)
    try:
        yield pipe
    finally:
        pipe.stop()


def fixture_reference(task, *, check):
    """Read one warmed-up D455 reference into memory before pickup."""
    serial = task["selected_cameras"]["global_d455"]["serial"]
    with color_stream(serial, task["rgb_profile"]) as pipe:
        for _ in range(30):
            check()
            frame = pipe.wait_for_frames(2000).get_color_frame()
        if not frame:
            raise RuntimeError("抓前 D455 参考图缺失")
        return np.asanyarray(frame.get_data()).copy()


class ExpertRecording:
    def __init__(self, directory: Path, task, arm, *, gripper_target_mm=None):
        self.directory, self.task, self.arm = directory, task, arm
        self.stop = Event()
        self.threads = []
        self.errors = []
        self.latest = {}
        self.frames = {}
        self.tables = {}
        self.counts = {}
        self.files = ExitStack()
        self.stage_name = "ready"
        self.joint_target = list(arm.joints.msg)
        self.jaw_target = (arm.gripper_width_mm() if gripper_target_mm is None else gripper_target_mm) / 1000
        self.completed = False

    def table(self, name, columns):
        stream = self.files.enter_context((self.directory / (name + ".csv")).open(
            "x", buffering=1 if name == "stages" else -1))
        writer = csv.writer(stream)
        writer.writerow(columns)
        self.tables[name] = writer
        self.counts[name] = 0

    def write(self, name, row):
        self.tables[name].writerow(row)
        self.counts[name] += 1

    def stage(self, name):
        self.stage_name = name
        self.write("stages", [time.time_ns(), name])
        print(f"专家采集 · {name}", flush=True)

    def action(self, stamp, joints, width):
        if joints is not None:
            self.joint_target = joints
        if width is not None:
            self.jaw_target = width
        self.write("action", [stamp, *self.joint_target, self.jaw_target, 0,
                              int(joints is not None), int(width is not None), self.stage_name])

    def feedback(self):
        reader = PiperCanArm(self.arm.robot, self.arm.gripper)
        previous = {}
        while not self.stop.is_set():
            reader.poll()
            if not all(fresh(s) for s in (reader.joints, reader.pose, reader.grip)):
                raise RuntimeError("机械臂采集反馈过期")
            p = reader.observed()
            grip = reader.grip.msg
            for key, sample, values in (
                ("joint_angles", reader.joints, reader.joints.msg),
                ("tcp_pose", reader.pose, ["base_link", *p.xyz_m, *p.quat_xyzw]),
                ("gripper_feedback", reader.grip, [grip.value, grip.force,
                                                  *(int(getattr(grip.foc_status, f)) for f in FLAGS)]),
            ):
                stamp = round(sample.timestamp * 1e9)
                if stamp >= self.start_ns and stamp > previous.get(key, 0):
                    self.write(key, [stamp, *values])
                    previous[key] = stamp
            self.stop.wait(.02)

    def camera(self, name, serial):
        import pyrealsense2 as rs

        w, h, fps = map(int, self.task["rgb_profile"].split("x"))
        with ExitStack() as resources:
            pipe = resources.enter_context(color_stream(serial, self.task["rgb_profile"]))
            writer = cv2.VideoWriter(str(self.directory / f"{name}.mp4"),
                                     cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
            resources.callback(writer.release)
            if not writer.isOpened():
                raise RuntimeError(f"{name} 无法打开 H.264 编码器")
            index = csv.writer(resources.enter_context((self.directory / f"{name}.frames.csv").open("x")))
            index.writerow(["video_index", "source_stamp_ns", "is_fill", "device_stamp_ms", "frame_number", "clock_source"])
            count, new = 0, 0
            origin = previous = None
            while not self.stop.is_set():
                frame = pipe.wait_for_frames(2000).get_color_frame()
                if not frame:
                    continue
                received = time.time_ns()
                domain = frame.get_frame_timestamp_domain()
                device_ms = frame.get_timestamp()
                if domain in (rs.timestamp_domain.global_time, rs.timestamp_domain.system_time):
                    stamp = round(device_ms * 1e6)
                    source = str(domain)
                    if abs(stamp - received) > 1_000_000_000:
                        raise RuntimeError(f"{name} 相机时间与主机时钟不一致")
                else:
                    stamp, source = received, "host_receive"
                if stamp < self.start_ns:
                    continue
                if previous and stamp - previous[0] >= 500_000_000:
                    raise RuntimeError(f"{name} 相机断流")
                origin = stamp if origin is None else origin
                slot = round((stamp - origin) * fps / 1e9)
                if slot < count:
                    continue
                img = np.asanyarray(frame.get_data()).copy()
                while count < slot:
                    writer.write(previous[1])
                    index.writerow([count, previous[0], 1, *previous[2:]])
                    count += 1
                writer.write(img)
                number = frame.get_frame_number()
                index.writerow([count, stamp, 0, device_ms, number, source])
                previous = (stamp, img, device_ms, number, source)
                new += 1
                self.frames[name] = dict(encoded=count+1, new=new, fill=count+1-new)
                self.latest[name] = (count, stamp, img)
                count += 1

    def start_worker(self, fn, *args):
        def worker():
            try:
                fn(*args)
            except BaseException as exc:
                self.errors.append(exc)
                self.stop.set()
        th = Thread(target=worker, name=fn.__name__)
        self.threads.append(th)
        th.start()

    def check(self):
        self.arm.check_cancelled()
        if self.errors:
            raise RuntimeError(f"专家采集出错: {self.errors[0]}") from self.errors[0]
        if any(time.time_ns()-s > 500_000_000 for _, s, _ in self.latest.copy().values()):
            raise RuntimeError("RGB 采集过期")

    def __enter__(self):
        self.start_ns = time.time_ns()
        try:
            angles = [f"{name}_rad" for name in ARM_JOINTS]
            self.table("stages", ["source_stamp_ns", "stage"])
            self.table("action", ["source_stamp_ns", *angles, "gripper_width_m", "gripper_manual",
                                  "sent_joints", "sent_gripper", "stage"])
            self.table("joint_angles", ["source_stamp_ns", *angles])
            self.table("tcp_pose", ["source_stamp_ns", "frame_id", "x_m", "y_m", "z_m",
                                    "qx", "qy", "qz", "qw"])
            self.table("gripper_feedback", ["source_stamp_ns", "width_m", "force_n", *FLAGS])
            self.start_worker(self.feedback)
            cameras = self.task["selected_cameras"]
            for name, spec in cameras.items():
                self.start_worker(self.camera, name, spec["serial"])
            deadline = time.monotonic() + 12
            while not (all(k in self.latest and self.latest[k][0] >= 30 for k in cameras)
                       and all(self.counts[k] for k in ("joint_angles", "tcp_pose", "gripper_feedback"))):
                self.check()
                if time.monotonic() > deadline:
                    raise TimeoutError("双相机或反馈未就绪")
                time.sleep(.02)
            self.check()
            self.arm.before_command, self.arm.on_action = self.check, self.action
            return self
        except BaseException:
            self.finish(False)
            raise

    def finish(self, completed):
        self.arm.before_command = self.arm.on_action = None
        self.stop.set()
        for th in self.threads:
            th.join()
        self.files.close()
        stop_control = getattr(self.arm, "stop_control", None)
        stopped = stop_control is not None and stop_control.requested.is_set()
        complete = bool(completed and not stopped and not self.errors and self.counts.get("action"))
        reason = "operator_stop" if stopped else (self.task.get("recording_end", "box_settled") if complete else "interrupted")
        summary = dict(complete=complete, stop_reason=reason,
                       start_ns=self.start_ns, stop_ns=time.time_ns(), samples=self.counts, frames=self.frames,
                       last_real_frame={key: row[0] for key, row in self.latest.items()})
        (self.directory / "capture.json").write_text(json.dumps(summary, indent=2))
        return summary["complete"]

    def __exit__(self, exc_type, exc, tb):
        ok = self.finish(exc_type is None and self.completed)
        if exc_type is None and not ok:
            raise RuntimeError("专家采集未完整结束")
