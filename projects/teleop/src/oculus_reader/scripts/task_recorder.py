#!/usr/bin/python3
"""Write one task episode from selected, source-timestamped ROS streams."""

import csv
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import time

from agx_arm_msgs.msg import GripperStatus
import cv2
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool, String

from realsense_video_recorder import TimedFrames

JOINTS = tuple(f"joint{i}" for i in range(1, 7))
FLAGS = ("voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
         "sensor_status", "driver_error_status", "driver_enable_status", "homing_status")
ANGLE_COLUMNS = [f"{name}_rad" for name in JOINTS]
SIGNALS = {
    "joint_angles": (JointState, "/feedback/joint_states", ANGLE_COLUMNS),
    "action": (JointState, "/control/joint_states", [*ANGLE_COLUMNS, "gripper_width_m", "gripper_manual"]),
    "tcp_pose": (PoseStamped, "/feedback/tcp_pose",
                 ["frame_id", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"]),
    "gripper_feedback": (GripperStatus, "/feedback/gripper_status", ["width_m", "force_n", *FLAGS]),
}


def stamp_ns(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def values(key, msg):
    if key == "tcp_pose":
        p, q = msg.pose.position, msg.pose.orientation
        return [msg.header.frame_id, p.x, p.y, p.z, q.x, q.y, q.z, q.w]
    if key == "gripper_feedback":
        return [msg.width, msg.force, *(getattr(msg, flag) for flag in FLAGS)]
    by_name = dict(zip(msg.name, msg.position))
    names = (*JOINTS, "gripper") if key == "action" else JOINTS
    return [by_name[name] for name in names]


class VideoTrack(TimedFrames):
    def __init__(self, directory, name, profile, files):
        width, height, self.fps = map(int, profile.split("x"))
        self.size = (width, height)
        path = directory / f"{name}.mp4"
        with path.open("xb"):
            pass
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), self.fps, self.size)
        files.callback(self.writer.release)
        if not self.writer.isOpened():
            raise RuntimeError(f"无法打开 H.264 编码器 {path}")
        self.index = csv.writer(files.enter_context((directory / f"{name}.frames.csv").open("x")))
        self.index.writerow(["video_index", "source_stamp_ns", "is_fill"])
        self._reset_timing()

    def index_frame(self, stamp_ns, fill):
        self.index.writerow([self.frame_count, stamp_ns, int(fill)])

    def write(self, msg):
        stamp = stamp_ns(msg)
        self._write_timed_frame(self._to_bgr(msg), stamp * 1e-9, stamp)


class TaskRecorder(Node):
    def __init__(self, files):
        super().__init__("task_recorder")
        self.directory = Path(self.declare_parameter("episode_dir", "").value)
        spec = json.loads((self.directory / "episode.json").read_text())
        self.files = files
        self.tables = {}
        self.videos = {}
        self.counts = {}
        self.seen = {}
        self.last_stamp = {}
        self.stream_gaps = set()
        self.ready = False
        self.start = self.stop = None
        self.start_gripper_width_m = None
        self.reason = "interrupted"
        self.done = False
        for key, enabled in spec["signals"].items():
            if enabled:
                kind, topic, columns = SIGNALS[key]
                handle = files.enter_context((self.directory / f"{key}.csv").open("x"))
                self.tables[key] = csv.writer(handle)
                self.tables[key].writerow(["source_stamp_ns", *columns])
                self.counts[key] = 0
                self.create_subscription(kind, topic, partial(self.on_signal, key), 20)
        for key, camera in spec["selected_cameras"].items():
            self.videos[key] = VideoTrack(self.directory, key, spec["rgb_profile"], files)
            topic = f"/camera/{camera['node']}/color/image_raw"
            self.create_subscription(Image, topic, partial(self.on_image, key), qos_profile_sensor_data)
        self.required = (self.tables.keys() | self.videos.keys()) - {"action"}
        self.gripper_manual = False
        self.create_subscription(Bool, "/capture/gripper_manual", self.on_gripper_manual, 1)
        self.events = self.create_subscription(String, "/capture/event", self.event, 10)
        self.ready_pub = self.create_publisher(Bool, "/capture/ready", 1)
        self.create_timer(0.1, self.check_ready)

    def stale_streams(self):
        now = time.monotonic()
        return {key for key in self.required if now - self.seen.get(key, float("-inf")) >= 0.5}

    def check_ready(self):
        stale = self.stale_streams()
        if self.start is not None and stale - self.stream_gaps:
            self.get_logger().warning(f"采集中反馈或图像中断：{sorted(stale)}")
            self.stream_gaps.update(stale)
        ready = not stale and self.count_publishers(self.events.topic_name) == 1
        if ready and not self.ready and self.start is None:
            self.get_logger().info("采集就绪。保持右手柄平稳，按 A 接管。")
        self.ready = ready
        self.ready_pub.publish(Bool(data=ready))

    def on_gripper_manual(self, msg):
        self.gripper_manual = msg.data

    def observe(self, key, stamp):
        if stamp <= self.last_stamp.get(key, 0):
            return False
        self.last_stamp[key] = stamp
        self.seen[key] = time.monotonic()
        return True

    def on_signal(self, key, msg):
        stamp = stamp_ns(msg)
        if not self.observe(key, stamp):
            return
        row = values(key, msg)
        if key == "action":
            row.append(int(self.gripper_manual))
        if self.start is not None and stamp >= self.start and not self.done:
            self.tables[key].writerow([stamp, *row])
            self.counts[key] += 1

    def on_image(self, key, msg):
        track = self.videos[key]
        if (msg.width, msg.height) != track.size or stamp_ns(msg) <= 0:
            raise ValueError(f"{key} 的图像尺寸或时间戳无效")
        if not self.observe(key, stamp_ns(msg)):
            return
        if self.start is not None and stamp_ns(msg) >= self.start and not self.done:
            track.write(msg)

    def event(self, msg):
        event = json.loads(msg.data)
        if event["event"] == "start" and self.start is None:
            self.start = event["stamp_ns"]
            self.start_gripper_width_m = event.get("gripper_width_m")
        elif self.start is not None and event["event"] in ("operator_stop", "interrupted"):
            self.stop = event["stamp_ns"]
            self.stream_gaps.update(self.stale_streams())
            self.reason = event["event"]
            self.done = True

    def finish(self):
        self.files.close()
        cameras = {k: {"encoded": v.frame_count, "fill": v.timestamp_fill_frames,
                       "new": v.frame_count - v.timestamp_fill_frames}
                   for k, v in self.videos.items()}
        complete = (self.reason == "operator_stop" and not self.stream_gaps and all(self.counts.values())
                    and all(v["new"] for v in cameras.values()))
        result = dict(complete=bool(complete), stop_reason=self.reason, start_ns=self.start,
                      stop_ns=self.stop, start_gripper_width_m=self.start_gripper_width_m,
                      samples=self.counts, frames=cameras, stale_streams=sorted(self.stream_gaps))
        with (self.directory / "capture.json").open("x") as handle:
            json.dump(result, handle, indent=2)


def main():
    cv2.setNumThreads(1)
    rclpy.init()
    with ExitStack() as files:
        node = TaskRecorder(files)
        try:
            while rclpy.ok() and not node.done:
                rclpy.spin_once(node, timeout_sec=0.2)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.finish()
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
