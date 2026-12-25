"""Exercise the episode writer with synthetic ROS messages and real H.264 files."""

import csv
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import cv2
import pytest
import rclpy
from sensor_msgs.msg import Image
from std_msgs.msg import String

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from task_recorder import JOINTS, SIGNALS, TaskRecorder


@pytest.mark.parametrize("end", ["operator_stop", "interrupted"])
def test_capture_window_and_frame_index(tmp_path, end):
    task = {"signals": dict.fromkeys(SIGNALS, True), "rgb_profile": "640x480x30",
            "selected_cameras": {k: {"node": k} for k in ("wrist_d435_1", "global_d455")}}
    (tmp_path / "episode.json").write_text(json.dumps(task))
    rclpy.init(args=["--ros-args", "-p", f"episode_dir:={tmp_path}"])
    try:
        with ExitStack() as files:
            node = TaskRecorder(files)
            try:
                def sample(ns):
                    for key, (kind, _, _) in SIGNALS.items():
                        msg = kind()
                        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
                        if key in ("action", "joint_angles"):
                            msg.name = ["gripper", *reversed(JOINTS)]
                            msg.position = [0.054, 6., 5., 4., 3., 2., 1.]
                        node.on_signal(key, msg)
                    image = Image(width=640, height=480, step=640*3, encoding="rgb8")
                    image.data = bytes(480 * 640 * 3)
                    image.header.stamp = msg.header.stamp
                    for key in task["selected_cameras"]:
                        node.on_image(key, image)

                def event(name, ns):
                    node.event(String(data=json.dumps({"event": name, "stamp_ns": ns})))

                sample(10**9)
                event("start", 2*10**9)
                sample(2*10**9 - 1)  # Queued before A
                sample(2*10**9)
                sample(2*10**9 + 66666667)  # One missing frame at 30 Hz
                event(end, 3*10**9)
                sample(3*10**9 + 1)
                node.finish()
            finally:
                node.destroy_node()
    finally:
        rclpy.try_shutdown()
    result = json.loads((tmp_path / "capture.json").read_text())
    assert result["complete"] == (end == "operator_stop")
    assert result["samples"] == dict.fromkeys(SIGNALS, 2)
    for key in task["selected_cameras"]:
        assert result["frames"][key] == {"encoded": 3, "fill": 1, "new": 2}
        with (tmp_path / f"{key}.frames.csv").open() as handle:
            assert list(csv.reader(handle))[1:] == [
                ["0", "2000000000", "0"], ["1", "2000000000", "1"], ["2", "2066666667", "0"]]
        cap = cv2.VideoCapture(str(tmp_path / f"{key}.mp4"))
        try:
            assert cap.isOpened() and cap.read()[0]
            assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        finally:
            cap.release()
    with (tmp_path / "joint_angles.csv").open() as handle:
        row = next(csv.DictReader(handle))
        assert row["joint1_rad"] == "1.0" and row["joint6_rad"] == "6.0"
    assert len(list(tmp_path.glob("*.mp4"))) == 2
