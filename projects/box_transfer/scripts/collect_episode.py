#!/usr/bin/env python3
"""Prepare a box-transfer task and hand its measured state to the shared recorder."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
TELEOP = PROJECT.parent / "teleop"
sys.path.insert(0, str(PROJECT / "src"))
from pick_from_fixture import prepare_capture
from tube_box_transfer.hardware.piper_can import driver_lease

PREPARATIONS = {"pick_from_fixture": prepare_capture}


def load_task(name):
    config = PROJECT / "config/teleop" / f"{name}.json"
    task = json.loads(config.read_text())
    rig = json.loads((TELEOP / "src/oculus_reader/config/camera_rig.json").read_text())
    if task["task"] != name or task["prepare"] not in PREPARATIONS:
        raise ValueError(f"未知任务或准备流程 {config}")
    signals = {"tcp_pose", "joint_angles", "gripper_feedback", "action"}
    for key, known in (("cameras", rig.keys()), ("signals", signals)):
        flags = task[key]
        if flags.keys() - known or any(type(value) is not bool for value in flags.values()):
            raise ValueError(f"{key} 含未知通道或开关不是布尔值")
    selected = {key: rig[key] for key, enabled in task["cameras"].items() if enabled}
    serials = [camera["serial"] for camera in selected.values()]
    if not all(serials) or len(set(serials)) != len(serials):
        raise ValueError("每台启用相机必须具有唯一的实物序列号，请先更新 camera_rig.json")
    if not selected and not any(task["signals"].values()):
        raise ValueError("请至少选择一个采集通道")
    if task["rgb_profile"] not in ("640x480x30", "424x240x30"):
        raise ValueError("未知的 RGB 配置")
    if task["robot_model"] != "piper_x":
        raise ValueError("当前取盒准备和遥操使用 Piper X")
    gain = task.get("motion_gain", 1.0)
    if type(gain) not in (int, float) or not 0 < gain <= 1:
        raise ValueError("motion_gain 应在 (0, 1] 范围内")
    if not 0 < task["gripper_max_width_mm"] <= 90:
        raise ValueError("Piper X 遥操最大开度应在 (0, 90] mm")
    if not str(task["output_dir"]).strip():
        raise ValueError("缺少 output_dir")
    task["selected_cameras"] = selected
    task["output_dir"] = str((PROJECT / Path(task["output_dir"]).expanduser()).resolve())
    return task


def run_ros(directory, lease_fd):
    proc = subprocess.Popen(["ros2", "launch", "oculus_reader", "task_capture.launch.py",
                             f"episode_dir:={directory}"], start_new_session=True, pass_fds=(lease_fd,))
    try:
        return proc.wait()
    except BaseException:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            proc.wait()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=sorted(p.stem for p in (PROJECT / "config/teleop").glob("*.json")))
    parser.add_argument("--execute", action="store_true", help="执行真机抓盒并等待 Quest 接管")
    parser.add_argument("--side", choices=("right", "left"), default="right", help="取盒侧，默认右侧")
    parser.add_argument("--can", help="覆盖任务的 CAN 接口")
    parser.add_argument("--target-uv", nargs=2, type=int, metavar=("U", "V"),
                        help="原始 D455 图像中期望的盒底中心像素")
    parser.add_argument("--target-yaw-rad", type=float, help="盒子在桌面坐标系的期望方向")
    parser.add_argument("--mark-final-box", action="store_true", help="成功采集后在 D455 终帧框选所放盒子")
    args = parser.parse_args()
    task = load_task(args.task)
    if args.mark_final_box and "global_d455" not in task["selected_cameras"]:
        parser.error("--mark-final-box 需要启用全局 D455")
    task["side"] = args.side
    if args.can:
        task["can_port"] = args.can
    width, height, _ = map(int, task["rgb_profile"].split("x"))
    if args.target_uv and (not 0 <= args.target_uv[0] < width or not 0 <= args.target_uv[1] < height
                           or "global_d455" not in task["selected_cameras"]):
        parser.error("--target-uv 需要启用 D455，且像素需在原图范围内")
    if args.target_yaw_rad is not None and not math.isfinite(args.target_yaw_rad):
        parser.error("--target-yaw-rad 需为有限数值")
    task["target"] = {"image": "global_d455.mp4#frame=0" if "global_d455" in task["selected_cameras"] else None,
                      "image_size_px": [width, height], "center_uv_px": args.target_uv,
                      "yaw_rad": args.target_yaw_rad}
    execute_preparation = PREPARATIONS[task["prepare"]](task)
    print(json.dumps(task, indent=2, ensure_ascii=False), flush=True)
    if not args.execute:
        print("离线预检通过。--execute 才会运行 P0–P5。")
        return

    with driver_lease() as lease_fd:
        subprocess.run(["ros2", "run", "oculus_reader", "check_quest_usb.sh"], check=True)
        devices = subprocess.check_output(["rs-enumerate-devices", "-s"], text=True)
        for cam in task["selected_cameras"].values():
            if cam["serial"] not in devices.split():
                raise RuntimeError(f"未找到配置中的 {cam['node']}，序列号 {cam['serial']}")
        # A separate ROS domain keeps generic control topics away from other projects.
        nodes = subprocess.check_output(["ros2", "node", "list", "--no-daemon"], text=True)
        if nodes.strip():
            raise RuntimeError(f"采集 ROS 域已被占用：{nodes}")
        root = Path(task["output_dir"])
        root.mkdir(parents=True, exist_ok=True)
        directory = root / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:12]}"
        directory.mkdir()
        print(f"本次数据目录 {directory}", flush=True)
        task["ros_domain_id"] = os.environ["ROS_DOMAIN_ID"]
        result = {"outcome": "interrupted"}
        try:
            manifest = directory / "episode.json"
            manifest.write_text(json.dumps(task, ensure_ascii=False, indent=2))
            task["handover"] = execute_preparation()
            updated = manifest.with_suffix(".tmp")
            updated.write_text(json.dumps(task, ensure_ascii=False, indent=2))
            updated.replace(manifest)
            code = run_ros(directory, lease_fd)
            capture_path = directory / "capture.json"
            if code or not capture_path.exists() or not json.loads(capture_path.read_text())["complete"]:
                raise RuntimeError("采集中断或缺少所选通道的数据，已保留本次目录")
            answer = ""
            if sys.stdin.isatty():
                answer = input("盒子是否成功放在目标位置？[y 成功 / n 失败 / 回车待标注] ").strip().lower()
            result["outcome"] = {"y": "success", "n": "failed"}.get(answer, "unlabeled")
        except Exception as exc:
            result["error"] = str(exc)
            raise
        finally:
            (directory / "result.json").write_text(json.dumps(result, indent=2))

    if args.mark_final_box and result["outcome"] == "success":
        from mark_table_placement import mark
        print(f"D455 放置框已保存到 {mark(directory)}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyError, EOFError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
