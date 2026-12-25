#!/usr/bin/env python3
"""Preview or run the taught fixture pickup."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT.parent.parent / "pyAgxArm")]
from tube_box_transfer.skills.fixture_pick import (
    FixturePickup,
    check_fixture_lines,
    measured_state,
    plan_pick,
)

DEFAULT_RECORD = PROJECT / "data/teaching/piper_x/20261210_130657_b5dc735cba754e41bf2fb1e3bfd27fdc.json"


def prepare_capture(task):
    trajectory = PROJECT / task["trajectory"]
    plan = plan_pick(trajectory, side=task.get("side", "right"))
    check_fixture_lines(plan)
    task["trajectory_sha256"] = hashlib.sha256(trajectory.read_bytes()).hexdigest()
    return lambda: execute_pick(plan, task["can_port"])


def execute_pick(plan, channel):
    from tube_box_transfer.hardware.piper_can import connected_piper

    with connected_piper(channel) as arm:
        state = FixturePickup(arm, plan).pick_from_fixture(measured_state(arm, "empty"), "base")
        print(f"P5 已到达，夹爪实测 {1000 * state.gripper_width_m:.1f} mm。"
              "请目视确认盒子夹稳，等采集就绪后按 A。", flush=True)
        return asdict(state)


def main():
    parser = argparse.ArgumentParser(description="Piper X 固定盒座取盒")
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_RECORD)
    parser.add_argument(
        "--approach-offset-mm", type=float,
        help="P1 相对伸入点沿基座 X 后退的距离（默认右侧 100 mm，左侧 95 mm）",
    )
    parser.add_argument(
        "--side", choices=("right", "left"), default="right",
        help="选择盒位，左侧沿基座 Y+ 平移 190 mm（默认右侧）",
    )
    parser.add_argument("--can", default="can0", help="已激活的搬运臂 CAN 接口")
    parser.add_argument("--execute", action="store_true", help="通过 pyAgxArm 直连真机")
    args = parser.parse_args()
    plan = plan_pick(
        args.trajectory, approach_offset_mm=args.approach_offset_mm, side=args.side
    )
    lines = check_fixture_lines(plan)
    if not args.execute:
        print(f"盒位 {args.side} · 示教文件 {args.trajectory}")
        print("阶段     基座 XYZ (mm)                       夹爪目标 (mm)   运动")
        stages = (
            ("P0", plan.overhead, 90, "MoveJ"),
            ("P1", plan.approach, 90, "EAIK 直线"),
            ("P2", plan.insert, 90, "EAIK 直线"),
            ("P3", plan.insert, 50, "原位夹紧"),
            ("P4", plan.lift, 50, "EAIK 直线"),
            ("P5", plan.handover, 50, "EAIK 直线交接"),
        )
        for label, point, width, mode in stages:
            xyz = " ".join(f"{value * 1000:9.2f}" for value in point.xyz_m)
            print(f"{label}       {xyz}       {width}              {mode}")
        angles = " ".join(f"{q:.5f}" for q in plan.overhead_joints_rad)
        print(f"P0 · 六轴目标 (rad) {angles}")
        durations = "/".join(f"{line.times_s[-1]:.1f}" for line in lines)
        print(f"P1/P2/P4/P5 · 直线预检通过，计划时长 {durations} 秒")
        return

    from tube_box_transfer.hardware.piper_can import piper_session

    with piper_session(args.can) as arm:
        state = FixturePickup(arm, plan).pick_from_fixture(measured_state(arm, "empty"), "base")
        print(f"取盒动作执行完毕，P5 已停稳，实测开度 {state.gripper_width_m * 1000:.1f} mm。")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, TimeoutError, OSError, KeyError, IndexError, ImportError) as exc:
        sys.exit(str(exc))
