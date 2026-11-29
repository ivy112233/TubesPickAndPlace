"""Interactively calibrate and save a placement joint target for one slot."""

from __future__ import annotations

import argparse
import sys
import time

from .cli_arguments import slot_name
from .configuration import (
    DEFAULT_CONFIG,
    load_config,
    save_placement_slot_joint,
)
from .jog_place_xyz import (
    JogMotion,
    StopRequested,
    TerminalKeys,
    coarse_target,
    prepare_direct_motion,
    print_pose,
)
from .piper_hardware import PiperHardware


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Move to a box-2 placement pose and save the Enter-key joint target"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--slot", type=slot_name, required=True)
    parser.add_argument("--start-z", type=float, default=0.214)
    parser.add_argument(
        "--step-mm", type=float, default=2.0,
        help="XY 点动步长，默认 2 mm；建议 1--5 mm",
    )
    parser.add_argument(
        "--speed-percent", type=int, choices=range(1, 31), default=20,
        help="点动速度，默认 20%%",
    )
    parser.add_argument("--xy-limit-mm", type=float, default=30.0)
    parser.add_argument("--z-limit-mm", type=float, default=1.0)
    parser.add_argument("--timeout-s", type=float, default=20.0)
    return parser


def run(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    if not 0.05 < arguments.start_z < 0.6:
        raise ValueError("--start-z must be between 0.05 and 0.6 m")
    if not 0.25 <= arguments.step_mm <= 5.0:
        raise ValueError("--step-mm must be between 0.25 and 5 mm")
    target = coarse_target(config, arguments)
    target[2] = float(arguments.start_z)
    hardware = PiperHardware(str(config["arm"]["channel"]))
    print_pose(target, f"目标 2:{arguments.slot} 粗定位")
    print("A/D=X，W/S=Y；Enter=保存当前关节角；Q/Esc=退出", flush=True)
    try:
        hardware.connect()
        prepare_direct_motion(
            hardware, arguments.speed_percent,
            str(config["arm"].get("payload", "half")),
        )
        with TerminalKeys() as keys:
            # Use the live TCP feedback as the starting point and send a
            # Cartesian point command.  The old direct IK/move_j path could
            # be accepted by the controller without producing motion for a
            # valid interior slot branch.
            hardware.move_to_tcp_target(
                target,
                position_tolerance_m=0.006,
                timeout_s=max(30.0, float(arguments.timeout_s)),
                stable_delta_m=0.0005,
                orientation_tolerance_rad=0.05,
                completion_fraction=0.20,
                label="到达放置伺服粗位置",
                linear=False,
            )
            motion = JogMotion(
                hardware, config, keys, arguments.timeout_s,
                hardware.snapshot().joint_rad,
            )
            # Keep the requested calibration Z/RPY fixed; only the actual
            # coarse XY feedback is allowed to become the jog origin.
            origin = target.copy()
            origin[:2] = hardware.snapshot().tcp_pose[:2]
            step_m = arguments.step_mm / 1000.0
            while True:
                pose, _ = motion.read()
                key = keys.poll()
                if key in ("q", "\x1b", "\x03"):
                    return 0
                if key in ("\r", "\n"):
                    snapshot = hardware.snapshot()
                    save_placement_slot_joint(
                        arguments.config, config, 2, arguments.slot,
                        snapshot.joint_rad.tolist(), snapshot.tcp_pose.tolist(),
                    )
                    print(
                        f"【完成】已保存 2:{arguments.slot} 关节角："
                        f"{snapshot.joint_rad.tolist()}", flush=True,
                    )
                    return 0
                if key in ("a", "d", "w", "s"):
                    # Reuse the guarded single-axis jog implementation and
                    # force Z/RPY to remain fixed at the calibrated height.
                    direction = {"a": (0, -1), "d": (0, 1), "w": (1, 1), "s": (1, -1)}[key]
                    candidate = pose.copy()
                    candidate[direction[0]] += direction[1] * step_m
                    candidate[2] = origin[2]
                    candidate[3:] = origin[3:]
                    if ((candidate[:2] - origin[:2]) @ (candidate[:2] - origin[:2])) ** 0.5 > arguments.xy_limit_mm / 1000.0:
                        print("【范围】已达到 XY 点动范围", flush=True)
                    else:
                        # The operator records the actual feedback pose, so use
                        # the coarse interactive arrival gate.  A 0.25 mm gate
                        # at 5% speed can leave Piper's small XY command inside
                        # its deadband.
                        motion.move(
                            candidate, f"点动 {key.upper()}", fine=False,
                            coarse_tolerance_m=0.006,
                        )
                time.sleep(0.02)
    except (StopRequested, KeyboardInterrupt):
        return 0
    finally:
        hardware.disconnect()


def main() -> int:
    try:
        return run(build_parser().parse_args())
    except (RuntimeError, ValueError) as error:
        print(f"【失败】{error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
