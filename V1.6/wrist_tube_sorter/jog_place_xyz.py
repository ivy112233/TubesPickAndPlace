"""Approach a taught destination, then jog XYZ with fixed orientation."""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
import os
import select
import signal
import sys
import termios
import time
import tty

import numpy as np

from .cli_arguments import slot_name
from .configuration import DEFAULT_CONFIG, load_config
from .jog_grasp_height import adjusted_step, step_from_mm
from .kinematics import rotation_error_rad, solve_inverse_kinematics
from .piper_hardware import (
    PiperHardware, _arm_is_emergency_stopped, _feedback_stamp, _message_values,
)
from .rack_teaching import (
    interpolate_pregrasp_pose, nearest_corner_joint_target,
)


JOG_KEYS = {
    "a": (0, -1), "d": (0, 1),
    "w": (1, 1), "s": (1, -1),
    "r": (2, 1), "v": (2, -1),
}
FEEDBACK_TIMEOUT_S = 0.5
XY_TOLERANCE_M = 0.00025
Z_TOLERANCE_M = 0.0003
ORIENTATION_TOLERANCE_RAD = 0.02


class StopRequested(Exception):
    """The operator requested program exit without further arm commands."""


class TerminalKeys(AbstractContextManager):
    """Read single keys and restore terminal settings on every exit path."""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        self.old_sigterm = signal.getsignal(signal.SIGTERM)
        tty.setcbreak(self.fd)
        signal.signal(signal.SIGTERM, self._terminate)
        return self

    @staticmethod
    def _terminate(signum, frame):
        del signum, frame
        raise KeyboardInterrupt

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, exc_value, traceback
        try:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
        finally:
            signal.signal(signal.SIGTERM, self.old_sigterm)

    def poll(self) -> str | None:
        """Drain pending input, retaining exit keys ahead of any jog key."""
        keys = []
        while select.select([self.fd], [], [], 0)[0]:
            data = os.read(self.fd, 4096)
            if not data:
                raise StopRequested
            keys.extend(data.decode("utf-8", errors="ignore").lower())
        if any(key in ("q", " ", "\x1b", "\x03") for key in keys):
            raise StopRequested
        return keys[-1] if keys else None


def _finite_range(lower: float, upper: float, label: str):
    def parse(value: str) -> float:
        try:
            result = float(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"{label} must be numeric"
            ) from error
        if not np.isfinite(result) or not lower <= result <= upper:
            raise argparse.ArgumentTypeError(
                f"{label} must be between {lower} and {upper}"
            )
        return result

    return parse


def build_parser() -> argparse.ArgumentParser:
    """Build a terminal-only placement XYZ jog command."""
    parser = argparse.ArgumentParser(
        description="Move to box 2 coarse XY at TCP Z=0.214 m, then jog XYZ"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--slot", type=slot_name, default="E2")
    parser.add_argument(
        "--start-z", type=_finite_range(0.06, 0.55, "start Z"), default=0.214,
        metavar="M", help="initial TCP Z in metres (default: 0.214)",
    )
    parser.add_argument(
        "--transit-z", type=_finite_range(0.06, 0.55, "transit Z"),
        metavar="M", help="legacy option, ignored: move directly to --start-z",
    )
    parser.add_argument(
        "--step-mm", type=step_from_mm, default=0.001, metavar="MM",
        help="XYZ step in mm, 0.25--5 (default: 1)",
    )
    parser.add_argument(
        "--speed-percent", type=int, choices=range(1, 11), default=5,
        metavar="1..10", help="motion speed (default: 5%%)",
    )
    parser.add_argument(
        "--xy-limit-mm", type=_finite_range(1, 50, "XY radius"), default=30.0,
        metavar="MM", help="jog radius around coarse XY (default: 30 mm)",
    )
    parser.add_argument(
        "--z-limit-mm", type=_finite_range(1, 50, "Z range"), default=20.0,
        metavar="MM", help="jog range above/below start Z (default: 20 mm)",
    )
    parser.add_argument(
        "--timeout-s", type=_finite_range(1, 60, "motion timeout"),
        default=20.0,
        help="timeout for each move (default: 20 s)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print configured targets and bounds without connecting to CAN",
    )
    return parser


def coarse_target(config: dict, arguments: argparse.Namespace) -> np.ndarray:
    """Use box-2 corner XY and its fixed placement RPY, replacing only Z."""
    teaching = config["rack_teaching"]
    box = (teaching.get("boxes") or {}).get("2")
    if not isinstance(box, dict):
        raise ValueError("box 2 has no four-corner teaching")
    target = interpolate_pregrasp_pose(
        box, arguments.slot, float(teaching["orientation_tolerance_rad"])
    )
    fixed_rpy = config["grasp"].get("place_fixed_rpy_rad")
    if fixed_rpy is not None:
        rpy = np.asarray(fixed_rpy, dtype=np.float64)
        if rpy.shape != (3,) or not np.isfinite(rpy).all():
            raise ValueError(
                "grasp.place_fixed_rpy_rad must contain 3 numbers"
            )
        target[3:] = rpy
    if (
        np.any(np.abs(target[[3, 5]]) > np.pi)
        or abs(target[4]) > np.pi / 2
    ):
        raise ValueError(
            "fixed RPY must satisfy the Piper Cartesian angle limits"
        )
    target[2] = float(arguments.start_z)
    z_limit = float(arguments.z_limit_mm) / 1000.0
    if not 0.05 < target[2] - z_limit < target[2] + z_limit < 0.6:
        raise ValueError("the whole Z jog range must be inside 0.05--0.6 m")
    limits = np.asarray(config["arm"]["joint_limits_rad"], dtype=np.float64)
    if (
        limits.shape != (6, 2) or not np.isfinite(limits).all()
        or np.any(limits[:, 0] >= limits[:, 1])
    ):
        raise ValueError(
            "arm.joint_limits_rad must contain six valid intervals"
        )
    return target


def jog_target(pose, origin, rpy, key, step_m, xy_limit_m, z_limit_m):
    """Build one bounded, single-axis step from actual feedback."""
    target = np.asarray(pose, dtype=np.float64).copy()
    axis, direction = JOG_KEYS[key]
    target[axis] += direction * float(step_m)
    target[3:] = rpy
    if (
        np.linalg.norm(target[:2] - origin[:2]) > xy_limit_m + 1e-9
        or abs(target[2] - origin[2]) > z_limit_m + 1e-9
    ):
        raise ValueError("已达到点动范围；本次按键未发送运动指令。")
    return target


def prepare_direct_motion(hardware, speed_percent, payload_level):
    """Enable position control without reading current joint angles."""
    robot = hardware.robot
    payload_level = str(payload_level).strip().lower()
    valid_payloads = tuple(robot.OPTIONS.PAYLOAD.value_list())
    if payload_level not in valid_payloads:
        raise ValueError(f"Piper payload must be one of {valid_payloads}")
    hardware._reject_latched_emergency_stop()
    hardware._enable_all_joints_stably(timeout_s=10.0)
    robot.set_installation_pos(robot.OPTIONS.INSTALLATION_POS.HORIZONTAL)
    if not robot.set_payload(payload_level, timeout=2.0):
        raise RuntimeError(
            f"Piper payload setting was not acknowledged: {payload_level}"
        )
    robot.set_speed_percent(int(speed_percent))
    robot.set_tcp_offset([0.0] * 6)
    robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.P)
    print("【初始化】使能与位置模式已设置；不读取当前关节角。", flush=True)


class JogMotion:
    """Check bounded IK targets and fresh feedback while polling exit keys."""

    def __init__(self, hardware, config, keys, timeout_s, seed_joint_rad):
        self.hardware = hardware
        self.config = config
        self.keys = keys
        self.timeout_s = float(timeout_s)
        self.limits = np.asarray(config["arm"]["joint_limits_rad"], np.float64)
        self.seed_joint_rad = np.asarray(seed_joint_rad, np.float64).copy()
        if (
            self.seed_joint_rad.shape != (6,)
            or not np.isfinite(self.seed_joint_rad).all()
        ):
            raise ValueError(
                "IK seed must contain six finite saved joint values"
            )
        self.last_stamp = None
        self.last_advance = time.monotonic()

    def read(self):
        """Read only Cartesian feedback and reject invalid or stale poses."""
        if _arm_is_emergency_stopped(self.hardware.robot.get_arm_status()):
            raise RuntimeError("机械臂处于急停状态，结束运行。")
        message = self.hardware.robot.get_tcp_pose()
        pose = _message_values(message, "TCP")
        stamp = _feedback_stamp(message)
        if stamp is None:
            raise RuntimeError("TCP 反馈缺少源时间戳，结束运行。")
        now = time.monotonic()
        fresh = self.last_stamp is None or stamp > self.last_stamp
        if fresh:
            self.last_stamp = stamp
            self.last_advance = now
        if now - self.last_advance >= FEEDBACK_TIMEOUT_S:
            raise RuntimeError("TCP 反馈超过 0.5 秒未更新，结束运行。")
        return pose, fresh

    def _fresh_pose(self):
        while True:
            self.keys.poll()
            pose, fresh = self.read()
            if fresh:
                return pose
            time.sleep(0.02)

    def _solve_target(self, target, seed):
        return solve_inverse_kinematics(
            target, seed, self.hardware.robot.fk, self.limits,
            position_tolerance_m=0.0005, orientation_tolerance_rad=0.005,
        )

    def _check_path(self, before, target, seed):
        """Reject an unreachable sampled linear path before sending it."""
        delta_rpy = (target[3:] - before[3:] + np.pi) % (2 * np.pi) - np.pi
        count = max(
            1, int(np.ceil(np.linalg.norm(target[:3] - before[:3]) / 0.02)),
            int(np.ceil(np.linalg.norm(delta_rpy) / 0.15)),
        )
        for fraction in np.linspace(1.0 / count, 1.0, count):
            self.keys.poll()  # Discard jog keys during path checks/motion.
            self.read()
            waypoint = target.copy()
            waypoint[:3] = before[:3] + fraction * (target[:3] - before[:3])
            waypoint[3:] = (
                before[3:] + fraction * delta_rpy + np.pi
            ) % (2 * np.pi) - np.pi
            seed = self._solve_target(waypoint, seed)
        return seed

    def move(
        self, target, label, fine=True, direct=False,
        coarse_tolerance_m: float | None = None,
    ):
        """Send a saved-seed joint approach or a checked linear XYZ jog."""
        self.keys.poll()
        if direct:
            # The initial branch comes from recorded box-2 corners, never
            # measured joint angles. Send the target before reading TCP.
            before = None
            solved = self._solve_target(target, self.seed_joint_rad)
            self.keys.poll()
            self.hardware.robot.move_j(solved.tolist())
        else:
            before = self._fresh_pose()
            solved = self._check_path(before, target, self.seed_joint_rad)
            self.keys.poll()
            self.hardware.command_tcp_target_nowait(target, linear=True)
        self.seed_joint_rad = solved.copy()
        deadline = time.monotonic() + self.timeout_s
        displacement = (
            np.zeros(3) if before is None else target[:3] - before[:3]
        )
        distance_squared = float(displacement @ displacement)
        stable_count = 0
        previous = None
        while time.monotonic() < deadline:
            self.keys.poll()
            pose, fresh = self.read()
            if fresh:
                xy_error = float(np.linalg.norm(pose[:2] - target[:2]))
                z_error = float(abs(pose[2] - target[2]))
                orientation_error = rotation_error_rad(pose[3:], target[3:])
                progress = (
                    1.0 if distance_squared < 1e-12 else
                    float(
                        ((pose[:3] - before[:3]) @ displacement)
                        / distance_squared
                    )
                )
                stable = (
                    previous is not None
                    and np.linalg.norm(pose[:3] - previous[:3]) <= (
                        max(0.00015, 0.10 * float(coarse_tolerance_m))
                        if coarse_tolerance_m is not None else 0.00015
                    )
                )
                tolerance = (
                    float(coarse_tolerance_m)
                    if coarse_tolerance_m is not None else
                    (XY_TOLERANCE_M if fine else 0.0015)
                )
                reached = (
                    xy_error <= tolerance
                    and z_error <= tolerance
                    and orientation_error <= (
                        0.05 if coarse_tolerance_m is not None
                        else ORIENTATION_TOLERANCE_RAD
                    )
                    and progress >= 0.5
                )
                stable_count = stable_count + 1 if reached and stable else 0
                if stable_count >= 3:
                    print_pose(pose, label)
                    return pose.copy()
                previous = pose.copy()
            time.sleep(0.02)
        raise RuntimeError(f"{label} 超时；未确认到位，结束点动。")


def print_pose(pose, label="实际 TCP") -> None:
    """Print Cartesian feedback in millimetres and orientation in radians."""
    print(
        f"【{label}】XYZ={np.round(pose[:3] * 1000, 3).tolist()} mm；"
        f"RPY={np.round(pose[3:], 6).tolist()} rad", flush=True,
    )


def run(arguments: argparse.Namespace) -> int:
    """Approach box 2 and handle bounded XYZ jogs without owning a camera."""
    config = load_config(arguments.config)
    target = coarse_target(config, arguments)
    seed_name, seed = nearest_corner_joint_target(
        config["rack_teaching"]["boxes"]["2"], arguments.slot
    )
    xy_limit = float(arguments.xy_limit_mm) / 1000.0
    z_limit = float(arguments.z_limit_mm) / 1000.0
    print_pose(target, f"目标 2:{arguments.slot} 四角粗定位")
    print(
        f"【参数】直达粗位置；IK 使用已保存角点 {seed_name}；"
        f"速度 {arguments.speed_percent}%；步长 {arguments.step_mm * 1000:.2f} mm；"
        f"XY 半径 {arguments.xy_limit_mm:.1f} mm；"
        f"Z ±{arguments.z_limit_mm:.1f} mm。",
        flush=True,
    )
    if arguments.transit_z is not None:
        print(
            "【兼容】--transit-z 不再使用；直接移动到指定粗位置和高度。",
            flush=True,
        )
    if arguments.dry_run:
        print("【离线】仅检查配置和目标；未连接机械臂。", flush=True)
        return 0
    if not sys.stdin.isatty():
        raise RuntimeError("请在交互终端运行；只查看目标请添加 --dry-run。")

    print(
        "按键（终端需保持焦点）：A/D=X-/X+，W/S=Y+/Y-，R/V=Z+/Z-；"
        "F/C=减半/加倍步长，P=坐标，空格/Q/Esc=直接退出程序。",
        flush=True,
    )
    hardware = PiperHardware(str(config["arm"]["channel"]))
    result = 0
    with TerminalKeys() as keys:
        try:
            hardware.connect()
            prepare_direct_motion(
                hardware, arguments.speed_percent,
                str(config["arm"].get("payload", "half")),
            )
            motion = JogMotion(
                hardware, config, keys, arguments.timeout_s, seed,
            )
            pose = motion.move(target, "到达点动起点", direct=True)
            locked_rpy = target[3:].copy()
            step_m = float(arguments.step_mm)
            print("【就绪】姿态已固定；按键点动 XYZ。", flush=True)
            while True:
                pose, _ = motion.read()
                if rotation_error_rad(pose[3:], locked_rpy) > 0.03:
                    raise RuntimeError("实际姿态偏离锁定姿态，结束点动。")
                if (
                    np.linalg.norm(pose[:2] - target[:2])
                    > xy_limit + 0.0015
                    or abs(pose[2] - target[2]) > z_limit + 0.0015
                ):
                    raise RuntimeError("实际位置超出点动范围，结束点动。")
                key = keys.poll()
                if key in JOG_KEYS:
                    try:
                        next_target = jog_target(
                            pose, target, locked_rpy, key, step_m,
                            xy_limit, z_limit,
                        )
                    except ValueError as error:
                        print(f"【范围】{error}", flush=True)
                    else:
                        motion.move(next_target, f"点动 {key.upper()}")
                elif key in ("f", "c"):
                    step_m = adjusted_step(step_m, finer=key == "f")
                    print(f"【步长】{step_m * 1000:.2f} mm", flush=True)
                elif key == "p":
                    print_pose(pose)
                time.sleep(0.02)
        except (StopRequested, KeyboardInterrupt):
            print("【退出】直接退出程序，保留机械臂原控制状态。", flush=True)
        except Exception as error:
            print(f"【失败】{error}", file=sys.stderr, flush=True)
            result = 1
        finally:
            # Disconnect releases host resources without changing enable state
            # or replacing a target already executing on the controller.
            hardware.disconnect()
    return result


def main() -> int:
    """Run the command-line entry point."""
    arguments = build_parser().parse_args()
    try:
        return run(arguments)
    except (RuntimeError, ValueError) as error:
        print(f"【失败】{error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
