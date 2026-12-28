"""Signed SDK force feedback during a central pick. Never move the arm here."""

from math import dist, isfinite
from statistics import median
import time

from ..recording.central_pick import (BASELINE_SAMPLES, CONTACT_INTERVAL_S, CONTACT_MIN_N,
                                      CONTACT_SAMPLES, EFFORT_BAND_N, WIDTH_BAND_M)
from tube_sorting.common.kinematics.kinematics import rotation_error_rad
from . import v63_jaw
from .central_auto import OPEN_WIDTH_M, check_width
from .central_lift import GAIN_M_PER_N, MAX_STEP_M, MAX_TRIM_M, NARROW_M

TARGET_N = .300
MIN_WIDTH_M = .0045
# Same settling time and timeout as PiperAdapter.move_gripper(grasp=True).
SETTLE_S = .15
TIMEOUT_S = 10.


class WeakContactError(ValueError):
    """Valid feedback in the closing direction, at or below the contact floor."""


def force_settings(options: dict) -> dict:
    width = options["loaded_grip_width_m"]
    if (width not in (.0051, .0053, .0055) or options["loaded_grip_force_n"] != TARGET_N
            or options["loaded_grip_min_width_m"] != MIN_WIDTH_M):
        raise ValueError("中央码抓取要求 0.3 N、最小 4.5 mm，初始开度 5.1、5.3 或 5.5 mm")
    return dict(grip_force_n=TARGET_N, grip_min_width_m=MIN_WIDTH_M, grip_width_m=width)


def _effort(row: dict) -> float:
    value = row["force_n"]
    if not row["fresh"]:
        raise ValueError(f"{row['phase']} 末端或夹爪反馈时间戳重复，停止抓取")
    if value is None or not isfinite(value) or not isfinite(row["width_m"]):
        raise ValueError(f"{row['phase']} 夹持力或开度反馈无效，停止抓取")
    # The archived closing direction is negative. Never tighten on reversed polarity.
    return -value


class ForceGrip:
    """One owner from initial contact to lift verification, no background commands."""

    allow_min_width_deficit = True
    allow_weak_tightening = False
    v63_trim_min_m = v63_jaw.MIN_M
    v63_initial_range_m = (v63_jaw.MIN_M, v63_jaw.MAX_M)

    def __init__(self, evidence, settings: dict, profile: dict | None, report: dict):
        self.evidence = evidence
        self.profile = profile
        self.command = evidence.target_m
        self.v63 = bool(profile and profile.get("v63"))
        self.median_contact = bool(profile and profile.get("median_contact"))
        self.minimum = self.v63_trim_min_m if self.v63 else MIN_WIDTH_M
        self.open_m = v63_jaw.OPEN_M if self.v63 else OPEN_WIDTH_M
        low, high = self.v63_initial_range_m
        initial_ok = (low <= self.command <= high and
                      self.command == profile["grip_width_m"] if self.v63 else
                      self.command in (.0051, .0053, .0055, .0058, .006))
        if (settings["grip_force_n"] != TARGET_N or settings["grip_min_width_m"] != self.minimum
                or not initial_ok
                or (profile and profile.get("lift_admittance"))):
            raise ValueError("夹持力、初始开度或调节模式不匹配")
        baseline = evidence.samples[-BASELINE_SAMPLES:]
        if len(baseline) != BASELINE_SAMPLES or any(r["phase"] != "after_descent" for r in baseline):
            raise ValueError("缺少闭爪前空爪基线")
        background = median(abs(_effort(r)) for r in baseline)
        self.floor = max(CONTACT_MIN_N, background + EFFORT_BAND_N)
        if self.floor >= TARGET_N:
            raise ValueError("空爪力基线过高，无法确认 0.3 N 接触")
        self.maximum = v63_jaw.MAX_M if self.v63 else max(.0055, self.command)
        self.ready_at = 0.
        self.window = []
        self.log = report["grip_control"] = dict(
            target_n=TARGET_N, contact_floor_n=self.floor,
            initial_width_m=self.command, min_width_m=self.minimum, max_width_m=self.maximum,
            gain_m_per_n=GAIN_M_PER_N, max_step_m=MAX_STEP_M, settle_s=SETTLE_S,
            window_samples=CONTACT_SAMPLES, sample_tolerance_n=EFFORT_BAND_N,
            commands=[], last_command_m=self.command)

    def _validated_effort(self, row: dict) -> float:
        """Check feedback and hard limits independently of the contact floor."""
        effort = _effort(row)
        if not self.minimum <= row["width_m"] < self.open_m:
            raise ValueError("抓管开度反馈越界，停止调节")
        if self.profile:
            check_width(row, self.profile)
        if effort < 0 or effort > 3.:
            reason = "方向异常" if effort < 0 else "超出量程"
            raise ValueError(f"{row['phase']} 夹持力{reason}，闭合方向反馈 {effort:.4f} N，"
                             "闭合方向有效量程为 0–3 N，停止")
        if self.command == self.minimum and row["width_m"] <= self.minimum + WIDTH_BAND_M:
            raise ValueError(f"抓管已到 {self.minimum*1000:g} mm 下限且反馈接近空夹，停止")
        return effort

    def _contact(self, row: dict) -> float:
        effort = self._validated_effort(row)
        if effort == 0 or (not self.median_contact and effort <= self.floor):
            raise WeakContactError(f"{row['phase']} 夹持力接触不足，闭合方向反馈 {effort:.4f} N，"
                                   f"要求 > {self.floor:.4f} N，停止调节")
        return effort

    def _check_median(self, phase: str, measured: float) -> None:
        if self.median_contact and measured <= self.floor:
            raise WeakContactError(f"{phase} 最近 {CONTACT_SAMPLES} 次夹持力中位数 {measured:.4f} N，"
                                   f"要求 > {self.floor:.4f} N，停止调节")

    def _review(self, phase: str, window: list[tuple[float, float]]) -> bool:
        """Check convergence after the contact test, retaining the upper force limit."""
        forces, widths = zip(*window)
        lower = median(forces) if self.median_contact else min(forces)
        in_band = (lower > self.floor and TARGET_N - lower <= EFFORT_BAND_N + 1e-12
                   and max(forces) - TARGET_N <= EFFORT_BAND_N + 1e-12)
        if self.command != self.minimum:
            return in_band
        # At the lower stop, accept a steady deficit only with independent contact
        # and opening above the empty-jaw band. Never accept overforce this way.
        stable = (max(forces) - lower <= EFFORT_BAND_N + 1e-12
                  and max(widths) - min(widths) <= WIDTH_BAND_M + 1e-12)
        passed = in_band or (self.allow_min_width_deficit and stable and max(forces) <= TARGET_N)
        self.log["min_width_review"] = dict(phase=phase, command_m=self.command, median_n=median(forces),
                                            width_m=median(widths), in_band=in_band, passed=passed)
        return passed

    def observe(self, row: dict, *, recovery_floor_m: float | None = None) -> bool:
        """One fresh observation. Never sleep or wait for the gripper inside MoveL."""
        now = row["captured_at"]
        if not isfinite(now):
            raise ValueError("夹持采样时间无效")
        regulate = self.allow_weak_tightening and self.v63 and row["phase"] == "force_close"
        effort = self._validated_effort(row) if regulate else self._contact(row)
        if regulate and effort == 0:
            self.window.clear()
            return False  # No closing signal. Wait within the existing deadline.
        if now < self.ready_at:
            return False
        self.window.append((effort, row["width_m"]))
        if len(self.window) < CONTACT_SAMPLES:
            return False
        window = self.window
        # During motion evaluate the last five samples on every tick. A write
        # invalidates the entire window, including its pre-command samples.
        self.window = window[1:] if row["phase"] == "lift" else []
        measured = median(f for f, _ in window)
        error = TARGET_N - measured
        self.log.update(phase=row["phase"], median_n=measured, feedback_width_m=row["width_m"])
        self._check_median(row["phase"], measured)
        if self._review(row["phase"], window):
            return True
        if self.median_contact and effort <= self.floor:
            return False  # Never issue a trim on a weak individual sample.
        if self.command == self.minimum and error > 0:
            return False  # Keep monitoring without sending another close command.
        if abs(error) <= EFFORT_BAND_N + 1e-12 or error * (TARGET_N - effort) <= 0:
            return False  # scattered samples or direction has changed
        delta = max(-MAX_STEP_M, min(MAX_STEP_M, GAIN_M_PER_N * error))
        width = round(min(self.maximum, max(self.minimum, self.command - delta)), 6)
        if recovery_floor_m is not None and width < recovery_floor_m - 1e-12:
            raise ValueError("暂停补夹达到调节限额，夹持力仍未恢复")
        if width == self.command:
            raise ValueError(f"抓管指令已到 {width * 1000:g} mm 上限，反馈 {measured:.3f} N 仍过高")
        tighten = regulate and width < self.command
        if not tighten and row["width_m"] <= max(self.command, width) + WIDTH_BAND_M:
            raise ValueError("夹指开度接近空夹，禁止继续调节")
        item = dict(phase=row["phase"], captured_at=now, median_n=measured,
                    width_m=row["width_m"], target_m=width, sent=False)
        self.log["commands"].append(item)
        adjust = self.evidence.devices.arm.adjust_pick_grip
        if regulate:
            adjust(width, self.command, row, self.floor, self.maximum, v63=True, r3i_close=True)
        elif self.v63:
            adjust(width, self.command, row, self.floor, self.maximum, v63=True)
        else:
            adjust(width, self.command, row, self.floor, self.maximum)
        item["sent"] = True
        self.window.clear()
        self.log["last_command_m"] = self.command = width
        self.ready_at = time.monotonic() + SETTLE_S
        return False

    def recover_at_hold(self, trigger: dict, stable_delta_m: float) -> None:
        """While the arm is held, require stationary feedback and sustained contact."""
        initial = self.command
        lower = initial - MAX_TRIM_M
        last = trigger["captured_at"]
        deadline = last + TIMEOUT_S
        self.window.clear()
        still = []
        while time.monotonic() < deadline:
            self.evidence.devices.check()
            time.sleep(CONTACT_INTERVAL_S)
            self.evidence.record("force_lift")
            row = self.evidence.samples[-1]
            if not 0 < row["captured_at"] - last <= 2 * CONTACT_INTERVAL_S:
                raise ValueError("暂停补夹反馈中断")
            last = row["captured_at"]
            self.check_margin(row)
            if trigger["width_m"] - row["width_m"] - (initial - self.command) >= NARROW_M - 1e-12:
                raise ValueError("暂停补夹期间开度继续异常收窄")
            pose = row["flange_pose"]
            if not all(map(isfinite, pose)) or len(pose) != 6:
                raise ValueError("暂停补夹位姿无效")
            if any(dist(pose[:3], p[:3]) > stable_delta_m
                   or rotation_error_rad(pose[3:], p[3:]) > .002 for p in still):
                if len(still) == CONTACT_SAMPLES:
                    raise ValueError("暂停补夹期间机械臂偏移")
                still.clear()
                self.window.clear()
            still.append(pose)
            still = still[-CONTACT_SAMPLES:]
            # The force window starts with the stationary window, never before it.
            if self.observe(row, recovery_floor_m=lower):
                self.verify_recovery()
                return
        raise ValueError("暂停补夹超时，保持夹持")

    def check_margin(self, row: dict) -> None:
        self._contact(row)
        if row["width_m"] <= self.command + WIDTH_BAND_M:
            raise ValueError("暂停补夹接触余量不足")

    def verify_recovery(self) -> None:
        """Recovery always requires the target band, even at the command limit."""
        rows = self.evidence.samples[-CONTACT_SAMPLES:]
        for row in rows:
            self.check_margin(row)
        if (len(rows) != CONTACT_SAMPLES
                or any(r["phase"] != "force_lift" or abs(-r["force_n"] - TARGET_N) > EFFORT_BAND_N + 1e-12
                       for r in rows)
                or max(r["width_m"] for r in rows) - min(r["width_m"] for r in rows) > WIDTH_BAND_M):
            raise ValueError("暂停补夹未确认稳定持管")

    def settle(self, phase: str, *, deadline: float | None = None) -> None:
        """Use a fresh window at rest even if the lift ended mid-adjustment."""
        self.window.clear()
        if deadline is None:
            deadline = time.monotonic() + TIMEOUT_S
        while time.monotonic() < deadline:
            self.evidence.devices.check()
            time.sleep(CONTACT_INTERVAL_S)
            if time.monotonic() >= deadline:
                break
            self.evidence.record(phase)
            if self.observe(self.evidence.samples[-1]):
                return
        raise ValueError(f"{phase} 夹持反馈未稳定，停止")

    def settle_close(self, target) -> None:
        """Do not lift until a separate checkpoint confirms the settled grip."""
        deadline = time.monotonic() + TIMEOUT_S
        attempts = self.log["close_checks"] = []
        while time.monotonic() < deadline:
            self.settle("force_close", deadline=deadline)
            self.evidence.checkpoint("after_close", target)
            passed = self._check_window("after_close")
            attempts.append(self.log["after_close"])
            if passed:
                return
            # Only a valid, still-loaded window outside the force band gets here.
            # Regulate on new samples at rest, never on the rejected checkpoint.
            for row in self.evidence.samples[-CONTACT_SAMPLES:]:
                self.check_margin(row)
            self.evidence.archive_close_check(len(attempts))
            print("闭爪复核时夹持力未稳定，保持当前位置继续调节。", flush=True)
        raise ValueError("闭爪复核超时，不抬升")

    def _contact_window(self, phase: str) -> list[tuple[float, float]]:
        rows = self.evidence.samples[-CONTACT_SAMPLES:]
        if len(rows) != CONTACT_SAMPLES or any(r["phase"] != phase for r in rows):
            raise ValueError(f"{phase} 缺少独立夹持反馈")
        window = [(self._contact(r), r["width_m"]) for r in rows]
        self._check_median(phase, median(f for f, _ in window))
        return window

    def _check_window(self, phase: str) -> bool:
        window = self._contact_window(phase)
        forces, widths = zip(*window)
        self.log[phase] = dict(median_n=median(forces), width_m=median(widths),
                               command_m=self.command, passed=self._review(phase, window))
        return self.log[phase]["passed"]

    def record_hold(self, phase: str) -> None:
        """After regulation, monitor contact without requiring a second convergence."""
        window = self._contact_window(phase)
        forces, widths = zip(*window)
        self.log[phase] = dict(median_n=median(forces), width_m=median(widths),
                               command_m=self.command, min_n=min(forces), max_n=max(forces),
                               mode="contact_monitor", passed=False)
        if max(forces) > TARGET_N + EFFORT_BAND_N + 1e-12:
            raise ValueError(f"{phase} 夹持力过高，停止")
        if self.command == self.minimum and not self._review(phase, window):
            raise ValueError(f"{phase} 已到夹爪开度下限且接触稳定性复核失败，停止")
        self.log[phase]["passed"] = True

    def verify(self, phase: str) -> None:
        """Apply the same phase-specific rules when replaying recorded windows."""
        if phase in ("after_lift", "before_transfer"):
            self.record_hold(phase)
        elif not self._check_window(phase):
            raise ValueError(f"{phase} 闭爪复核未通过")

    def lift(self) -> None:
        self.evidence.record("lift")
        self.observe(self.evidence.samples[-1])
