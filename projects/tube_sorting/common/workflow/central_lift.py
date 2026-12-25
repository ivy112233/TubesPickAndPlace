"""Single-axis slip detection and bounded, opt-in feedback during the loaded lift."""

from math import expm1, isfinite
from statistics import median
from time import monotonic

from ..recording.central_pick import (BASELINE_SAMPLES, CONTACT_INTERVAL_S, CONTACT_MIN_N,
                                      CONTACT_SAMPLES, EFFORT_BAND_N, WIDTH_BAND_M)
from .central_auto import check_station, check_width
from .errors import GripPause

# Median of the six visually confirmed post-lift |force| medians: 0.2085 N.
# All force values here refer to the SDK signal, not a calibrated fingertip load.
REFERENCE_N = .210
EARLY_M = .020
NARROW_M = .00014  # Two observed encoder increments.
MAX_TRIM_M = .00014
# Keep gain, response time and slew limits independent of the sampling interval.
GAIN_M_PER_N = .00150  # 1 / K
CLOSE_TAU_S = .030     # B / K
CLOSE_RATE_M_S = .0021
RECOVERY_TAU_S = .050
RECOVERY_RATE_M_S = .0014
MAX_STEP_M = .00007  # Preserve the old single-command bound even on slow frames.


def validate_lift_profile(profile: dict) -> None:
    nominal = profile.get("grip_width_m")
    supported = nominal == .0053 or (nominal == .0051 and profile.get("clearance_basis") == "fixed_batch")
    if (not profile.get("rack_batch") or not supported
            or profile.get("reference_grip_width_m") != .0053 or profile.get("grip_force_n") != 1.5):
        raise ValueError("导纳补偿要求 5.3 mm 悬停参考、1.5 N，5.1 mm 目标仅限固定净空五组")


def _force(row):
    value = row["force_n"]
    if value is None or not isfinite(value) or not row["fresh"]:
        raise ValueError("抬升夹持反馈失效，禁止补夹")
    return abs(value)


class LiftControl:
    """Use consecutive independent observations. Never infer contact from a command."""

    def __init__(self, samples, profile, summary):
        self.profile = profile
        self.enabled = profile.get("lift_admittance") is True
        if self.enabled:
            validate_lift_profile(profile)
        check_station(samples, "after_close", profile)
        close = samples[-CONTACT_SAMPLES:]
        baseline = [r for r in samples if r["phase"] == "after_descent"][-BASELINE_SAMPLES:]
        if len(baseline) != BASELINE_SAMPLES:
            raise ValueError("缺少抬升前的空爪基线")
        self.background = median(map(_force, baseline))
        self.f0 = median(map(_force, close))
        self.w0 = median(r["width_m"] for r in close)
        self.z0 = median(r["flange_pose"][2] for r in close)
        force_mode = "grip_min_width_m" in profile
        self.target = profile["grip_force_n"] if force_mode else min(REFERENCE_N, self.f0)
        self.floor = max(CONTACT_MIN_N, self.background + EFFORT_BAND_N)
        if self.enabled and (self.f0 <= self.floor or any(r["force_n"] >= 0 for r in close)):
            raise ValueError("闭爪反馈与空爪基线或方向不符，不启动导纳抬升")
        self.nominal = profile["grip_width_m"]
        # A smaller command must not lower the measured contact threshold.
        self.contact_width = max(self.nominal, profile.get("reference_grip_width_m", self.nominal)) + WIDTH_BAND_M
        self.last = None
        self.previous_step = None
        self.low = self.risk = 0
        self.early_slip_seen = self.active = self.inhibited = False
        self.trim = 0.
        self.summary = summary
        summary.update(mode="admittance" if self.enabled else "monitor", initial_width_m=self.w0,
                       baseline_n=self.background, initial_abs_force_n=self.f0, reference_n=self.target,
                       nominal_m=self.nominal, min_adjust_force_n=self.floor, samples=0,
                       min_contact_width_m=self.contact_width, commands=[], state="ready")
        if force_mode:
            summary.update(mode="force_feedback", command_log="grip_control.commands")
        else:
            summary.update(gain_m_per_n=GAIN_M_PER_N, close_tau_s=CLOSE_TAU_S, close_rate_m_s=CLOSE_RATE_M_S,
                           recovery_tau_s=RECOVERY_TAU_S, recovery_rate_m_s=RECOVERY_RATE_M_S,
                           max_step_m=MAX_STEP_M, max_trim_m=MAX_TRIM_M)

    def step(self, row):
        now, width = row["captured_at"], row["width_m"]
        z = row["flange_pose"][2] - self.z0
        if not all(map(isfinite, (now, width, z))) or row["phase"] != "lift":
            raise ValueError("抬升反馈数据异常")
        force = _force(row)
        check_width(row, self.profile)
        dt = CONTACT_INTERVAL_S if self.last is None else now - self.last
        if not 0 < dt <= 2 * CONTACT_INTERVAL_S:
            raise ValueError("抬升反馈中断或时间戳异常，停止调节")
        self.last = now
        self.summary["samples"] += 1
        lead = self.previous_step
        self.previous_step = None
        if self.summary["samples"] > 1:
            self.summary["max_interval_s"] = max(dt, self.summary.get("max_interval_s", 0.))
        point = dict(captured_at=now, rise_m=z, width_m=width, abs_force_n=force)
        self.summary["latest"] = point

        # Never squeeze through a weak signal. A single dip is not proof of loss.
        if force < CONTACT_MIN_N:
            self.inhibited = True
            self.risk = 0
            self.low += 1
            self.summary["state"] = "weak_contact"
            if self.low >= 2:
                self.summary["state"] = "contact_lost"
                raise ValueError("抬升连续两帧夹持力不足，停止抬升，禁止继续收紧")
            return None
        self.low = 0
        if self.summary["state"] == "weak_contact":
            self.summary["state"] = "monitor_only_after_dip"
        # Do not mistake commanded narrowing for further slip.
        narrowing = self.w0 - width - self.trim
        suspect = z > 0 and narrowing >= NARROW_M - 1e-12 and force <= .70 * self.f0
        self.risk = self.risk + 1 if suspect else 0
        # A rapid two-step fall need not spend a third sample below the threshold.
        # Both steps must be independent of prior jaw commands and above the noise floor.
        fast = False
        if (not self.active and not self.inhibited and self.trim == 0 and 0 < z <= EARLY_M
                and row["force_n"] < -self.floor and width > self.contact_width):
            if (suspect and lead is not None and force < self.target
                    and z >= lead["rise_m"] and lead["width_m"] - width >= NARROW_M / 2 - 1e-12
                    and lead["abs_force_n"] - force >= EFFORT_BAND_N):
                fast = True
            if not fast and narrowing >= NARROW_M / 2 - 1e-12 and force <= .85 * self.f0:
                self.previous_step = point
        if self.risk == 2 or fast:
            event = dict(point, trigger="rapid_drop" if fast else "sustained")
            if fast:
                event["lead"] = lead
            self.summary.setdefault("first_slip", event)
            self.summary["state"] = "slip"
            if z <= EARLY_M:
                self.summary.setdefault("early_slip", event)
                self.early_slip_seen = self.active = True
        if not self.enabled or not self.early_slip_seen or self.inhibited:
            return None
        if not 0 < z <= EARLY_M:
            self.inhibited = True
            self.summary["state"] = "window_closed"
            return None
        if (force <= self.floor or width <= self.contact_width
                or row["force_n"] >= 0):
            self.inhibited = True
            self.summary["state"] = "contact_uncertain"
            raise ValueError("滑移后接触余量不足，停止抬升，不再补夹")

        # Keep contact protection armed even after returning to nominal.
        if not self.active:
            return None

        # Exact first-order response for constant force during one sample.
        # B*x' + K*x = Fref - |F|, x positive when closing.
        # Zero trim is the original command, never open beyond it.
        h = min(dt, CONTACT_INTERVAL_S)
        equilibrium = (self.target - force) * GAIN_M_PER_N
        closing = equilibrium > self.trim
        tau = CLOSE_TAU_S if closing else RECOVERY_TAU_S
        rate = CLOSE_RATE_M_S if closing else RECOVERY_RATE_M_S
        fraction = -expm1(-h / tau)
        goal = self.trim + fraction * (equilibrium - self.trim)
        delta = min(MAX_STEP_M, rate * h)
        goal = min(MAX_TRIM_M, self.trim + delta, max(0., self.trim - delta, goal))
        command = round(self.nominal - goal, 6)
        if command == self.nominal and force >= self.target:
            # No residual correction. Require fresh evidence for a new episode.
            self.active = False
            self.risk = 0
            self.summary["state"] = "recovered"
        if command == round(self.nominal - self.trim, 6):
            return None
        self.trim = round(self.nominal - command, 6)
        if self.active:
            self.summary["state"] = "adjusting"
        return command


class LiftMonitor:
    """Runs inline on the MoveL owner. Errors use its existing hold path."""

    sample_between_polls = True

    @property
    def fast_lift_sampling(self) -> bool:
        return self.control.summary.get("latest", {}).get("rise_m", 0.) <= EARLY_M

    def __init__(self, evidence, profile, report, grip=None):
        self.evidence = evidence
        summary = report["lift_control"] = {}
        self.control = LiftControl(evidence.samples, profile, summary)
        self.grip = grip
        if (grip is not None) != ("grip_min_width_m" in profile):
            raise ValueError("力控设置与抬升模式不一致")
        if grip:
            self.start_command = grip.command
        if evidence.target_m != self.control.nominal:
            raise ValueError("闭爪指令与抬升参数不一致")

    def execute(self, transport, plan: dict, speed: int) -> None:
        """Only a deliberate grip pause with a successful hold can be resumed."""
        from .central_hover import _linear_plan
        from .types import finite_vector

        try:
            transport.execute_prepared(plan, speed, progress_callback=self)
            return
        except GripPause:
            # Both driver polling paths issue the hold before propagating GripPause.
            # Any fault or failed hold raises a different exception and escapes.
            pass
        ctl = self.control
        trigger = self.evidence.samples[-1]
        recovery = ctl.summary["recovery"] = dict(status="holding", trigger=ctl.summary["latest"],
                                                  initial_command_m=self.grip.command)
        devices = self.evidence.devices
        arm = transport.config["arm"]
        goal = finite_vector(plan["tcp_path"][-1], 6, "lift endpoint")
        if plan.get("motion") != "movel" or not plan.get("keep_vertical"):
            raise ValueError("暂停补夹仅适用于竖直抬升")
        print("抬升夹持力下降，已请求原位保持，正在复核接触并调节夹爪。", flush=True)
        self.grip.recover_at_hold(trigger, arm["motion_stable_delta_m"])
        current = devices.verify_pose(trigger["flange_pose"])
        start = current.tcp_pose
        if (not ctl.z0 <= start[2] < goal[2]
                or sum((a-b)**2 for a, b in zip(start[:2], goal[:2])) > arm["motion_position_tolerance_m"]**2):
            raise ValueError("暂停后机械臂偏离竖直抬升路径")
        # Keep the actual held XY. Never introduce a lateral correction in the rack.
        goal[:2] = start[:2]
        remainder = _linear_plan(transport, start, current.joint_rad, goal, keep_vertical=True)
        devices.verify_pose(start)
        devices.check()
        self.evidence.record("force_lift")
        self.grip.verify_recovery()
        ctl.last = ctl.previous_step = None
        ctl.risk = 0
        ctl.summary["state"] = "recovered"
        recovery.update(status="resuming", command_m=self.grip.command, resume_z_m=float(start[2]))
        print("夹持已恢复，继续竖直抬升。", flush=True)
        transport.execute_prepared(remainder, speed, progress_callback=self)
        recovery["status"] = "lift_complete"

    def __call__(self):
        self.evidence.record("lift")
        row = self.evidence.samples[-1]
        ctl = self.control
        if self.grip:
            # Subtract only the commanded change since lift-off from suspected slip.
            ctl.trim = self.start_command - self.grip.command
            ctl.step(row)
            if ctl.summary["state"] == "slip":
                self.grip.check_margin(row)
                if (row["width_m"] <= ctl.contact_width or "recovery" in ctl.summary
                        or -row["force_n"] >= ctl.target):
                    raise ValueError("抬升检测到夹持力下降且开度异常收窄，停止调节并保持")
                raise GripPause("抬升疑似滑移，先保持再复核接触")
            self.grip.observe(row)
            return
        previous = ctl.nominal - ctl.trim
        command = ctl.step(row)
        if command is not None:
            item = dict(ctl.summary["latest"], target_m=command, sent=False)
            ctl.summary["commands"].append(item)
            self.evidence.devices.arm.adjust_lift_grip(
                command, ctl.profile["grip_force_n"], row, previous, ctl.floor, ctl.target, ctl.nominal)
            item["sent"] = True
            item["sample_to_return_s"] = monotonic() - row["captured_at"]
