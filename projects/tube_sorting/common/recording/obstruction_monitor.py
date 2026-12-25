"""Experimental, own-run J3 change monitor; annotations never command motion."""

from collections import deque
import json
import math
from pathlib import Path

import numpy as np

MONITOR_FIELDS = ["obstruction_monitor_state", "j3_window_threshold_nm",
                  "j3_fast_slow_threshold_nm", "obstruction_candidate", "obstruction_suspected",
                  "obstruction_actual_descending", "obstruction_z_speed_mm_s"]
DEFAULT_CONFIG = {"calibration_high_mm": 240., "calibration_low_mm": 220.,
                  "mad_scale": 3., "hold_ms": 80.,
                  "window_threshold_nm": None, "fast_slow_threshold_nm": None,
                  "motion_window_ms": 40., "motion_min_drop_mm": .05}
KEYS = (("window", "j3_window_mean_diff_nm", "j3_window_ready"),
        ("fast_slow", "j3_fast_slow_diff_nm", "j3_fast_slow_ready"))


def add_arguments(parser, *, simulation=True):
    """Add monitor options only to the independent obstruction-test entry point."""
    parser.add_argument("--calibration-high-mm", type=float, default=240.)
    parser.add_argument("--calibration-low-mm", type=float, default=220.)
    parser.add_argument("--threshold-mad-scale", type=float, default=3.)
    parser.add_argument("--detection-hold-ms", type=float, default=80.)
    parser.add_argument("--window-threshold-nm", type=float)
    parser.add_argument("--fast-slow-threshold-nm", type=float)
    parser.add_argument("--motion-window-ms", type=float, default=40.)
    parser.add_argument("--motion-min-drop-mm", type=float, default=.05)
    if simulation:
        parser.add_argument("--simulate-obstruction", action="store_true",
                            help="仅模拟模式：注入J3力矩变化，验证在线提示链路")
    else:
        parser.set_defaults(simulate_obstruction=False)


def config_from_args(args):
    """Validate the detector before any hardware connection."""
    config = {"calibration_high_mm": args.calibration_high_mm,
              "calibration_low_mm": args.calibration_low_mm,
              "mad_scale": args.threshold_mad_scale, "hold_ms": args.detection_hold_ms,
              "window_threshold_nm": args.window_threshold_nm,
              "fast_slow_threshold_nm": args.fast_slow_threshold_nm,
              "motion_window_ms": args.motion_window_ms,
              "motion_min_drop_mm": args.motion_min_drop_mm}
    values = [float(v) for v in config.values() if v is not None]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("检测参数必须为有限数值")
    if not 201 < config["calibration_low_mm"] < config["calibration_high_mm"] < 250:
        raise ValueError("校准高度须满足201 < low < high < 250 mm")
    if config["hold_ms"] <= 0 or config["mad_scale"] <= 0:
        raise ValueError("持续时间及MAD系数必须为正")
    if config["motion_window_ms"] <= 0 or config["motion_min_drop_mm"] <= 0:
        raise ValueError("实际Z运动窗口和最小下降量必须为正")
    if any(config[key] is not None and config[key] <= 0
           for key in ("window_threshold_nm", "fast_slow_threshold_nm")):
        raise ValueError("手动阈值须为正数")
    return config


class ZDescentGate:
    """Estimate signed downward speed from recent fresh TCP position feedback."""

    def __init__(self, window_s=.04, min_drop_mm=.05):
        self.window_s, self.min_drop_mm = window_s, min_drop_mm
        self.reset()

    def reset(self):
        self.history = deque()
        self.started = None

    def update(self, stamp, z_m, motor_stamp):
        """Require measured progress; missing/stale/reversed TCP data pause detection."""
        if stamp is None or not all(math.isfinite(float(v)) for v in (stamp, z_m, motor_stamp)):
            self.reset()
            return False, math.nan, False
        stamp, z = float(stamp), float(z_m)*1000
        if self.history and (stamp < self.history[-1][0]
                             or stamp-self.history[-1][0] > .25):
            self.reset()
        if self.started is None:
            self.started = stamp
        if not self.history or stamp > self.history[-1][0]:
            self.history.append((stamp, z))
        if float(motor_stamp)-stamp > self.window_s or stamp-self.started < self.window_s-1e-6:
            return False, math.nan, False
        cutoff = stamp-self.window_s
        while len(self.history)>1 and self.history[1][0] <= cutoff:
            self.history.popleft()
        if len(self.history)<2:
            return False, math.nan, False
        a, b = self.history[0], self.history[1]
        at_cutoff = a[1]+(b[1]-a[1])*(cutoff-a[0])/(b[0]-a[0])
        drop = at_cutoff-z
        return drop > self.min_drop_mm, drop/self.window_s, True


class ObstructionMonitor:
    """Freeze thresholds from this descent's higher section and latch first alert."""

    def __init__(self, config=None, *, announce=True):
        self.announce = announce
        self.config = dict(DEFAULT_CONFIG)
        if config is not None:
            self.config.update(config)
        self.motion_gate = ZDescentGate(self.config["motion_window_ms"]/1000,
                                        self.config["motion_min_drop_mm"])
        self.samples = {name: [] for name, _, _ in KEYS}
        self.moving_torques = []
        self.thresholds = {name: self.config[f"{name}_threshold_nm"] for name, _, _ in KEYS}
        self.since = {name: None for name, _, _ in KEYS}
        self.last_stamp = None
        self.frozen = False
        self.first_alert = None
        self.active_frames = 0
        self.calibration_mode = "own_descent_height_section"
        self.values = dict(zip(MONITOR_FIELDS, ["waiting", math.nan, math.nan, 0, 0, 0, math.nan]))

    def freeze_calibration(self, emit=None, z_m=None):
        """Freeze upper-section features, including at a stopped approach endpoint."""
        if self.frozen:
            return
        self.frozen = True
        for name, _, _ in KEYS:
            if self.thresholds[name] is None and len(self.samples[name]) >= 3:
                x = np.asarray(self.samples[name])
                med = np.median(x)
                self.thresholds[name] = max(1e-12, float(
                    med+self.config["mad_scale"]*1.4826*np.median(abs(x-med))))
        detail = {"thresholds_nm": self.thresholds.copy(),
                  "samples": {k: len(v) for k, v in self.samples.items()}, "flange_z_m": z_m}
        if emit:
            emit("obstruction_thresholds_frozen", detail)
        print(f"遮挡检测校准完成：{detail}", flush=True)

    def use_frozen_thresholds(self, thresholds):
        """Reuse this attempt's measured approach thresholds for a short trial."""
        values = {name: float(thresholds[name]) for name, _, _ in KEYS}
        if not all(math.isfinite(v) and v > 0 for v in values.values()):
            raise ValueError("Short descent requires finite positive approach thresholds")
        self.thresholds = values
        self.frozen = True
        self.calibration_mode = "same_attempt_approach_calibration"
        for name, value in values.items():
            self.values[f"j3_{name}_threshold_nm"] = value

    def process(self, row, emit=None):
        """Consume one telemetry row; emit at most one alert, without motion calls."""
        if row.get("phase") != "descending":
            self.motion_gate.reset()
            self.values.update(obstruction_actual_descending=0, obstruction_z_speed_mm_s=math.nan)
            self.since = dict.fromkeys(self.since)
            self.values["obstruction_monitor_state"] = (
                "suspected" if self.first_alert else "waiting")
            self.values["obstruction_candidate"] = 0
            return self.values.copy()
        moving, speed, motion_ready = self.motion_gate.update(
            row.get("tcp_source_unix_s"), row["flange_z_m"], row["joint3_source_unix_s"])
        self.values.update(obstruction_actual_descending=int(moving),
                           obstruction_z_speed_mm_s=speed)
        # A candidate started during measured descent may finish its confirmation
        # while fresh feedback shows a stall. Reuse the existing motion threshold
        # in the reverse direction to distinguish an ascent from small rebounds.
        upward_speed_limit = (self.config["motion_min_drop_mm"]
                              / (self.config["motion_window_ms"]/1000))
        continuing_during_pause = (
            self.frozen and any(value is not None for value in self.since.values())
            and motion_ready and math.isfinite(speed) and speed >= -upward_speed_limit
        )
        if not moving and not continuing_during_pause:
            self.since = dict.fromkeys(self.since)
            self.values.update(obstruction_candidate=0,
                               obstruction_monitor_state="paused_not_descending" if motion_ready
                               else "motion_warmup")
            return self.values.copy()
        stamp = float(row["joint3_source_unix_s"])
        if self.last_stamp is not None:
            if stamp < self.last_stamp:
                self.since = dict.fromkeys(self.since)
                self.values.update(obstruction_candidate=0,
                                   obstruction_monitor_state="feedback_time_regressed")
                return self.values.copy()
            if stamp == self.last_stamp:
                return self.values.copy()
            if stamp-self.last_stamp > .25:
                self.since = dict.fromkeys(self.since)
        self.last_stamp = stamp
        z = float(row["flange_z_m"])*1000
        if not self.frozen and z > self.config["calibration_low_mm"]:
            self.values["obstruction_monitor_state"] = "calibrating"
            if z <= self.config["calibration_high_mm"]:
                torque = float(row.get("joint3_torque_nm", math.nan))
                if moving and math.isfinite(torque):
                    self.moving_torques.append(torque)
                for name, value, ready in KEYS:
                    if int(row.get(ready, 0)) and math.isfinite(float(row[value])):
                        self.samples[name].append(float(row[value]))
            return self.values.copy()
        if not self.frozen:
            self.freeze_calibration(emit, z/1000)
        for name, _, _ in KEYS:
            self.values[f"j3_{name}_threshold_nm"] = (
                math.nan if self.thresholds[name] is None else self.thresholds[name])
        if any(value is None for value in self.thresholds.values()):
            self.values["obstruction_monitor_state"] = "insufficient_calibration"
            return self.values.copy()
        ready = all(int(row.get(flag, 0)) for _, _, flag in KEYS)
        if not ready:
            self.since = dict.fromkeys(self.since)
            self.values["obstruction_monitor_state"] = "warming_up"
            self.values["obstruction_candidate"] = 0
            return self.values.copy()
        self.active_frames += 1
        candidates, confirmed = [], []
        for name, field, _ in KEYS:
            above = math.isfinite(float(row[field])) and float(row[field]) > self.thresholds[name]
            if above:
                if self.since[name] is None:
                    # Stationary feedback alone cannot start a new candidate or
                    # transfer the other feature's persistence to this feature.
                    if not moving:
                        continue
                    self.since[name] = stamp
                candidates.append(name)
                if stamp-self.since[name] >= self.config["hold_ms"]/1000-1e-6:
                    confirmed.append(name)
            else:
                self.since[name] = None
        if confirmed and self.first_alert is None:
            self.first_alert = {"elapsed_s": float(row["elapsed_s"]),
                                "source_unix_s": stamp, "flange_z_m": z/1000,
                                "features": confirmed,
                                "values_nm": {name: float(row[field]) for name, field, _ in KEYS},
                                "thresholds_nm": self.thresholds.copy()}
            if emit:
                emit("suspected_obstruction", self.first_alert)
            if self.announce:
                print(f"疑似遮挡：Z={z:.3f}mm，触发={','.join(confirmed)}；已记录检测事件。", flush=True)
        state = ("suspected" if self.first_alert else "monitoring" if moving
                 else "confirming_during_pause" if candidates else "paused_not_descending")
        self.values.update(obstruction_monitor_state=state,
                           obstruction_candidate=int(bool(candidates)),
                           obstruction_suspected=int(self.first_alert is not None))
        return self.values.copy()

    def finish(self, output, report):
        """Persist decisions separately from human-provided contact/condition labels."""
        result = ("suspected_obstruction" if self.first_alert else "no_trigger" if self.active_frames
                  else "insufficient_calibration" if self.frozen and any(
                      v is None for v in self.thresholds.values()) else
                  "insufficient_monitoring" if self.frozen else "not_reached_monitoring_height")
        if (report.get("calibration_only") and report.get("record_end_reason") == "goal_reached"
                and self.first_alert is None):
            result = "calibration_ready" if all(v is not None for v in self.thresholds.values()) else "insufficient_calibration"
        summary = {"result": result, "first_alert": self.first_alert,
                   "thresholds_nm": self.thresholds, "config": self.config,
                   "calibration_mode": self.calibration_mode,
                   "calibration_sample_counts": {k: len(v) for k, v in self.samples.items()},
                   "monitoring_frames": self.active_frames,
                   "motion_action": "stop_and_hold" if report.get("automatic_stop_hold", {}).get("requested")
                   and report.get("record_end_reason") in (
                       "obstruction_detected", "monitor_unavailable", "descent_no_progress") else "none",
                   "record_end_reason": report.get("record_end_reason"),
                   "monitor_version": 3,
                   "meaning": "experimental signal-change alert; no_trigger does not confirm no obstruction"}
        summary["j3_moving_reference_nm"] = (float(np.mean(self.moving_torques))
                                              if len(self.moving_torques) >= 3 else None)
        summary["moving_reference_samples"] = len(self.moving_torques)
        report["obstruction_detection"] = summary
        (Path(output)/"obstruction_detection.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        print(f"本轮遮挡测试结果：{result}", flush=True)
        if result == "no_trigger":
            print("含义：未满足当前力矩变化及持续时间判据，不代表实物无遮挡。", flush=True)
