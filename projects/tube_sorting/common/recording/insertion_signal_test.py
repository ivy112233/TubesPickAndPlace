"""Independent experimental channels for human-labelled insertion collection."""
import math
from pathlib import Path

from .insertion_signal_features import CumulativeShift, TrendFeatures
from .storage import atomic_json

SETTINGS = {
    "version": 2, "smooth_s": .160, "trend_s": .800,
    "j2_slope_threshold_a_s": .5483048642983211,
    "block_s": .160, "warmup_s": .800, "allowance": .5,
    "gripper_threshold": 5., "gripper_scale_floor_n": .001,
    "decision": "gripper OR J2 first crossing; no weighting or hold timer",
    "threshold_provenance": "J2: primary 20261118 normal/blocked peak-gap midpoint; gripper: previous cumulative replay k=.5,h=5",
    "reference": "same-descent past samples only; no stationary baseline or normal reference curve",
}
SIGNAL_TEST_FIELDS = [
    "signal_test_state", "signal_test_t_s", "signal_test_j2_ready", "signal_test_gripper_ready",
    "signal_test_j2_mean_a", "signal_test_j2_slope_a_s", "signal_test_j2_score",
    "signal_test_gripper_mean_n", "signal_test_gripper_previous_mean_n",
    "signal_test_gripper_scale_n", "signal_test_gripper_deviation",
    "signal_test_gripper_cumulative", "signal_test_gripper_score",
    "signal_test_j2_exceeded", "signal_test_gripper_exceeded",
    "signal_test_j2_latched", "signal_test_gripper_latched",
]


class InsertionSignalTest:
    """Record both channels; either can request a stop in stop mode."""

    def __init__(self, mode: str):
        if mode not in ("record", "stop"):
            raise ValueError("signal test mode must be record or stop")
        self.mode = mode
        self.trend, self.shift = TrendFeatures(), CumulativeShift()
        self.stamps = self.last_t = None
        self.first_alerts = {}
        self.accepted_samples = self.gap_resets = 0
        self.ready_counts = {"j2": 0, "gripper": 0}
        self.values = dict.fromkeys(SIGNAL_TEST_FIELDS, None)
        self.values.update(signal_test_state="waiting_for_descent", signal_test_j2_ready=0,
                           signal_test_gripper_ready=0, signal_test_j2_exceeded=0,
                           signal_test_gripper_exceeded=0, signal_test_j2_latched=0,
                           signal_test_gripper_latched=0)

    @property
    def should_stop(self) -> bool:
        return self.mode == "stop" and bool(self.first_alerts)

    @property
    def first_trigger_sources(self) -> list[str]:
        """Return the earliest source(s), preserving same-sample ties."""
        if not self.first_alerts:
            return []
        first_t = min(alert["t_s"] for alert in self.first_alerts.values())
        return [name for name, alert in self.first_alerts.items() if alert["t_s"] == first_t]

    def process(self, row: dict, t_s: float | None, emit) -> dict:
        if row["phase"] != "descending" or t_s is None or t_s < 0:
            self.values["signal_test_state"] = "inactive"
            return self.values.copy()
        keys = ("joint2_source_unix_s", "joint3_source_unix_s", "gripper_source_unix_s")
        stamps = tuple(float(row[k]) for k in keys)
        channels = [float(row[k]) for k in ("joint2_current_a", "joint3_current_a", "gripper_force_n")]
        if not all(math.isfinite(v) for v in (*stamps, *channels, t_s)):
            raise RuntimeError("测试检测输入含非有限值")
        if self.stamps is not None:
            if any(a < b for a, b in zip(stamps, self.stamps)):
                raise RuntimeError("测试检测反馈时间戳倒退")
            if any(a == b for a, b in zip(stamps, self.stamps)):
                self.values["signal_test_state"] = "waiting_for_fresh_feedback"
                return self.values.copy()
        if self.last_t is not None and t_s <= self.last_t:
            raise RuntimeError("测试检测采样时间未递增")
        if self.last_t is not None and t_s-self.last_t > SETTINGS["block_s"]:
            # Do not interpolate missing feedback or treat it as zero evidence.
            self.trend, self.shift = TrendFeatures(), CumulativeShift()
            self.gap_resets += 1
            for key in SIGNAL_TEST_FIELDS:
                if key not in ("signal_test_j2_latched", "signal_test_gripper_latched"):
                    self.values[key] = None
            self.values.update(signal_test_j2_ready=0, signal_test_gripper_ready=0,
                               signal_test_j2_exceeded=0, signal_test_gripper_exceeded=0)
            emit("signal_test_gap_reset", {"t_s": t_s, "gap_s": t_s-self.last_t})
        self.stamps, self.last_t = stamps, t_s
        self.accepted_samples += 1
        trend = self.trend.update(t_s, channels[0])
        block = self.shift.update(t_s, channels)
        self.values.update(signal_test_t_s=t_s, signal_test_j2_ready=int(trend["ready"]),
                           signal_test_j2_mean_a=trend["mean_a"])
        if trend["ready"]:
            beta = trend["slope_a_s"]
            self.values.update(signal_test_j2_slope_a_s=beta,
                               signal_test_j2_score=max(0., beta)/SETTINGS["j2_slope_threshold_a_s"],
                               signal_test_j2_exceeded=int(beta > SETTINGS["j2_slope_threshold_a_s"]))
            self.ready_counts["j2"] += 1
        if block is not None:
            self.values["signal_test_gripper_ready"] = int(block["ready"])
            self.values["signal_test_gripper_mean_n"] = block["mean_2"]
            if block["ready"]:
                self.ready_counts["gripper"] += 1
                self.values.update(signal_test_gripper_previous_mean_n=block["previous_mean_2"],
                                   signal_test_gripper_scale_n=block["scale_2"],
                                   signal_test_gripper_deviation=block["deviation_2"],
                                   signal_test_gripper_cumulative=block["gripper_down"],
                                   signal_test_gripper_score=block["gripper_down"]/SETTINGS["gripper_threshold"],
                                   signal_test_gripper_exceeded=int(block["gripper_down"] > SETTINGS["gripper_threshold"]))
        for name in ("j2", "gripper"):
            if self.values[f"signal_test_{name}_exceeded"] and name not in self.first_alerts:
                alert = {"t_s": t_s, "host_unix_s": row["host_unix_s"],
                         "flange_z_m": row["flange_z_m"], "score": self.values[f"signal_test_{name}_score"]}
                self.first_alerts[name] = alert
                self.values[f"signal_test_{name}_latched"] = 1
                emit("signal_test_"+name+"_first_alert", alert)
                print(f"测试检测：{name}首次触发，下降后{t_s:.3f}s，归一化分数={alert['score']:.3f}。"
                      + ("请求停止保持。" if self.mode == "stop" else "仅记录。"), flush=True)
        self.values["signal_test_state"] = "monitoring" if self.values["signal_test_j2_ready"] and self.values["signal_test_gripper_ready"] else "warming_up"
        return self.values.copy()

    def finish(self, output: Path, report: dict) -> None:
        summary = dict(mode=self.mode, settings=SETTINGS.copy(), first_alerts=self.first_alerts,
                       stop_sources=report.get("signal_test_stop_sources", []),
                       first_trigger_sources=self.first_trigger_sources,
                       accepted_samples=self.accepted_samples, ready_counts=self.ready_counts,
                       ready_at_end={channel: bool(self.values[f"signal_test_{channel}_ready"])
                                     for channel in self.ready_counts},
                       gap_resets=self.gap_resets, record_end_reason=report.get("record_end_reason"),
                       completed_descent=report.get("record_end_reason") == "goal_reached",
                       motion_action="stop_and_hold" if report.get("record_end_reason") == "signal_test_detected" else "none",
                       meaning="experimental alerts are not physical obstruction labels")
        report["insertion_signal_test"] = summary
        atomic_json(Path(output) / "signal_test_detection.json", summary)
