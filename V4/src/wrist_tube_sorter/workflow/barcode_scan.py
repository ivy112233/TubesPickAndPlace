"""Bounded loaded-wrist scanning and a session-scoped keyboard inbox."""

from datetime import datetime, timezone
from pathlib import Path
import threading
import time
import uuid

import numpy as np

from ..inventory.barcodes import BarcodeStore, validate_barcode
from ..recording.storage import atomic_json, dumps, json_value
from .errors import TaskError
from .types import finite_vector


class ScanInbox:
    """Accept one Enter-terminated code only for the current arrived tube."""

    def __init__(self):
        self.lock = threading.Lock()
        self.token = None
        self.pending = None

    def begin(self) -> str:
        with self.lock:
            self.token, self.pending = uuid.uuid4().hex, None
            return self.token

    def session(self) -> str | None:
        with self.lock:
            return self.token if self.pending is None else None

    def submit(self, token: str, barcode: str) -> None:
        barcode = validate_barcode(barcode)
        with self.lock:
            if self.token is None or token != self.token or self.pending is not None:
                raise ValueError("当前未等待扫码，或本管已收到编号")
            self.pending = {"barcode": barcode, "scanned_at_utc": datetime.now(timezone.utc).isoformat()}

    def peek(self, token: str) -> dict | None:
        with self.lock:
            return dict(self.pending) if self.token == token and self.pending is not None else None

    def end(self) -> None:
        with self.lock:
            self.token = self.pending = None


def duplicate_check_enabled(options: dict) -> bool:
    """Allow repeated tubes only when explicitly disabled for testing."""
    enabled = options.get("reject_duplicate_barcodes", True)
    if type(enabled) is not bool:
        raise ValueError("barcode_scan.reject_duplicate_barcodes must be true or false")
    return enabled


def scan_options(config, settings: dict) -> dict:
    """Validate pose, bounded sweep and independent speeds before any motion."""
    options = settings["cycle"].get("barcode_scan", {"enabled": False})
    if type(options.get("enabled")) is not bool:
        raise ValueError("barcode_scan.enabled must be true or false")
    if not options["enabled"]:
        return options
    duplicate_check_enabled(options)
    pose = finite_vector(options["joint_rad"], 6, "barcode scan joints")
    limits = np.asarray(config["arm"]["joint_limits_rad"], float)
    bounds = finite_vector(options["j6_range_rad"], 2, "barcode J6 range")
    if (np.any(pose < limits[:, 0]) or np.any(pose > limits[:, 1])
            or not limits[5, 0] <= bounds[0] < pose[5] < bounds[1] <= limits[5, 1]):
        raise ValueError("Barcode scan pose/sweep outside configured joint limits")
    for key in ("move_speed_percent", "rotation_speed_percent"):
        if type(options[key]) is not int or not 1 <= options[key] <= 100:
            raise ValueError(f"Invalid barcode {key}")
    if (not np.isfinite(options["step_rad"]) or not 0 < options["step_rad"] <= .1
            or not np.isfinite(options["timeout_s"]) or options["timeout_s"] <= 0):
        raise ValueError("Barcode scan requires step_rad in (0, 0.1] and positive timeout_s")
    if options.get("motion_mode", "step") not in {"step", "continuous"}:
        raise ValueError("Unknown barcode motion_mode")
    cycles = options.get("sweep_cycles", 2)
    if type(cycles) is not int or cycles <= 0:
        raise ValueError("Barcode sweep_cycles must be a positive integer")
    return options


def continuous_sweep(config, options, devices, inbox, token, joints, check, output):
    """Reach the upper bound, then make finite lower/upper round trips."""
    lo, hi = options["j6_range_rad"]
    endpoints = [hi] + [value for _ in range(options.get("sweep_cycles", 2)) for value in (lo, hi)]
    minimum = maximum = float(joints[5])
    legs = 0
    tolerance = config["arm"]["joint_tolerance_rad"]
    with (output / "rotation_feedback.jsonl").open("x", encoding="utf-8") as stream:
        def progress():
            nonlocal minimum, maximum
            check()
            actual = devices.snapshot()
            q = finite_vector(actual.joint_rad, 6, "scan feedback")
            if (np.max(np.abs(q[:5] - joints[:5])) > tolerance
                    or not lo - tolerance <= q[5] <= hi + tolerance):
                raise TaskError("motion", "scan_feedback_outside_envelope", "扫码旋转反馈超出固定关节/范围约束")
            minimum, maximum = min(minimum, float(q[5])), max(maximum, float(q[5]))
            stream.write(dumps({"host_monotonic_s": time.monotonic(), "feedback": actual,
                                "leg": legs, "code_received": inbox.peek(token) is not None}) + "\n")
            stream.flush()

        progress()
        for endpoint in endpoints:
            check()
            if inbox.peek(token) is not None:
                break
            goal = joints.copy()
            goal[5] = endpoint
            legs += 1
            devices.arm.move_joint(goal, options["rotation_speed_percent"], progress_callback=progress,
                                   stop_requested=lambda: inbox.peek(token) is not None)
            progress()
            if inbox.peek(token) is None:
                actual = devices.snapshot()
                if np.max(np.abs(np.asarray(actual.joint_rad) - goal)) > tolerance:
                    raise TaskError("motion", "scan_endpoint_not_reached", "扫码旋转端点未到位")
                devices.verify_pose(devices.arm.fk(goal), actual.gripper_m)
        summary = {"motion_mode": "continuous", "commanded_legs": legs,
                   "round_trips_requested": options.get("sweep_cycles", 2),
                   "planned_endpoints_rad": endpoints, "observed_j6_min_rad": minimum,
                   "observed_j6_max_rad": maximum, "observed_angular_span_deg": np.degrees(maximum - minimum),
                   "configured_span_deg": np.degrees(hi - lo), "full_360_coverage_certified": False}
        atomic_json(output / "rotation_summary.json", summary)
    if inbox.peek(token) is None:
        raise TaskError("operator", "barcode_sweeps_exhausted", "连续往返扫码次数已用完；保持夹持，未放置")
    return summary


def scan_and_register(config, settings: dict, devices, inbox: ScanInbox, output: Path,
                      *, source: str, target: str, backend: str = "physical") -> dict:
    """Keep the grip, sweep only J6, and commit identity before allowing placement."""
    options = scan_options(config, settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pose = finite_vector(options["joint_rad"], 6, "barcode scan joints")
    current = devices.snapshot()
    record = {"kind": "barcode_scan", "source_box": 1, "source_slot": source,
              "target_box": 2, "target_slot": target, "backend": backend,
              "attempt_path": str(output.parent.resolve()), "joint_target_rad": pose,
              "options": options, "start_feedback": current,
              "gripper_width_command_sent": False, "collision_certified": False}
    atomic_json(output / "scan_plan.json", record)
    token = None
    inbox.end()  # Discard anything from an earlier tube before moving.

    def notify(state, **values):
        if devices.on_status:
            devices.on_status(scan_state=state, **values)

    try:
        devices.check()
        notify("moving")
        devices.arm.move_joint(pose, options["move_speed_percent"])
        devices.verify_pose(devices.arm.fk(pose), current.gripper_m)
        actual = devices.snapshot()
        if np.max(np.abs(np.asarray(actual.joint_rad) - pose)) > config["arm"]["joint_tolerance_rad"]:
            raise TaskError("motion", "scan_pose_not_reached", "扫码位关节反馈未到位")
        token = inbox.begin()  # Input during transit can never label this tube.
        started = time.monotonic()
        notify("waiting", scan_session=token, scan_timeout_s=options["timeout_s"])
        joints = np.asarray(actual.joint_rad, float).copy()
        endpoint = options["j6_range_rad"][1]
        steps = 0

        def check():
            devices.check()
            if time.monotonic() - started >= options["timeout_s"]:
                raise TaskError("operator", "barcode_timeout", "扫码超时；保持夹持，未放置")

        if options.get("motion_mode", "step") == "continuous":
            summary = continuous_sweep(config, options, devices, inbox, token, joints, check, output)
            record["rotation_summary"] = summary
            steps = summary["commanded_legs"]
        while options.get("motion_mode", "step") == "step":
            check()
            scanned = inbox.peek(token)
            if scanned is not None:
                break
            # Each command changes only J6 by at most 0.1 rad. A scan finishes
            # at most the current bounded step, never the remaining sweep.
            delta = float(np.clip(endpoint - joints[5], -options["step_rad"], options["step_rad"]))
            if abs(delta) < 1e-9:
                endpoint = (options["j6_range_rad"][0] if endpoint == options["j6_range_rad"][1]
                            else options["j6_range_rad"][1])
                continue
            joints[5] += delta
            devices.arm.move_joint(joints.copy(), options["rotation_speed_percent"], progress_callback=check)
            # Verify every step using the same fresh feedback boundary as the
            # loaded observation return. No gripper command is issued here.
            devices.verify_pose(devices.arm.fk(joints), current.gripper_m)
            steps += 1
        scanned = inbox.peek(token)
        if scanned is None:
            raise TaskError("operator", "barcode_missing", "未收到编号；未放置")
        devices.check()
        hold = devices.hold()
        if not hold or not hold.get("requested"):
            raise TaskError("hardware", "barcode_hold_failed", "扫码后未确认当前关节保持请求")
        actual = devices.snapshot()
        record.update(scanned, status="registered", scan_feedback=actual, rotation_steps=steps,
                      hold=hold, elapsed_s=time.monotonic() - started,
                      physical_outcome="unverified")
        # SQLite COMMIT precedes the receipt and all placement motion. A failed
        # receipt still leaves the committed identity available for recovery.
        saved = BarcodeStore(config, backend).register(
            json_value(record), allow_duplicate=not duplicate_check_enabled(options))
        atomic_json(output / "barcode.json", saved)
        notify("registered", barcode=saved["barcode"], barcode_record=saved)
        return saved
    except BaseException as error:
        atomic_json(output / "scan_failure.json", {"error": str(error), "scan_session": token,
                    "pending": inbox.peek(token) if token else None, "placement_authorized": False})
        notify("failed", scan_error=str(error))
        raise
    finally:
        inbox.end()
