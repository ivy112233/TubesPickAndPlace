"""Read-only evidence for the central-marker single-tube pick. No motion decisions."""

from pathlib import Path
import time

import cv2
import numpy as np

from .storage import atomic_json, dumps


# Independent pick diagnostics only. Hover transfers record force and width passively.
WIDTH_BAND_M = .0002
EFFORT_BAND_N = .05
BASELINE_SAMPLES = 7
CONTACT_SAMPLES = 5
CONTACT_MIN_N = .1
CONTACT_INTERVAL_S = .05


def _settled_tail(samples, name, target, settled_delta_m, arrival_m):
    """Count contiguous stationary callbacks just before the new checkpoint image."""
    current = samples[-1]
    count = 0
    # Keep the new frame and at least one further sample after it.
    for row in reversed(samples[-(CONTACT_SAMPLES - 1):]):
        status = row.get("motion") or {}
        pose = np.asarray(row["flange_pose"][:3])
        age = current["captured_at"] - row["captured_at"]
        if not (row["phase"] == name and row["fresh"] and row.get("target_z_m") == target[2]
                and status.get("status_fresh") and status.get("status_advanced")
                and status.get("motion_status") == status.get("arm_status") == status.get("err_code") == 0
                and 0 <= age <= (CONTACT_SAMPLES - 1) * CONTACT_INTERVAL_S
                and np.linalg.norm(pose - target[:3]) <= arrival_m
                and np.linalg.norm(pose - current["flange_pose"][:3]) <= settled_delta_m):
            break
        if row is not current:
            count += 1
    return count


def assess_pick(samples: list[dict], target_m: float, *, motion_only: bool = False,
                reference_width_m: float | None = None, median_contact: bool = False) -> dict:
    """For hover, check only the measured rise. Contact is confirmed by the operator."""
    lift = [s for s in samples if s["phase"] == "lift" and s["fresh"]]
    rising = (len(lift) >= 2 and all(np.isfinite(s["flange_pose"][2]) for s in lift)
              and lift[-1]["flange_pose"][2] > lift[0]["flange_pose"][2])
    if motion_only:
        return {"outcome": "unverified", "basis": "flange_z_only", "lift_samples": len(lift),
                "motion_feedback_valid": bool(rising), "command_width_m": target_m,
                "reason": "operator_confirmation_required" if rising else "missing_lift_trace"}

    result = {"outcome": "inconclusive", "basis": "consecutive_absolute_force",
              "command_width_m": target_m, "windows": {},
              "contact_min_n": CONTACT_MIN_N, "contact_samples": CONTACT_SAMPLES}
    if median_contact:
        result["basis"] = "median_contact_force"
    stages = [("after_descent", BASELINE_SAMPLES), ("after_close", CONTACT_SAMPLES),
              ("after_lift", CONTACT_SAMPLES)]
    windows = result["windows"]
    for name, count in stages:
        rows = [s for s in samples if s["phase"] == name][-count:]
        if len(rows) < count or any(not s["fresh"] or s["force_n"] is None
                                   or not np.isfinite(s["force_n"]) for s in rows):
            return dict(result, reason=f"{name}_incomplete")
        width = np.array([s["width_m"] for s in rows])
        force = np.abs([s["force_n"] for s in rows])
        windows[name] = {"samples": len(rows), "median_width_m": float(np.median(width)),
                         "median_abs_force_n": float(np.median(force)),
                         "width_span_m": float(np.ptp(width)), "effort_span_n": float(np.ptp(force))}
        if name == "after_descent":
            # Baseline is used only to detect lost contact while moving.
            baseline = float(np.median(force))
            noise = 1.4826 * float(np.median(np.abs(force - baseline)))
            result["effort_delta_min_n"] = max(EFFORT_BAND_N, 3 * noise)
            continue
        passed = int(np.count_nonzero(force >= CONTACT_MIN_N))
        contact = (windows[name]["median_abs_force_n"] >= CONTACT_MIN_N
                   if median_contact else passed == CONTACT_SAMPLES)
        windows[name].update(min_abs_force_n=float(force.min()), passing_samples=passed, contact=contact)

    result["lift_samples"] = len(lift)
    if not rising or any(s["force_n"] is None or not np.isfinite(s["force_n"]) for s in lift):
        return dict(result, reason="missing_lift_trace")
    result["lift_width_range_m"] = [min(s["width_m"] for s in lift), max(s["width_m"] for s in lift)]
    result["lift_abs_force_range_n"] = [min(abs(s["force_n"]) for s in lift), max(abs(s["force_n"]) for s in lift)]
    # Do not report sustained contact if it disappeared during the lift.
    contact_width = target_m if reference_width_m is None else max(target_m, reference_width_m)
    result["weak_contact_width_m"] = contact_width + WIDTH_BAND_M
    # Re-evaluate the moving samples with the same window as the live controller.
    # Preserve the original samples and their extrema for diagnosis.
    forces = np.abs([s["force_n"] for s in lift])
    if median_contact:
        if len(lift) < CONTACT_SAMPLES:
            return dict(result, reason="missing_lift_trace")
        forces = np.median(np.lib.stride_tricks.sliding_window_view(forces, CONTACT_SAMPLES), axis=1)
        lift = lift[CONTACT_SAMPLES - 1:]
    lost = next((s for s, force in zip(lift, forces) if s["width_m"] <= result["weak_contact_width_m"]
                 and force - baseline < result["effort_delta_min_n"]), None)
    pair = (windows["after_close"]["contact"], windows["after_lift"]["contact"])
    if pair[0] and lost:
        result["first_weak_lift_sample"] = lost
        if pair[1]:
            return dict(result, reason="interrupted_contact_signal")
    if pair == (False, False) and any(windows[k]["passing_samples"] for k in ("after_close", "after_lift")):
        return dict(result, reason="partial_force_contact")
    outcome = {(True, True): "likely_held", (True, False): "possible_slip",
               (False, False): "likely_empty"}.get(pair, "inconclusive")
    return dict(result, outcome=outcome, reason="conflicting_signals" if outcome == "inconclusive"
                else "compared_close_and_lift")


class CentralPickEvidence:
    """Use the live camera owner at rest and the existing motion polling loop in flight."""

    def __init__(self, devices, output: Path, target_m: float, *, telemetry=None):
        self.telemetry = telemetry
        self.devices = devices
        self.path = output / "pick_evidence"
        self.path.mkdir()
        self.target_m = target_m
        self.capture_images = True
        self.samples = []
        self.latest_stamps = None
        self.stream = (self.path / "feedback.jsonl").open("x", buffering=1)

    def close(self) -> None:
        self.stream.close()

    def record(self, phase: str, *, target_z_m: float | None = None, wait_fresh: bool = False) -> None:
        # At a stop a camera frame can arrive before the next CAN update.
        # Keep movement callbacks nonblocking and never count a cached pair twice.
        previous = self.latest_stamps
        repeats = 0
        deadline = time.monotonic() + CONTACT_INTERVAL_S if wait_fresh else None
        while True:
            sample = self.devices.pick_feedback()
            stamps = (sample["tcp_source_s"], sample["gripper_source_s"])
            if not all(np.isfinite(t) for t in stamps):
                raise RuntimeError(f"{phase} 机械臂或夹爪反馈时间戳无效")
            if previous and any(a < b for a, b in zip(stamps, previous)):
                raise RuntimeError("Regressing pick feedback timestamp")
            fresh = not self.latest_stamps or all(a > b for a, b in zip(stamps, self.latest_stamps))
            if fresh or not wait_fresh:
                break
            previous = stamps
            repeats += 1
            self.devices.check()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{phase} 等待新的末端和夹爪反馈超时，重复读取 {repeats} 次")
            time.sleep(.001)
        self.latest_stamps = stamps
        row = dict(sample, phase=phase, fresh=fresh)
        if repeats:
            row["repeated_reads"] = repeats
        if self.telemetry is not None:
            row["motion"] = self.telemetry.sample()
            row["target_z_m"] = target_z_m
            row["z_error_m"] = None if target_z_m is None else row["flange_pose"][2] - target_z_m
        self.stream.write(dumps(row) + "\n")
        self.samples.append(row)

    def checkpoint(self, name: str, target, width=None, *, settled_delta_m=None, arrival_m=None) -> None:
        """Record pose/width/force and, when enabled, a fresh RGB frame."""
        count = BASELINE_SAMPLES if name == "after_descent" else CONTACT_SAMPLES
        self.devices.check()
        image = None
        if self.capture_images:
            start = time.monotonic()
            image = self.devices.camera.capture()
            if not start < image.timestamp <= time.monotonic():
                raise RuntimeError(f"Stale wrist image at {name}")
        self.record(name, target_z_m=target[2], wait_fresh=True)
        frame = self.samples[-1]
        if image is not None and not cv2.imwrite(str(self.path / f"{name}.png"), image.color):
            raise OSError(f"Could not save {name} wrist image")
        reused = 0
        if settled_delta_m is not None and arrival_m is not None:
            reused = _settled_tail(self.samples, name, target, settled_delta_m, arrival_m)
        remaining = count - 1 - reused
        for index in range(remaining):
            self.devices.check()
            delay = CONTACT_INTERVAL_S
            if reused and index == remaining - 1:
                # Preserve the full five-sample span even with a fast callback or camera.
                elapsed = self.samples[-1]["captured_at"] - self.samples[-(count - 1)]["captured_at"]
                delay = max(delay, (count - 1) * CONTACT_INTERVAL_S - elapsed)
            time.sleep(delay)
            self.record(name, target_z_m=target[2], wait_fresh=True)
        actual = self.devices.verify_pose(target, width)
        station = {
            "verified_feedback": actual, "target_flange_pose": target,
            "xyz_error_mm": (actual.tcp_pose[:3] - np.asarray(target)[:3]) * 1000,
        }
        if image is not None:
            station.update(image=f"{name}.png", frame_number=image.source_frame_number,
                           image_monotonic_s=image.timestamp, feedback_near_image=frame)
        if settled_delta_m is not None:
            station.update(reused_settled_samples=reused,
                           contact_span_s=self.samples[-1]["captured_at"] - self.samples[-count]["captured_at"])
        atomic_json(self.path / f"{name}.json", station)

    def archive_close_check(self, attempt: int) -> None:
        """Keep the image and matching report together before another close check."""
        directory = self.path / f"close_check_{attempt:02d}"
        directory.mkdir()
        for name in ("after_close.png", "after_close.json"):
            (self.path / name).rename(directory / name)

    def finish(self, *, motion_only: bool = False) -> dict:
        result = assess_pick(self.samples, self.target_m, motion_only=motion_only)
        result["directory"] = str(self.path)
        result["samples"] = len(self.samples)
        atomic_json(self.path / "assessment.json", result)
        return result
