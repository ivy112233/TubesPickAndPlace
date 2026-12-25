"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from contextlib import contextmanager

import json

from pathlib import Path

import queue

import threading

import time

import cv2

import numpy as np

from .mouth_rim import DETECTOR_VERSION

from tube_sorting.common.terminal_logging import log_legacy_message as print

class CachedResponseMismatch(RuntimeError):
    """A cached response failed its first measured correction."""

    def __init__(self, center):
        super().__init__("cached image response failed its live direction/gain check")
        self.center = np.asarray(center).copy()


def cache_geometry(config, pose, shape, setpoint):
    """Bind the response to the camera, geometry and measurement definition."""
    return {
        "camera": str(config.get("runtime_camera_serial", "")),
        "resolution": list(shape[:2]),
        "z": float(pose[2]),
        "rpy": np.asarray(pose[3:]).tolist(),
        "width": float(config.get("runtime_gripper_width_m", 0)),
        "detector": DETECTOR_VERSION,
        "objective": "setpoint" if setpoint is not None else "gripper",
        "hues": config.get("tube_hue_ranges"),
        "saturation": config.get("tube_min_saturation"),
    }


def load_response(path, geometry, maximum_age_s=86400, diagnostics=None):
    """Accept only a recent response validated with the same geometry."""

    def refuse(reason):
        if diagnostics is not None:
            diagnostics.update(status="rejected", reason=reason)
        return None

    if not geometry["camera"] or geometry["width"] <= 0:
        return refuse("current camera/width binding is missing")
    try:
        value = json.loads(Path(path).read_text())
        stored = value["geometry"]
        age = time.time() - float(value["validated_at"])
        if not 0 <= age <= maximum_age_s or not value["validated"]:
            return refuse("response is expired, future-dated or unvalidated")
        for key in (
            "camera",
            "resolution",
            "detector",
            "objective",
            "hues",
            "saturation",
        ):
            if stored[key] != geometry[key]:
                return refuse(f"geometry changed: {key}")
        values = np.r_[stored["z"], stored["width"], stored["rpy"]]
        if values.shape != (5,) or not np.isfinite(values).all():
            return refuse("stored geometry is nonfinite or malformed")
        if abs(stored["z"] - geometry["z"]) > 0.001:
            return refuse("geometry changed: z")
        if abs(stored["width"] - geometry["width"]) > 0.0005:
            return refuse("geometry changed: width")
        rotation = (np.asarray(stored["rpy"]) - geometry["rpy"] + np.pi) % (
            2 * np.pi
        ) - np.pi
        if np.linalg.norm(rotation) > 0.01:
            return refuse("geometry changed: rpy")
        matrix = np.asarray(value["matrix"], dtype=float)
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
            return refuse("stored matrix is nonfinite or malformed")
        if diagnostics is not None:
            diagnostics.update(
                status="loaded", reason="same geometry and recent validation"
            )
        return matrix
    except (OSError, ValueError, KeyError, TypeError) as error:
        return refuse(f"cache unavailable or invalid: {type(error).__name__}")


def save_response(path, geometry, matrix):
    """Atomically save a successfully converged response, never a failed run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "geometry": geometry,
                "matrix": np.asarray(matrix).tolist(),
                "validated": True,
                "validated_at": time.time(),
            },
            indent=2,
        )
    )
    temporary.replace(path)


def response_matches(predicted, measured):
    """Check the first actual XY response for direction, gain and residual."""
    predicted, measured = np.asarray(predicted), np.asarray(measured)
    pn, mn = np.linalg.norm(predicted), np.linalg.norm(measured)
    return bool(
        pn >= 2
        and mn >= 1
        and np.dot(predicted, measured) / (pn * mn) >= 0.75
        and 0.5 <= mn / pn <= 1.8
        and np.linalg.norm(measured - predicted) <= max(3, 0.6 * pn)
    )


@contextmanager
def response_guard(path, enabled):
    """Invalidate only measured response mismatch; vision/I/O cannot disprove it."""
    try:
        yield
    except CachedResponseMismatch:
        if enabled:
            Path(path).unlink(missing_ok=True)
        raise


class DiagnosticImages:
    """Write immutable image copies off the control thread with a queue cap."""

    def __init__(self, enabled=False, capacity=16):
        self.enabled = enabled
        self.queue = queue.Queue(maxsize=capacity)
        self.errors = []
        self.dropped = 0
        self.closed = threading.Event()

    def __enter__(self):
        if self.enabled:
            self.thread = threading.Thread(target=self._work, daemon=True)
            self.thread.start()
        return self

    def _work(self):
        while True:
            if self.closed.is_set() and self.queue.empty():
                return
            try:
                item = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if item is None:
                    return
                path, pixels = item
                if not cv2.imwrite(path, pixels):
                    self.errors.append(path)
            except Exception as error:
                self.errors.append(str(error))
            finally:
                self.queue.task_done()

    def write(self, path, pixels):
        if not self.enabled:
            cv2.imwrite(str(path), pixels)
            return
        try:
            self.queue.put_nowait((str(path), pixels.copy()))
        except queue.Full:
            self.dropped += 1

    def __exit__(self, *args):
        if self.enabled:
            self.closed.set()
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                print("【警告】诊断磁盘写入滞后，后台继续保存图片。", flush=True)
        if self.errors or self.dropped:
            print("【警告】诊断图片写入失败 %d，队列满跳过 %d"
                % (len(self.errors), self.dropped), flush=True)


class ResponseEvidence:
    """Validate cached response with bounded ordinary correction measurements."""

    def __init__(self):
        self.predicted = np.zeros(2)
        self.measured = np.zeros(2)
        self.mismatches = 0
        self.records = []

    def record(self, predicted, measured, actual):
        predicted = np.asarray(predicted, dtype=float)
        measured = np.asarray(measured, dtype=float)
        pn, mn = np.linalg.norm(predicted), np.linalg.norm(measured)
        # Clear reversal is enough to reject immediately. Tiny vectors have
        # no trustworthy direction and never count as reversal evidence.
        reverse = pn >= 4 and mn >= 2 and np.dot(predicted, measured) <= 0
        self.predicted += predicted
        self.measured += measured
        total_pn = np.linalg.norm(self.predicted)
        total_mn = np.linalg.norm(self.measured)
        sufficient = total_pn >= 4 and total_mn >= 1
        matches = sufficient and response_matches(self.predicted, self.measured)
        severe = (
            pn >= 4 and mn >= 1 and not response_matches(predicted, measured)
        ) or (pn >= 6 and mn < 1)
        self.mismatches = self.mismatches + 1 if severe else 0
        decision = (
            "mismatch"
            if reverse or self.mismatches >= 2
            else "validated" if matches else "insufficient"
        )
        self.records.append(
            {
                "actual_xy_m": np.asarray(actual).tolist(),
                "predicted_px": predicted.tolist(),
                "measured_raw_px": measured.tolist(),
                "accumulated_predicted_px": self.predicted.tolist(),
                "accumulated_measured_px": self.measured.tolist(),
                "predicted_norm_px": float(pn),
                "measured_norm_px": float(mn),
                "cosine": (
                    float(np.dot(predicted, measured) / (pn * mn))
                    if pn * mn > 0
                    else None
                ),
                "gain": float(mn / pn) if pn > 0 else None,
                "residual_px": float(np.linalg.norm(predicted - measured)),
                "decision": decision,
            }
        )
        return decision


