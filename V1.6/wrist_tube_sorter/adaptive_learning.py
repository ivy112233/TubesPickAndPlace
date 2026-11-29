"""Small, safety-bounded online learners used by the V1 servo loop.

The first learning layer intentionally learns only image-to-motion response.
It never generates an unconstrained robot command.  A response is promoted
to the persistent model only after several probes have been observed and all
of the normal geometric gates have passed.
"""

from __future__ import annotations

import json
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Mapping

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def model_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


class AxisResponseMemory:
    """Robust exponentially weighted pixel response memory.

    Values are stored as pixels per metre for one calibrated camera axis and
    height.  The model is deliberately tiny and inspectable so a bad learned
    value can never bypass the existing step and travel limits.
    """

    _lock = threading.Lock()

    def __init__(self, path: str | Path, config: Mapping[str, Any] | None = None):
        self.path = Path(path).expanduser()
        settings = dict(config or {})
        self.alpha = float(settings.get("ema_alpha", 0.35))
        self.minimum_samples = int(settings.get("minimum_samples", 3))
        self.minimum_abs_response = float(
            settings.get("minimum_abs_response_px_per_m", 100.0)
        )
        self.maximum_abs_response = float(
            settings.get("maximum_abs_response_px_per_m", 20000.0)
        )
        if not 0.05 <= self.alpha <= 1.0:
            raise ValueError("adaptive response EMA alpha must be in [0.05, 1]")
        if self.minimum_samples < 1:
            raise ValueError("adaptive response minimum samples must be positive")
        self.data: dict[str, dict[str, float]] = {}
        self.pending: dict[str, list[float]] = {}
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return
        values = payload.get("axes") if isinstance(payload, dict) else None
        if payload.get("version") != 2 or not isinstance(values, dict):
            return
        for key, item in values.items():
            if not isinstance(item, dict):
                continue
            try:
                response = float(item["response_px_per_m"])
                samples = int(item["samples"])
            except (KeyError, TypeError, ValueError):
                continue
            if (
                np.isfinite(response)
                and self.minimum_abs_response <= abs(response)
                <= self.maximum_abs_response
                and samples >= 1
            ):
                self.data[str(key)] = {
                    "response_px_per_m": response,
                    "samples": float(samples),
                }

    def get(self, key: str) -> float | None:
        item = self.data.get(str(key))
        if item is None or item["samples"] < self.minimum_samples:
            return None
        response = float(item["response_px_per_m"])
        if not self.minimum_abs_response <= abs(response) <= self.maximum_abs_response:
            return None
        return response

    def update(self, key: str, response_px_per_m: float) -> bool:
        """Stage a measured response; commit only after visual convergence."""
        value = float(response_px_per_m)
        if not np.isfinite(value) or not (
            self.minimum_abs_response <= abs(value) <= self.maximum_abs_response
        ):
            return False
        previous = self.get(key)
        if previous is not None and (
            value * previous <= 0.0 or not 0.5 <= abs(value / previous) <= 2.0
        ):
            return False
        self.pending.setdefault(str(key), []).append(value)
        return True

    def commit(self, key: str) -> None:
        """Persist one median per independently converged axis run."""
        values = self.pending.pop(str(key), [])
        if not values or not all(v * values[0] > 0.0 for v in values):
            return
        estimate = float(np.median(values))
        previous = self.data.get(str(key))
        samples = 1
        if previous is not None:
            if estimate * float(previous["response_px_per_m"]) <= 0.0:
                return
            estimate = (
                (1.0 - self.alpha) * float(previous["response_px_per_m"])
                + self.alpha * estimate
            )
            samples += int(previous["samples"])
        self.data[str(key)] = {
            "response_px_per_m": estimate, "samples": float(samples)
        }
        self._save()

    def blend(self, key: str, measured: float) -> float:
        """Use at most 30% of a compatible prior after a fresh signed probe."""
        prior = self.get(key)
        if prior is None or measured * prior <= 0.0 or not (
            0.5 <= abs(measured / prior) <= 2.0
        ):
            return float(measured)
        return float(0.7 * measured + 0.3 * prior)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "axes": self.data,
        }
        with self._lock:
            fd, temporary = tempfile.mkstemp(
                prefix=".adaptive_servo_", suffix=".json", dir=str(self.path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(payload, stream, indent=2, sort_keys=True)
                    stream.write("\n")
                os.replace(temporary, self.path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)


def axis_memory_from_config(root: Mapping[str, Any], trace_directory: Path) -> AxisResponseMemory | None:
    """Create the optional persistent learner from the root YAML mapping."""
    learning = root.get("learning") if isinstance(root, Mapping) else None
    settings = learning.get("adaptive_servo") if isinstance(learning, Mapping) else None
    if not isinstance(settings, Mapping) or not bool(settings.get("enabled", False)):
        return None
    configured = settings.get("model_path", "learning_models/adaptive_servo_response.json")
    return AxisResponseMemory(model_path(str(configured)), settings)


def response_key(
    axis: str, box_id: int, slot: str, height_m: float,
    contract: Mapping[str, Any] | None = None,
) -> str:
    """Bind the response to camera serial, axis, pose and detector settings."""
    digest = sha256(json.dumps(
        dict(contract or {}), sort_keys=True, default=str
    ).encode()).hexdigest()[:16]
    return "%s:box=%d:slot=%s:z=%.4f:contract=%s" % (
        str(axis), int(box_id), str(slot), round(float(height_m), 4), digest
    )


class SlotOccupancyLearner:
    """Supervised slot classifier; unvalidated weights never affect inventory.

    Geometric consensus is exported as a suggestion for review, not reused as
    its own training label. A run-separated holdout manifest is required before
    assist mode can override a borderline geometric decision.
    """

    FEATURE_NAMES = (
        "bias", "red_fraction", "local_score", "box", "x", "y",
        "center_red", "annulus_red", "center_dark", "annulus_brightness",
        "contrast", "saturation",
    )

    def __init__(self, settings: Mapping[str, Any] | None = None):
        settings = dict(settings or {})
        self.enabled = bool(settings.get("enabled", False))
        self.mode = str(settings.get("mode", "shadow"))
        if self.mode not in {"shadow", "assist"}:
            raise ValueError("slot learner mode must be shadow or assist")
        self.path = model_path(str(settings.get(
            "model_path", "learning_models/slot_occupancy_model.json"
        )))
        self.override_margin = float(settings.get("override_margin", 0.24))
        if not 0.0 < self.override_margin < 0.5:
            raise ValueError("occupancy override margin must be in (0, .5)")
        self.threshold = 0.5
        self.weights = np.zeros(len(self.FEATURE_NAMES), dtype=float)
        self.samples = 0
        self.ready = False
        self.validated = False
        self._load()

    @staticmethod
    def features(color_fraction, local_score, box_id, x, y, patch=None):
        """Encode local colour/shape independently of the predicted label."""
        appearance = np.zeros(6)
        if patch is not None and patch.size:
            import cv2
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            height, width = hsv.shape[:2]
            yy, xx = np.indices((height, width), dtype=float)
            radius = np.hypot(
                (xx - .5 * (width - 1)) / max(width / 2, 1),
                (yy - .5 * (height - 1)) / max(height / 2, 1),
            )
            center, annulus = radius < .30, (radius >= .30) & (radius < .85)
            red = (((hsv[..., 0] <= 18) | (hsv[..., 0] >= 162))
                   & (hsv[..., 1] >= 80))
            value = hsv[..., 2].astype(float) / 255
            def mean(v, mask):
                return float(np.mean(v[mask])) if np.any(mask) else 0.0
            appearance = np.asarray([
                mean(red, center), mean(red, annulus),
                mean(value < .35, center), mean(value, annulus),
                mean(value, annulus) - mean(value, center),
                float(np.mean(hsv[..., 1])) / 255,
            ])
        return np.concatenate(([
            1., float(color_fraction), float(local_score), float(box_id) / 2,
            float(x), float(y),
        ], appearance))

    def _load(self):
        if not self.enabled:
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            weights = np.asarray(payload["weights"], dtype=float)
            metrics = payload.get("holdout", {})
            if (payload.get("version") != 2
                    or payload.get("feature_names") != list(self.FEATURE_NAMES)
                    or weights.shape != self.weights.shape
                    or not np.isfinite(weights).all()):
                return
            self.weights = weights
            self.samples = int(payload.get("samples", 0))
            self.ready = self.samples > 0
            self.validated = bool(
                metrics.get("run_separated") is True
                and metrics.get("reviewed_labels") is True
                and metrics.get("positive_count", 0) >= 50
                and metrics.get("negative_count", 0) >= 50
                and metrics.get("f1", 0.) >= .98
                and metrics.get("recall", 0.) >= .99
                and metrics.get("false_positive_rate", 1.) <= .01
            )
        except (OSError, ValueError, KeyError, TypeError):
            return

    def predict(self, features):
        if not self.enabled or not self.ready:
            return None
        vector = np.asarray(features, dtype=float)
        if vector.shape != self.weights.shape or not np.isfinite(vector).all():
            return None
        value = float(np.clip(np.dot(self.weights, vector), -30., 30.))
        return float(1. / (1. + np.exp(-value)))

    def should_override(self, probability):
        return bool(
            self.mode == "assist" and self.validated and probability is not None
            and abs(float(probability) - self.threshold) >= self.override_margin
        )
