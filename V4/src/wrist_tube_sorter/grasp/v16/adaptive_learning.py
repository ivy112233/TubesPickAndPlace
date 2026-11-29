"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

import json

from pathlib import Path

from typing import Any, Mapping

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def model_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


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


