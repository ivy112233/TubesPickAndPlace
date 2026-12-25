"""Single-frame center inference, with explicit original-pixel coordinates."""

import json
from pathlib import Path

import cv2
import numpy as np

from tube_sorting.common.workflow.errors import TaskError
from tube_sorting.common.workflow.types import TubeCenter


def roi_bounds(center, size, image_shape):
    height, width = image_shape[:2]
    size = min(int(size), height, width)
    x = int(np.clip(round(center[0]-size/2), 0, width-size))
    y = int(np.clip(round(center[1]-size/2), 0, height-size))
    return x, y, x+size, y+size


def roi_size_from_pitch(pitch_px, *, maximum=96, minimum=16, fraction=.8):
    """Keep neighboring slot centers outside the single-target crop."""
    if not np.isfinite(pitch_px) or pitch_px <= 0:
        raise ValueError("Projected slot pitch must be finite and positive")
    return int(np.clip(round(pitch_px*fraction), minimum, maximum))


def decode_heatmaps(logits):
    """DSNT expectation over each normalized heatmap, in [0,1] coordinates."""
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 3 or not np.isfinite(logits).all():
        raise ValueError("Expected finite KxHxW heatmaps")
    k, h, w = logits.shape
    flat = logits.reshape(k, -1)
    probability = np.exp(flat-flat.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    return np.c_[probability @ xx.ravel(), probability @ yy.ravel()]


class LearnedCenter:
    def __init__(self, path, *, session=None):
        if path is None:
            raise TaskError("recognition", "center_model_missing", "Train/export a reviewed mouth-center model; no weight is bundled")
        self.path = Path(path)
        manifest = self.path.with_suffix(".json")
        if not manifest.exists():
            raise ValueError("Center ONNX requires a matching schema manifest")
        self.metadata = json.loads(manifest.read_text())
        if self.metadata.get("schema") != "piper-v4-mouth-center-v1":
            raise ValueError("This is not a V4 mouth-center model")
        if self.metadata.get("keypoints") != ["mouth_center"]:
            raise ValueError("Mouth-center model must have one semantic keypoint")
        if session is None:
            import onnxruntime as ort
            session = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        self.session = session
        self.size = int(self.metadata["input_size"])
        self.last_diagnostics = None

    def estimate(self, frame, hint, size):
        if tuple(frame.color.shape[:2][::-1]) != tuple(self.metadata["image_size"]):
            raise ValueError("Model and capture image dimensions do not match")
        bounds = roi_bounds(hint, size, frame.color.shape)
        x0, y0, x1, y1 = bounds
        crop = cv2.resize(frame.color[y0:y1, x0:x1], (self.size, self.size))
        inputs = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None]/255.
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: inputs})
        diagnostics = {"roi": bounds, "heatmap": outputs[0][0], "rim_logits": outputs[1][0]}
        self.last_diagnostics = (frame, diagnostics)
        point = decode_heatmaps(outputs[0][0])[0]
        center = np.array([x0, y0]) + point * np.array([x1-x0-1, y1-y0-1])
        visibility = float(1/(1+np.exp(-np.clip(np.asarray(outputs[2]).ravel()[0], -50, 50))))
        # This flag describes the current estimate; it is not a repeated gate.
        if visibility < self.metadata.get("visibility_threshold", .5):
            raise TaskError("recognition", "mouth_center_missing", "Current frame has no visible mouth center", frame_number=frame.number)
        return TubeCenter(center, float(self.metadata.get("query_radius_px", 12.)), frame.number,
                          frame.captured_at, "learned", visibility,
                          diagnostics)


class SyntheticCenter:
    """Known colored-marker measurement for simulation, never a model fallback."""

    def estimate(self, frame, hint, size):
        blue, green, red = cv2.split(frame.color)
        mask = ((red > 150) & (green < 80) & (blue < 80)).astype(np.uint8)
        moments = cv2.moments(mask)
        if moments["m00"] <= 0:
            raise TaskError("recognition", "mouth_center_missing", "Synthetic target not visible")
        point = np.array([moments["m10"], moments["m01"]])/moments["m00"]
        return TubeCenter(point, 12., frame.number, frame.captured_at, "synthetic")
