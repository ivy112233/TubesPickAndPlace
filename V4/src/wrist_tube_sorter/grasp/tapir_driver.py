"""Calibration-free causal TAPIR tracking for one automatically selected tube."""

from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np


DEFAULT_TAPIR_CHECKPOINT = Path("models/causal_bootstapir_checkpoint.pt")


def copy_tracking_tree(value, *, cpu=False):
    """Copy tensor storage, including TAPNet named tuples and mutable contexts."""
    if hasattr(value, "detach") and hasattr(value, "clone"):
        value = value.detach()
        return (value.cpu() if cpu else value).clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: copy_tracking_tree(item, cpu=cpu) for key, item in value.items()}
    if isinstance(value, tuple):
        items = [copy_tracking_tree(item, cpu=cpu) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [copy_tracking_tree(item, cpu=cpu) for item in value]
    return deepcopy(value)


@dataclass(frozen=True)
class LearnedPointTrack:
    """One causal tracker update expressed in original image coordinates."""

    center: np.ndarray
    visible_points: int
    total_points: int
    inlier_points: int
    visible_fraction: float
    mean_confidence: float
    scale: float
    inference_ms: float
    query_diagnostics: dict = field(default_factory=dict)


def build_tube_query_points(
    center_px,
    radius_px: float,
    image_shape,
    ring_points: int = 16,
) -> np.ndarray:
    """Create a textured multi-point constellation without manual clicking."""
    center = np.asarray(center_px, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("tube query center must contain two finite values")
    radius = float(radius_px)
    if not np.isfinite(radius) or radius <= 1.0:
        raise ValueError("tube query radius must be greater than one pixel")
    count = int(ring_points)
    if count < 8 or count > 64:
        raise ValueError("tube query ring point count must be in 8..64")
    height, width = tuple(image_shape[:2])
    points = [center]
    # Two rings make the centre recoverable even when glare hides part of the
    # opening.  Points stay on the tube mouth/rim, not on neighbouring tubes.
    for radius_fraction, phase in ((0.58, 0.0), (0.92, np.pi / count)):
        for index in range(count // 2):
            angle = 2.0 * np.pi * index / (count // 2) + phase
            point = center + radius_fraction * radius * np.asarray(
                [np.cos(angle), np.sin(angle)], dtype=np.float64
            )
            if 1.0 <= point[0] < width - 1.0 and 1.0 <= point[1] < height - 1.0:
                points.append(point)
    return np.asarray(points, dtype=np.float64)


def robust_constellation_center(
    initial_points: np.ndarray,
    tracked_points: np.ndarray,
    visible: np.ndarray,
    initial_center: np.ndarray,
    *,
    minimum_visible_points: int,
    ransac_error_px: float,
    diagnostics: dict | None = None,
) -> tuple[np.ndarray, int, float]:
    """Recover the tube centre from a rigid cluster of learned point tracks."""
    source_all = np.asarray(initial_points, dtype=np.float64)
    destination_all = np.asarray(tracked_points, dtype=np.float64)
    mask = np.asarray(visible, dtype=bool).reshape(-1)
    if diagnostics is not None:
        diagnostics["inlier_mask"] = None
    if source_all.shape != destination_all.shape or source_all.ndim != 2:
        raise ValueError("initial and tracked point arrays must have equal Nx2 shape")
    if source_all.shape[1] != 2 or mask.shape != (len(source_all),):
        raise ValueError("invalid learned point-track shapes")
    source = source_all[mask]
    destination = destination_all[mask]
    required = int(minimum_visible_points)
    if len(source) < required:
        raise RuntimeError(
            "learned tracker retained only %d/%d visible target points; minimum=%d"
            % (len(source), len(source_all), required)
        )
    affine, inlier_mask = cv2.estimateAffinePartial2D(
        source.astype(np.float32),
        destination.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=float(ransac_error_px),
        maxIters=1000,
        confidence=0.995,
        refineIters=10,
    )
    if affine is None or inlier_mask is None:
        raise RuntimeError("learned target constellation affine fit failed")
    if diagnostics is not None:
        full_mask = np.zeros(len(mask), dtype=bool)
        full_mask[mask] = inlier_mask.reshape(-1).astype(bool)
        diagnostics["inlier_mask"] = full_mask.tolist()
    inliers = int(np.count_nonzero(inlier_mask))
    if inliers < required:
        # During the raised-pose transition, a jaw or rack edge can mask two
        # learned rim points for one frame.  Four affine-consistent points
        # are still sufficient to propose a center; the caller immediately
        # validates it against the semantic slot and a fresh tube opening.
        # Keep the stricter visible-point gate above, and reject anything
        # below this bounded recovery floor.
        recovery_floor = max(4, required - 2)
        if inliers >= recovery_floor:
            required = recovery_floor
        else:
            raise RuntimeError(
                "learned target constellation retained only %d RANSAC "
                "inliers; minimum=%d" % (inliers, required)
            )
    center = affine @ np.asarray(
        [float(initial_center[0]), float(initial_center[1]), 1.0],
        dtype=np.float64,
    )
    scale = float(np.hypot(affine[0, 0], affine[1, 0]))
    if not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("learned target constellation produced invalid geometry")
    return center.astype(np.float64), inliers, scale


class TapirPointTracker:
    """Official causal BootsTAPIR wrapped as a per-frame tube tracker.

    Imports are deliberately lazy so the legacy optical-flow mode has no
    PyTorch/TAPNet dependency and retains its existing startup time.
    """

    def __init__(self, checkpoint_path, config) -> None:
        self.config = dict(config)
        self.checkpoint_path = Path(checkpoint_path)
        self.device_name = str(self.config.get("device", "cuda"))
        self.model_height = int(self.config.get("input_height", 256))
        self.model_width = int(self.config.get("input_width", 256))
        if self.model_height % 8 or self.model_width % 8:
            raise ValueError("TAPIR input dimensions must be multiples of eight")
        if self.model_height < 128 or self.model_width < 128:
            raise ValueError("TAPIR input dimensions must be at least 128")
        try:
            import torch
            import torch.nn.functional as torch_functional
            from tapnet.torch import tapir_model
        except ImportError as error:
            raise RuntimeError(
                "TAPIR tracking dependencies are unavailable; run "
                "scripts/setup_tapir_tracker.sh and use .venv-tapir/bin/python"
            ) from error
        if self.device_name != "cuda":
            raise RuntimeError(
                "the safety-critical TAPIR backend requires CUDA for real-time tracking"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("TAPIR tracking requested but CUDA is unavailable")
        if not self.checkpoint_path.is_file():
            raise RuntimeError(
                f"TAPIR checkpoint is missing: {self.checkpoint_path}; run "
                "scripts/setup_tapir_tracker.sh"
            )
        self.torch = torch
        self.torch_functional = torch_functional
        self.device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        self.model = tapir_model.TAPIR(
            pyramid_level=1,
            use_casual_conv=True,
        )
        try:
            state = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        except TypeError:
            state = torch.load(self.checkpoint_path, map_location="cpu")
        self.model.load_state_dict(state)
        self.model = self.model.to(self.device).eval()
        self.query_features = None
        self.causal_state = None
        self.initial_points = None
        self.initial_center = None
        self.original_shape = None
        self.last_diagnostics = {}
        self.last_benchmark_fps: float | None = None
        self.last_peak_memory_mb: float | None = None

    def _inference_context(self):
        """Use CUDA autocast when enabled without changing the API contract."""
        if not bool(self.config.get("mixed_precision", False)):
            return nullcontext()
        try:
            return self.torch.autocast(
                device_type="cuda", dtype=self.torch.float16, enabled=True
            )
        except (AttributeError, TypeError):
            return self.torch.cuda.amp.autocast(
                enabled=True, dtype=self.torch.float16
            )

    def _frame_tensor(self, bgr: np.ndarray):
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("TAPIR input must be one BGR image")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (self.model_width, self.model_height),
            interpolation=cv2.INTER_AREA,
        )
        value = self.torch.from_numpy(resized).to(
            device=self.device,
            dtype=self.torch.float32,
            non_blocking=True,
        )
        return (value / 255.0 * 2.0 - 1.0)[None, None]

    def _query_tensor(self, points: np.ndarray, original_shape):
        height, width = tuple(original_shape[:2])
        scaled = np.asarray(points, dtype=np.float32).copy()
        scaled[:, 0] *= (self.model_width - 1) / max(width - 1, 1)
        scaled[:, 1] *= (self.model_height - 1) / max(height - 1, 1)
        queries = np.zeros((1, len(scaled), 3), dtype=np.float32)
        queries[0, :, 1] = scaled[:, 1]
        queries[0, :, 2] = scaled[:, 0]
        return self.torch.from_numpy(queries).to(self.device)

    def _reset(self, bgr: np.ndarray, points: np.ndarray) -> None:
        frame = self._frame_tensor(bgr)
        queries = self._query_tensor(points, bgr.shape)
        with self.torch.inference_mode(), self._inference_context():
            feature_grids = self.model.get_feature_grids(frame, is_training=False)
            self.query_features = self.model.get_query_features(
                frame,
                is_training=False,
                query_points=queries,
                feature_grids=feature_grids,
            )
            self.causal_state = self.model.construct_initial_causal_state(
                len(points),
                len(self.query_features.resolutions) - 1,
            )
            for state in self.causal_state:
                for key, value in state.items():
                    state[key] = value.to(self.device)
            # Prime causal history with the observation frame itself.
            self._predict_tensor(frame)

    def initialize(
        self,
        bgr: np.ndarray,
        center_px,
        radius_px: float,
        *,
        run_benchmark: bool = True,
    ) -> float:
        """Initialize queries automatically and enforce the runtime FPS gate."""
        owner = getattr(self, "state_owner", None)
        if owner is not None and owner != threading.get_ident():
            raise RuntimeError("TAPIR state belongs to another visual thread")
        self.state_owner = threading.get_ident()
        points = build_tube_query_points(
            center_px,
            radius_px,
            bgr.shape,
            int(self.config.get("query_ring_points", 16)),
        )
        self.initial_points = points
        self.initial_center = np.asarray(center_px, dtype=np.float64).copy()
        self.last_diagnostics = {"query_points": {"points_px": points.tolist(), "status": "seed"}}
        self.original_shape = tuple(bgr.shape)
        self._reset(bgr, points)
        if run_benchmark:
            warmup = int(self.config.get("benchmark_warmup_frames", 3))
            measured = int(self.config.get("benchmark_frames", 12))
            if warmup < 1 or measured < 3:
                raise ValueError("invalid TAPIR startup benchmark frame counts")
            frame = self._frame_tensor(bgr)
            self.torch.cuda.reset_peak_memory_stats(self.device)
            for _ in range(warmup):
                self._predict_tensor(frame)
            self.torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(measured):
                self._predict_tensor(frame)
            self.torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            self.last_benchmark_fps = measured / max(elapsed, 1e-9)
            self.last_peak_memory_mb = float(
                self.torch.cuda.max_memory_allocated(self.device) / (1024.0**2)
            )
            minimum_fps = float(self.config.get("minimum_fps", 15.0))
            if self.last_benchmark_fps < minimum_fps:
                raise RuntimeError(
                    "TAPIR startup benchmark failed: %.2f FPS < required %.2f FPS"
                    % (self.last_benchmark_fps, minimum_fps)
                )
            # Benchmark frames must not become part of the real trajectory.
            self._reset(bgr, points)
        return float(self.last_benchmark_fps or 0.0)

    def checkpoint(self):
        """Clone all mutable inference state on its CUDA owner, before occlusion."""
        self._check_state_owner()
        return copy_tracking_tree({key: getattr(self, key) for key in (
            "query_features", "causal_state", "initial_points", "initial_center",
            "original_shape", "last_diagnostics", "last_occlusion_probability")})

    def restore(self, state):
        """Restore a private copy; inference must not mutate the frozen anchor."""
        self._check_state_owner()
        for key, value in copy_tracking_tree(state).items():
            setattr(self, key, value)

    def _check_state_owner(self):
        if getattr(self, "state_owner", None) != threading.get_ident():
            raise RuntimeError("TAPIR checkpoint/restore must run on the visual thread")

    def _predict_tensor(self, frame):
        if self.query_features is None or self.causal_state is None:
            raise RuntimeError("TAPIR tracker has not been initialized")
        with self.torch.inference_mode(), self._inference_context():
            feature_grids = self.model.get_feature_grids(frame, is_training=False)
            trajectories = self.model.estimate_trajectories(
                frame.shape[-3:-1],
                is_training=False,
                feature_grids=feature_grids,
                query_features=self.query_features,
                query_points_in_video=None,
                query_chunk_size=int(self.config.get("query_chunk_size", 64)),
                causal_context=self.causal_state,
                get_causal_context=True,
            )
        self.causal_state = trajectories.pop("causal_context")
        tracks = trajectories["tracks"][-1]
        occlusion = trajectories["occlusion"][-1]
        expected_distance = trajectories["expected_dist"][-1]
        confidence = (
            (1.0 - self.torch.sigmoid(occlusion))
            * (1.0 - self.torch.sigmoid(expected_distance))
        )
        self.last_occlusion_probability = self.torch.sigmoid(occlusion)
        return tracks, confidence

    def advance(self, bgr: np.ndarray) -> LearnedPointTrack:
        """Track the initialized tube constellation through one fresh frame."""
        self._check_state_owner()
        if self.initial_points is None or self.initial_center is None:
            raise RuntimeError("TAPIR tracker has not been initialized")
        if tuple(bgr.shape) != self.original_shape:
            raise RuntimeError(
                f"TAPIR image shape changed: {bgr.shape} != {self.original_shape}"
            )
        frame = self._frame_tensor(bgr)
        started = time.perf_counter()
        tracks, confidence = self._predict_tensor(frame)
        self.torch.cuda.synchronize()
        inference_ms = 1000.0 * (time.perf_counter() - started)
        # Shapes are [batch, queries, one_frame, xy] and [batch, queries, one_frame].
        current = tracks[0, :, -1].detach().cpu().numpy().astype(np.float64)
        scores = confidence[0, :, -1].detach().cpu().numpy().astype(np.float64)
        occlusion_probability = self.last_occlusion_probability[0, :, -1].detach().cpu().numpy()
        height, width = self.original_shape[:2]
        current[:, 0] *= (width - 1) / max(self.model_width - 1, 1)
        current[:, 1] *= (height - 1) / max(self.model_height - 1, 1)
        threshold = float(self.config.get("visibility_threshold", 0.50))
        visible = scores >= threshold
        point_diagnostics = {"points_px": current.tolist(), "initial_points_px": self.initial_points.tolist(),
                             "scores": scores.tolist(), "visible_mask": visible.tolist(),
                             "occlusion_probability": occlusion_probability.tolist(),
                             "inlier_mask": None, "visibility_threshold": threshold, "status": "tracking"}
        self.last_diagnostics = {"query_points": point_diagnostics,
                                 "visible_points": int(np.count_nonzero(visible)),
                                 "inference_ms": inference_ms}
        try:
            center, inliers, scale = robust_constellation_center(
                self.initial_points, current, visible, self.initial_center,
                minimum_visible_points=int(self.config.get("minimum_visible_points", 6)),
                ransac_error_px=float(self.config.get("ransac_error_px", 3.0)),
                diagnostics=point_diagnostics)
        except Exception as error:
            point_diagnostics.update(status="failed", error=str(error))
            raise
        # The affine constellation supplies identity and rejects individual
        # point swaps.  When the explicit centre query is also visible, blend
        # a small portion of its direct estimate to reduce affine-centre bias.
        if bool(visible[0]):
            center_alpha = float(self.config.get("center_query_alpha", 0.35))
            if bool(self.config.get("adaptive_center_query_alpha", True)):
                # A direct centre query is useful at high confidence but can
                # be noisy when glare hides the mouth centre.  Reduce its
                # influence continuously instead of allowing one weak point
                # to move the rigid multi-point estimate.
                confidence_scale = np.clip(
                    (float(np.mean(scores[visible])) - 0.45) / 0.45,
                    0.20,
                    1.0,
                )
                center_alpha *= float(confidence_scale)
            if not 0.0 <= center_alpha <= 0.5:
                raise ValueError("TAPIR center_query_alpha must be in [0, 0.5]")
            center = (1.0 - center_alpha) * center + center_alpha * current[0]
        visible_count = int(np.count_nonzero(visible))
        return LearnedPointTrack(
            center=center,
            visible_points=visible_count,
            total_points=len(self.initial_points),
            inlier_points=inliers,
            visible_fraction=visible_count / max(len(self.initial_points), 1),
            mean_confidence=float(np.mean(scores[visible])),
            scale=scale,
            inference_ms=inference_ms,
            query_diagnostics=point_diagnostics,
        )

    @property
    def device_description(self) -> str:
        return str(self.torch.cuda.get_device_name(self.device))


# TAPIR is intentionally process-scoped.  The GUI keeps one Python process
# alive while operators run several grasp/place jobs, so loading the model and
# running the CUDA preflight once is both faster and less disruptive to the
# arm.  The tracker state itself is reset by ``initialize`` for each target.
_TAPIR_PRELOAD_LOCK = threading.Lock()
_TAPIR_PRELOAD_CACHE: dict[
    tuple[str, str, tuple[int, ...]], tuple[TapirPointTracker, float]
] = {}


def _tapir_preload_key(
    checkpoint_path, config, image_shape
) -> tuple[str, str, tuple[int, ...]]:
    """Return a stable cache key for one model/config/image contract."""
    checkpoint = str(Path(checkpoint_path).expanduser().resolve())
    try:
        config_text = json.dumps(
            dict(config), sort_keys=True, default=str, separators=(",", ":")
        )
    except (TypeError, ValueError) as error:
        raise ValueError("TAPIR configuration cannot be serialized") from error
    shape = tuple(int(value) for value in tuple(image_shape))
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError("TAPIR preload image shape must be HxWx3")
    return checkpoint, config_text, shape


def tapir_preload_available(checkpoint_path, config, image_shape) -> bool:
    """Return whether a matching model has already passed CUDA preflight."""
    key = _tapir_preload_key(checkpoint_path, config, image_shape)
    with _TAPIR_PRELOAD_LOCK:
        return key in _TAPIR_PRELOAD_CACHE


def preload_tapir_tracker(
    checkpoint_path, config, image_shape
) -> tuple[TapirPointTracker, float, bool]:
    """Load, benchmark, and cache TAPIR for reuse by later targets.

    Returns ``(tracker, fps, loaded_now)``.  The lock covers construction and
    CUDA benchmarking so a GUI startup thread and a job started immediately
    afterward cannot create two model instances.  ``initialize`` in the
    target tracker resets the cached instance's causal state before tracking.
    """
    key = _tapir_preload_key(checkpoint_path, config, image_shape)
    with _TAPIR_PRELOAD_LOCK:
        cached = _TAPIR_PRELOAD_CACHE.get(key)
        if cached is not None:
            tracker, fps = cached
            return tracker, float(fps), False
        tracker = TapirPointTracker(checkpoint_path, config)
        height, width, channels = key[2]
        preload_image = np.zeros((height, width, channels), dtype=np.uint8)
        center = np.asarray(
            [0.5 * (width - 1), 0.5 * (height - 1)], dtype=np.float64
        )
        fps = tracker.initialize(
            preload_image,
            center,
            8.0,
            run_benchmark=True,
        )
        _TAPIR_PRELOAD_CACHE[key] = (tracker, float(fps))
        return tracker, float(fps), True


def clear_tapir_preload_cache() -> None:
    """Drop process-local TAPIR references, primarily for tests and shutdown."""
    with _TAPIR_PRELOAD_LOCK:
        _TAPIR_PRELOAD_CACHE.clear()
