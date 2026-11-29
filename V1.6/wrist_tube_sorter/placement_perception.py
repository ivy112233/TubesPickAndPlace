"""Optional placement segmentation and line proposals, without hardware access.

The existing V1.6 geometry, identity, clearance and fresh-frame checks remain
authoritative. Shadow proposals never replace a classical observation. Learned
mode fails closed on missing models, bad masks or an inference deadline miss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np


SCHEMA = "piper-placement-segmentation-v1"
CLASSES = ["background", "tube", "gripper"]
DEFAULT_ROIS = {"wrist": [285, 215, 400, 340], "side": [240, 175, 505, 425]}
CLI_FIELDS = {
    "place_perception": "mode",
    "place_wrist_model": "wrist_model",
    "place_side_model": "side_model",
    "place_grid_backend": "grid_backend",
    "place_tube_backend": "tube_backend",
    "place_deeplsd_checkpoint": "deeplsd_checkpoint",
    "place_deeplsd_repo": "deeplsd_repo",
    "place_perception_device": "device",
    "place_grid_device": "grid_device",
    "place_min_confidence": "min_confidence",
    "place_max_inference_ms": "max_inference_ms",
}


def add_placement_perception_arguments(parser):
    """Expose the same optional arguments in the GUI and grasp CLI."""
    group = parser.add_argument_group("optional learned placement perception")
    group.add_argument(
        "--place-perception",
        choices=("traditional", "shadow", "learned"),
        default=None,
        help="placement detector; shadow only records proposals",
    )
    group.add_argument(
        "--place-wrist-model",
        default=None,
        help="D435 segmentation ONNX + .json metadata",
    )
    group.add_argument(
        "--place-side-model",
        default=None,
        help="D415 segmentation ONNX + .json metadata",
    )
    group.add_argument(
        "--place-grid-backend",
        choices=("traditional", "deeplsd"),
        default=None,
        help="grid proposal source; DeepLSD uses the live indexed lattice",
    )
    group.add_argument(
        "--place-tube-backend",
        choices=("traditional", "unet"),
        default=None,
        help="tube proposal source; traditional permits annotation-free DeepLSD trials",
    )
    group.add_argument(
        "--place-deeplsd-checkpoint", default=None, help="official DeepLSD checkpoint"
    )
    group.add_argument(
        "--place-deeplsd-repo",
        default=None,
        help="optional checkout containing deeplsd/",
    )
    group.add_argument(
        "--place-perception-device", choices=("cpu", "cuda"), default=None
    )
    group.add_argument(
        "--place-grid-device",
        choices=("cpu", "cuda"),
        default=None,
        help="DeepLSD device; defaults to the segmentation device",
    )
    group.add_argument(
        "--place-min-confidence",
        type=float,
        default=None,
        help="minimum mean tube probability, default 0.8; not an accuracy guarantee",
    )
    group.add_argument(
        "--place-max-inference-ms",
        type=float,
        default=None,
        help="complete observation processing deadline, default 200 ms",
    )


def apply_placement_perception_overrides(config, arguments, *, preflight=True):
    """Validate model selection before connecting any camera or CAN interface."""
    settings = dict(config.get("placement_perception") or {})
    for argument, key in CLI_FIELDS.items():
        value = getattr(arguments, argument, None)
        if value is not None:
            settings[key] = value
    settings.setdefault("mode", "traditional")
    settings.setdefault("grid_backend", "traditional")
    settings.setdefault("tube_backend", "unet")
    settings.setdefault("device", "cpu")
    settings.setdefault("grid_device", settings["device"])
    settings.setdefault("min_confidence", 0.8)
    settings.setdefault("max_inference_ms", 200.0)
    if settings["mode"] not in ("traditional", "shadow", "learned"):
        raise RuntimeError("invalid placement perception mode")
    if settings["grid_backend"] not in ("traditional", "deeplsd"):
        raise RuntimeError("invalid placement grid backend")
    if settings["tube_backend"] not in ("traditional", "unet"):
        raise RuntimeError("invalid placement tube backend")
    if any(settings[key] not in ("cpu", "cuda") for key in ("device", "grid_device")):
        raise RuntimeError("placement device must be cpu or cuda")
    for key, upper in (("min_confidence", 1.0), ("max_inference_ms", 250.0)):
        value = float(settings[key])
        if not np.isfinite(value) or not 0 < value <= upper:
            raise RuntimeError(f"placement {key} must be finite and in (0, {upper}]")
        settings[key] = value
    selected = any(
        getattr(arguments, name, None) is not None
        for name in CLI_FIELDS
        if name != "place_perception"
    )
    if settings["mode"] == "traditional" and selected:
        raise RuntimeError("model options require --place-perception shadow or learned")
    if settings["mode"] == "traditional":
        if (
            "placement_perception" in config
            or getattr(arguments, "place_perception", None) is not None
        ):
            config["placement_perception"] = settings
        for owner in (
            config.get("perception", {}),
            config.get("grasp", {}).get("placement_servo", {}),
            config.get("side_camera", {}).get("servo", {}),
        ):
            owner.pop("_placement_perception", None)
        return
    if settings["mode"] != "traditional" and not getattr(
        arguments, "side_place_servo", False
    ):
        raise RuntimeError("learned placement perception requires --side-place-servo")
    if (
        settings["tube_backend"] == "traditional"
        and settings["grid_backend"] == "traditional"
    ):
        raise RuntimeError(
            "shadow/learned requires a unet tube model or DeepLSD grid model"
        )
    if settings["mode"] == "learned" and not config["grasp"]["placement_servo"].get(
        "held_gray_tip_enabled", False
    ):
        raise RuntimeError(
            "learned placement requires held_gray_tip_enabled for the indexed wrist detector"
        )
    if preflight:
        settings.pop("preflight_errors", None)
        errors = {}
        for role in ("wrist", "side"):
            if settings["tube_backend"] == "traditional":
                continue
            try:
                model = segmentation_model(settings, role)
                serial = model.metadata.get("camera_serial")
                expected = config["camera" if role == "wrist" else "side_camera"][
                    "serial"
                ]
                if serial is not None and str(serial) != str(expected):
                    raise RuntimeError(
                        f"{role} placement model belongs to a different camera serial"
                    )
                model.warmup()
            except Exception as error:
                if settings["mode"] == "learned":
                    raise RuntimeError(str(error)) from error
                errors[role] = str(error)
        if settings["grid_backend"] == "deeplsd" and len(errors) < 2:
            try:
                line_model(settings).predict(np.zeros((480, 640, 3), np.uint8))
            except Exception as error:
                if settings["mode"] == "learned":
                    raise RuntimeError(str(error)) from error
                for role in ("wrist", "side"):
                    errors.setdefault(role, str(error))
        if errors:
            settings["preflight_errors"] = errors
            print(
                f"学习候选预检未通过：{errors}；shadow 记录原因并继续原检测。",
                flush=True,
            )
    config["placement_perception"] = settings
    # The settings are serializable. Model objects stay in a bounded lazy cache.
    config["perception"]["_placement_perception"] = settings
    config["grasp"]["placement_servo"]["_placement_perception"] = settings
    config["side_camera"]["servo"]["_placement_perception"] = settings
    if settings["mode"] != "traditional":
        print(
            f"放置感知：{settings['mode']}；试管：{settings['tube_backend']}；格板：{settings['grid_backend']}；"
            f"设备：试管 {settings['device']} / 格板 {settings['grid_device']}（现有身份、稳定性和释放检查继续生效）",
            flush=True,
        )


def scaled_roi(roi, image_shape):
    """Map a 640x480 reference ROI to the current original image."""
    values = np.asarray(roi, dtype=float)
    height, width = image_shape[:2]
    if values.shape != (4,) or not np.isfinite(values).all():
        raise RuntimeError("placement ROI must contain four finite coordinates")
    x0, y0, x1, y1 = np.rint(
        values * [width / 640, height / 480, width / 640, height / 480]
    ).astype(int)
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        raise RuntimeError("placement model ROI is outside the image")
    return int(x0), int(y0), int(x1), int(y1)


@dataclass(frozen=True)
class SegmentationPrediction:
    """Visible foreground masks in original image pixels."""

    tube_mask: np.ndarray
    gripper_mask: np.ndarray
    confidence: float


class OnnxTubeSegmenter:
    """Load a three-class probability model with an explicit camera contract."""

    def __init__(self, path, role, device="cpu"):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise RuntimeError(f"{role} placement model is missing: {self.path}")
        metadata_path = self.path.with_suffix(".json")
        if not metadata_path.is_file():
            raise RuntimeError(f"placement model metadata is missing: {metadata_path}")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            self.metadata.get("schema") != SCHEMA
            or self.metadata.get("camera_role") != role
            or self.metadata.get("classes") != CLASSES
        ):
            raise RuntimeError(
                f"placement model camera/schema/classes mismatch: {self.path}"
            )
        if self.metadata.get("input_encoding") != "rgb_float_0_1":
            raise RuntimeError("placement model must declare rgb_float_0_1 input")
        expected_hash = self.metadata.get("onnx_sha256")
        if expected_hash:
            actual_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                raise RuntimeError(
                    "placement model weights disagree with metadata hash"
                )
        self.size = tuple(int(x) for x in self.metadata["input_size_hw"])
        if len(self.size) != 2 or any(not 32 <= x <= 1024 for x in self.size):
            raise RuntimeError("invalid placement model input size")
        self.roi = self.metadata["roi_xyxy_640x480"]
        scaled_roi(self.roi, (480, 640))
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "install the V1.6 placement extra for ONNX inference"
            ) from error
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA placement inference requires onnxruntime-gpu")
            providers.insert(0, "CUDAExecutionProvider")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(self.path), sess_options=options, providers=providers
        )
        if (
            device == "cuda"
            and "CUDAExecutionProvider" not in self.session.get_providers()
        ):
            raise RuntimeError("ONNX Runtime could not initialize the CUDA provider")
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)":
            raise RuntimeError("placement ONNX requires exactly one float image input")
        if len(inputs[0].shape) != 4 or inputs[0].shape[1] != 3:
            raise RuntimeError("placement ONNX image input must be NCHW RGB")
        if any(
            isinstance(actual, int) and actual != expected
            for actual, expected in zip(inputs[0].shape, (1, 3, *self.size))
        ):
            raise RuntimeError("placement ONNX shape disagrees with metadata")
        self.input_name = inputs[0].name
        self.output_name = self.metadata.get("output_name", "probabilities")
        if self.output_name not in [item.name for item in self.session.get_outputs()]:
            raise RuntimeError("placement ONNX lacks its declared probabilities output")

    def warmup(self):
        """Resolve kernels before hardware startup, without accepting a detection."""
        value = np.asarray(
            self.session.run(
                [self.output_name],
                {self.input_name: np.zeros((1, 3, *self.size), np.float32)},
            )[0]
        )
        self._validate_output(value)

    def _validate_output(self, output):
        if (
            output.shape != (1, 3, *self.size)
            or not np.isfinite(output).all()
            or output.min() < -1e-5
            or output.max() > 1.00001
            or not np.allclose(output.sum(axis=1), 1, atol=1e-3)
        ):
            raise RuntimeError("invalid placement segmentation probabilities")

    def predict(self, image):
        """Check probabilities and project a crop back to original coordinates."""
        x0, y0, x1, y1 = scaled_roi(self.roi, image.shape)
        crop = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        resized = cv2.resize(crop, self.size[::-1], interpolation=cv2.INTER_LINEAR)
        tensor = resized.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = np.asarray(
            self.session.run([self.output_name], {self.input_name: tensor})[0]
        )
        self._validate_output(output)
        probabilities = np.stack(
            [
                cv2.resize(channel, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                for channel in output[0]
            ]
        )
        labels = probabilities.argmax(axis=0)
        body = labels == 1
        if np.count_nonzero(body) < 20:
            raise RuntimeError("placement segmentation has no visible tube")
        confidence = float(np.mean(probabilities[1][body]))
        tube = np.zeros(image.shape[:2], np.uint8)
        gripper = np.zeros_like(tube)
        tube[y0:y1, x0:x1] = body.astype(np.uint8) * 255
        gripper[y0:y1, x0:x1] = (labels == 2).astype(np.uint8) * 255
        return SegmentationPrediction(tube, gripper, confidence)


class DeepLSDLineDetector:
    """Adapter for the official optional DeepLSD package and checkpoint."""

    def __init__(self, checkpoint, repo="", device="cpu"):
        import sys

        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise RuntimeError(f"DeepLSD checkpoint is missing: {checkpoint}")
        if repo:
            checkout = Path(repo).expanduser().resolve()
            if not (checkout / "deeplsd" / "models" / "deeplsd.py").is_file():
                raise RuntimeError(
                    "--place-deeplsd-repo must contain the official deeplsd package"
                )
            sys.path.insert(0, str(checkout))
        try:
            import torch
            from deeplsd.models.deeplsd import DeepLSD
        except ImportError as error:
            raise RuntimeError(
                "install official DeepLSD and its compiled dependencies; see docs/learned_placement.md"
            ) from error
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DeepLSD CUDA device is unavailable")
        self.torch = torch
        self.device = device
        self.lock = threading.Lock()
        self.model = DeepLSD(
            {
                "detect_lines": True,
                "sharpen": True,
                "line_detection_params": {
                    "merge": False,
                    "optimize": False,
                    "filtering": True,
                },
            }
        )
        # The official legacy checkpoint also stores OmegaConf metadata.
        # Allow only these known types; never disable weights_only loading.
        from collections import defaultdict
        from typing import Any
        from omegaconf import DictConfig, ListConfig
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import AnyNode

        with torch.serialization.safe_globals(
            [
                DictConfig,
                ListConfig,
                ContainerMetadata,
                Metadata,
                AnyNode,
                Any,
                defaultdict,
                list,
                dict,
                int,
            ]
        ):
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights["model"])
        self.model = self.model.to(device).eval()

    def predict(self, image):
        """Return measured line segments; semantic numbering happens later."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        tensor = (
            self.torch.from_numpy(gray.copy())[None, None].to(
                device=self.device, dtype=self.torch.float32
            )
            / 255
        )
        with self.lock, self.torch.inference_mode():
            output = self.model({"image": tensor})["lines"][0]
        if hasattr(output, "detach"):
            output = output.detach().cpu().numpy()
        lines = np.asarray(output, dtype=float).reshape(-1, 2, 2)
        if not np.isfinite(lines).all():
            raise RuntimeError("DeepLSD returned nonfinite line coordinates")
        return lines


def _file_key(path):
    """Invalidate cached models when a checkpoint or its metadata changes."""
    resolved = Path(path).expanduser().resolve()
    stamp = resolved.stat().st_mtime_ns if resolved.is_file() else 0
    return str(resolved), stamp


@lru_cache(maxsize=4)
def _cached_segmenter(path, stamp, metadata_stamp, role, device):
    return OnnxTubeSegmenter(path, role, device)


@lru_cache(maxsize=2)
def _cached_lines(path, stamp, repo, device):
    return DeepLSDLineDetector(path, repo, device)


def segmentation_model(settings, role):
    """Select one camera-specific segmentation checkpoint."""
    path, stamp = _file_key(
        settings.get(f"{role}_model") or f"learning_models/placement/{role}_tube.onnx"
    )
    _, metadata_stamp = _file_key(Path(path).with_suffix(".json"))
    return _cached_segmenter(
        path, stamp, metadata_stamp, role, settings.get("device", "cpu")
    )


def line_model(settings):
    """Select the shared official line detector."""
    path, stamp = _file_key(
        settings.get("deeplsd_checkpoint")
        or "learning_models/pretrained/deeplsd_md.tar"
    )
    repo = settings.get("deeplsd_repo") or "learning_models/vendor/DeepLSD"
    return _cached_lines(
        path, stamp, repo, settings.get("grid_device", settings.get("device", "cpu"))
    )


def visible_segments(segments, occlusion, *, minimum_length=16):
    """Split measured lines at occluders; never draw a line through a mask."""
    height, width = occlusion.shape
    result = []
    for start, end in np.asarray(segments, float).reshape(-1, 2, 2):
        count = max(2, int(np.ceil(np.linalg.norm(end - start))) + 1)
        if count > 4 * (height + width):
            raise RuntimeError("DeepLSD segment exceeds the image bounds")
        points = start + np.linspace(0, 1, count)[:, None] * (end - start)
        pixels = np.rint(points).astype(int)
        inside = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        valid = inside.copy()
        valid[inside] &= occlusion[pixels[inside, 1], pixels[inside, 0]] == 0
        changes = np.diff(np.pad(valid.astype(np.int8), (1, 1)))
        for lo, hi in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            if np.linalg.norm(points[hi - 1] - points[lo]) >= minimum_length:
                result.append([points[lo], points[hi - 1]])
    return np.asarray(result, float).reshape(-1, 2, 2)


def segment_evidence(segments, shape, *, thickness=7):
    """Rasterize a local search corridor around already visible segments."""
    result = np.zeros(shape[:2], np.uint8)
    for start, end in np.asarray(segments, float).reshape(-1, 2, 2):
        cv2.line(
            result,
            tuple(np.rint(start).astype(int)),
            tuple(np.rint(end).astype(int)),
            255,
            thickness,
            cv2.LINE_8,
        )
    return result


def placement_proposal(image, settings, role, diagnostics):
    """Produce bounded proposals for the unchanged placement geometry gates."""
    started = time.perf_counter()
    if role in settings.get("preflight_errors", {}):
        raise RuntimeError(settings["preflight_errors"][role])
    result = {}
    occlusion = np.zeros(image.shape[:2], np.uint8)
    if settings.get("tube_backend", "unet") == "unet":
        prediction = segmentation_model(settings, role).predict(image)
        if prediction.confidence < float(settings.get("min_confidence", 0.8)):
            raise RuntimeError(
                f"{role} placement tube confidence is too low: {prediction.confidence:.3f}"
            )
        occlusion = cv2.bitwise_or(prediction.tube_mask, prediction.gripper_mask)
        result["_placement_tube_mask"] = prediction.tube_mask
        diagnostics.update(
            tube_confidence=prediction.confidence,
            tube_pixels=int(np.count_nonzero(prediction.tube_mask)),
            gripper_pixels=int(np.count_nonzero(prediction.gripper_mask)),
        )
    else:
        x0, y0, x1, y1 = scaled_roi(DEFAULT_ROIS[role], image.shape)
        occlusion[y0:y1, x0:x1] = (
            cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 90
        ).astype(np.uint8) * 255
    if settings.get("grid_backend", "traditional") == "deeplsd":
        # The extra proposal mask belongs to the line-network backend.
        # Traditional grid detection owns its measured tube/gripper mask;
        # masking every rack cap here can erase directly observed slot walls.
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        red = (((hsv[..., 0] < 16) | (hsv[..., 0] > 164)) & (hsv[..., 1] > 80)).astype(
            np.uint8
        ) * 255
        occlusion = cv2.dilate(
            cv2.bitwise_or(occlusion, red), np.ones((9, 9), np.uint8)
        )
        result["_placement_occlusion_mask"] = occlusion
        segments = visible_segments(line_model(settings).predict(image), occlusion)
        result["_placement_grid_segments"] = segments
        # Both line families remain in diagnostics. The servo consumes only
        # the calibrated physical family; it never changes its motion axes.
        diagnostics["visible_grid_segments_px"] = segments.tolist()
        diagnostics["visible_grid_segment_count"] = len(segments)
        difference = segments[:, 1] - segments[:, 0]
        vertical = np.abs(difference[:, 1]) >= 2.2 * np.maximum(
            np.abs(difference[:, 0]), 1
        )
        horizontal = np.abs(difference[:, 0]) >= 2.2 * np.maximum(
            np.abs(difference[:, 1]), 1
        )
        diagnostics["grid_line_families_px"] = {
            "vertical": segments[vertical].tolist(),
            "horizontal": segments[horizontal].tolist(),
            "oblique": segments[~(vertical | horizontal)].tolist(),
        }
    elapsed_ms = 1000 * (time.perf_counter() - started)
    diagnostics.update(
        camera_role=role,
        tube_backend=settings.get("tube_backend", "unet"),
        inference_ms=elapsed_ms,
        grid_backend=settings.get("grid_backend", "traditional"),
        grid_occlusion_source=(
            "line_proposal"
            if settings.get("grid_backend", "traditional") == "deeplsd"
            else "existing_detector"
        ),
        grid_device=settings.get("grid_device", settings.get("device", "cpu")),
    )
    if elapsed_ms > float(settings.get("max_inference_ms", 200)):
        raise RuntimeError(
            f"{role} placement inference exceeded its deadline: {elapsed_ms:.1f} ms"
        )
    return result


def refine_tube_mask(gray, mask, *, radius=3):
    """Refine straight mask sides with local gradients, preserving its end."""
    result = mask.copy()
    gradient = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0.7), cv2.CV_32F, 1, 0)
    height, width = mask.shape
    for y in range(1, height - 1):
        xs = np.flatnonzero(mask[y])
        if len(xs) < 8 or np.any(np.diff(xs) > 1):
            continue
        left, right = int(xs[0]), int(xs[-1])
        # A rounded end has rapidly changing width; keep its measured mask.
        neighbours = [np.count_nonzero(mask[row]) for row in (y - 1, y + 1)]
        if max(abs(value - len(xs)) for value in neighbours) > 3:
            continue
        refined = []
        for border in (left, right):
            lo, hi = max(1, border - radius), min(width - 1, border + radius + 1)
            values = np.abs(gradient[y, lo:hi])
            refined.append(
                lo + int(values.argmax())
                if values.size and values.max() >= 20
                else border
            )
        if refined[1] - refined[0] < 6:
            continue
        result[y] = 0
        result[y, refined[0] : refined[1] + 1] = 255
    return result


def measure_segmented_wrist_tip(
    gray, mask, config, previous_x, diagnostics, previous_edges=None
):
    """Fit a visible tube silhouette while retaining wrist identity limits."""
    from .wrist_gray_tip import measure_gray_tip

    # Use the original calibrated ROI, bands, centre/width/slope gates and
    # actual image-gradient refinement. Only the silhouette source changes.
    return measure_gray_tip(
        gray,
        config,
        previous_x,
        diagnostics,
        previous_edges=previous_edges,
        silhouette_mask=mask,
    )


def dispatch_placement_detection(image, config, role, diagnostics, detector):
    """Run the same geometric detector with classical or learned candidates."""
    settings = config.get("_placement_perception") or {}
    mode = settings.get("mode", "traditional")
    if mode == "traditional":
        return detector(config, diagnostics)
    started = time.perf_counter()
    details = {"mode": mode, "status": "unknown", "used_for_control": False}

    def check_processing_age():
        elapsed = 1000 * (time.perf_counter() - started)
        details["processing_ms"] = elapsed
        if elapsed > float(settings.get("max_inference_ms", 200)):
            details["control_observation_rejected"] = "processing_deadline"
            raise RuntimeError(
                f"{role} placement observation exceeded its processing deadline: {elapsed:.1f} ms"
            )

    def learned():
        proposal = placement_proposal(image, settings, role, details)
        effective = dict(config, **proposal)
        candidate_diagnostics = diagnostics if mode == "learned" else {}
        try:
            observation = detector(effective, candidate_diagnostics)
        finally:
            if mode == "shadow":
                details["candidate_geometry"] = {
                    key: value
                    for key, value in candidate_diagnostics.items()
                    if key not in ("red_mask", "canny_edges")
                }
        details.update(
            status="accepted",
            used_for_control=mode == "learned",
            tube_center_px=list(observation.tube_center),
        )
        if mode == "shadow" and is_dataclass(observation):
            details["candidate_observation"] = asdict(observation)
        if role == "wrist":
            details.update(
                target_px=observation.target_x,
                error_px=observation.column_error_px,
                boundaries_px=[
                    observation.left_boundary_x,
                    observation.right_boundary_x,
                ],
            )
        else:
            details.update(
                target_px=list(observation.target_center),
                error_px=observation.row_error_px,
                boundaries=observation.slot_divider_lines,
            )
        return observation

    if mode == "learned":
        try:
            observation = learned()
            check_processing_age()
            return observation
        except Exception as error:
            details.update(status="rejected", reason=str(error), used_for_control=False)
            raise RuntimeError(
                f"{role} learned placement detection failed: {error}"
            ) from error
        finally:
            diagnostics["learned_perception"] = details
    if mode != "shadow":
        raise RuntimeError(f"invalid placement perception mode: {mode}")
    classical = None
    try:
        classical = detector(config, diagnostics)
    finally:
        try:
            candidate = learned()
            if classical is not None:
                details["difference_from_classical_px"] = (
                    np.asarray(candidate.tube_center) - classical.tube_center
                ).tolist()
        except Exception as error:
            details.update(status="rejected", reason=str(error))
        diagnostics["learned_perception"] = details
    # A slow shadow computation cannot return an old classical observation
    # to the motion loop. Its candidate still never determines correction.
    check_processing_age()
    return classical
