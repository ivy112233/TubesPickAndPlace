"""Train and export a small U-Net from reviewed placement masks.

This module imports PyTorch only when explicitly used. Runtime placement
requires ONNX Runtime; the traditional GUI does not need either dependency.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .placement_dataset import load_manifest, read_record, sha256_file
from .placement_perception import CLASSES, SCHEMA, scaled_roi


class ConvBlock(nn.Sequential):
    """Two spatial convolutions with batch-independent normalization."""

    def __init__(self, inputs, outputs):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(4, outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(4, outputs),
            nn.ReLU(inplace=True),
        )


class SmallTubeUNet(nn.Module):
    """Three-level high-resolution decoder for background/tube/gripper."""

    def __init__(self, base_channels=16):
        super().__init__()
        b = int(base_channels)
        self.down1 = ConvBlock(3, b)
        self.down2 = ConvBlock(b, 2 * b)
        self.down3 = ConvBlock(2 * b, 4 * b)
        self.bottom = ConvBlock(4 * b, 8 * b)
        self.up3 = ConvBlock(12 * b, 4 * b)
        self.up2 = ConvBlock(6 * b, 2 * b)
        self.up1 = ConvBlock(3 * b, b)
        self.output = nn.Conv2d(b, 3, 1)

    def forward(self, image):
        """Return logits; export wraps them in a normalized softmax."""
        first = self.down1(image)
        second = self.down2(F.max_pool2d(first, 2))
        third = self.down3(F.max_pool2d(second, 2))
        bottom = self.bottom(F.max_pool2d(third, 2))
        third_up = self.up3(
            torch.cat(
                (
                    F.interpolate(
                        bottom,
                        size=third.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    ),
                    third,
                ),
                1,
            )
        )
        second_up = self.up2(
            torch.cat(
                (
                    F.interpolate(
                        third_up,
                        size=second.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    ),
                    second,
                ),
                1,
            )
        )
        first_up = self.up1(
            torch.cat(
                (
                    F.interpolate(
                        second_up,
                        size=first.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    ),
                    first,
                ),
                1,
            )
        )
        return self.output(first_up)


class MaskDataset(Dataset):
    """Keep split membership immutable while augmenting original crops."""

    def __init__(
        self, manifest_path, role, split, size, *, augment=False, allow_pseudo=False
    ):
        self.path = Path(manifest_path)
        self.manifest = load_manifest(self.path)
        self.records = [
            record
            for record in self.manifest["records"]
            if record["camera_role"] == role
            and record["split"] == split
            and (
                record.get("status") == "reviewed"
                or (
                    split == "train"
                    and allow_pseudo
                    and record.get("status") == "pseudo"
                )
            )
        ]
        self.size, self.augment = tuple(size), augment
        self.cache = []
        for record in self.records:
            image, labels = read_record(record, self.path, require_mask=True)
            x0, y0, x1, y1 = scaled_roi(record["roi_xyxy_640x480"], image.shape)
            self.cache.append(
                (
                    cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB),
                    labels[y0:y1, x0:x1],
                )
            )
        if not self.records:
            raise ValueError(
                f"no reviewed {role} {split} masks; annotate the independent split first"
            )
        self.roi = self.records[0]["roi_xyxy_640x480"]
        if any(record["roi_xyxy_640x480"] != self.roi for record in self.records):
            raise ValueError(
                "one segmentation model requires one consistent reference ROI"
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image, labels = (value.copy() for value in self.cache[index])
        image = cv2.resize(image, self.size[::-1], interpolation=cv2.INTER_LINEAR)
        labels = cv2.resize(labels, self.size[::-1], interpolation=cv2.INTER_NEAREST)
        if self.augment:
            height, width = labels.shape
            transform = cv2.getRotationMatrix2D(
                (width / 2, height / 2),
                random.uniform(-4, 4),
                random.uniform(0.95, 1.05),
            )
            transform[:, 2] += [
                random.uniform(-0.035, 0.035) * width,
                random.uniform(-0.035, 0.035) * height,
            ]
            image = cv2.warpAffine(
                image, transform, (width, height), borderMode=cv2.BORDER_REFLECT_101
            )
            labels = cv2.warpAffine(
                labels,
                transform,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )
            image = np.clip(
                image.astype(float) * random.uniform(0.75, 1.25)
                + random.uniform(-12, 12),
                0,
                255,
            ).astype(np.uint8)
            if random.random() < 0.2:
                image = cv2.GaussianBlur(image, (3, 3), 0.6)
        weight = 0.25 if self.records[index].get("status") == "pseudo" else 1.0
        return (
            torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255,
            torch.from_numpy(labels.astype(np.int64)),
            torch.tensor(weight),
        )


def segmentation_loss(logits, labels, weights):
    """Weight scarce foreground and borders; ignore uncertain labeled pixels."""
    valid = labels != 255
    safe = labels.clamp(max=2)
    one_hot = F.one_hot(safe, 3).permute(0, 3, 1, 2).float() * valid[:, None]
    # Tube/gripper borders occupy a small fraction of a crop. They receive
    # extra supervision rather than being hidden by background accuracy.
    tube = one_hot[:, 1:2]
    border = (
        F.max_pool2d(tube, 3, stride=1, padding=1)
        + F.max_pool2d(-tube, 3, stride=1, padding=1)
    ).squeeze(1)
    cross_entropy = F.cross_entropy(
        logits,
        labels,
        ignore_index=255,
        weight=logits.new_tensor([1, 3, 2]),
        reduction="none",
    )
    pixel_loss = (cross_entropy * (1 + 2 * border) * valid).sum((1, 2)) / valid.sum(
        (1, 2)
    ).clamp(min=1)
    probabilities = logits.softmax(1) * valid[:, None]
    intersection = (probabilities * one_hot).sum((2, 3))
    denominator = probabilities.sum((2, 3)) + one_hot.sum((2, 3))
    dice_loss = 1 - ((2 * intersection + 1) / (denominator + 1))[:, 1:].mean(1)
    return ((pixel_loss + dice_loss) * weights).sum() / weights.sum().clamp(min=0.01)


def evaluate_masks(model, dataset, device):
    """Measure foreground IoU on reviewed, independent validation masks."""
    intersection = np.zeros(3)
    union = np.zeros(3)
    model.eval()
    with torch.inference_mode():
        for images, labels, _ in DataLoader(dataset, batch_size=1, shuffle=False):
            prediction = model(images.to(device)).argmax(1).cpu().numpy()
            target = labels.numpy()
            valid = target != 255
            for index in range(3):
                first, second = (prediction == index) & valid, (target == index) & valid
                intersection[index] += np.count_nonzero(first & second)
                union[index] += np.count_nonzero(first | second)
    ious = intersection / np.maximum(union, 1)
    return {
        "tube_iou": float(ious[1]),
        "gripper_iou": float(ious[2]),
        "frames": len(dataset),
        "complete_runs": sorted({item["run_id"] for item in dataset.records}),
    }


def train_segmenter(arguments):
    """Select checkpoints using validation only; reserve test runs for replay."""
    output = Path(arguments.output).resolve()
    if (output / "best.pt").exists():
        raise ValueError(
            "training output already contains a checkpoint; choose a new output directory"
        )
    if (
        arguments.epochs < 1
        or arguments.batch_size < 1
        or not np.isfinite(arguments.learning_rate)
        or arguments.learning_rate <= 0
    ):
        raise ValueError(
            "training epochs, batch size and learning rate must be positive"
        )
    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training CUDA device is unavailable")
    size = tuple(arguments.input_size)
    if len(size) != 2 or any(x < 32 or x > 1024 or x % 8 for x in size):
        raise ValueError("input dimensions must be multiples of 8 in 32..1024")
    training = MaskDataset(
        arguments.manifest,
        arguments.camera,
        "train",
        size,
        augment=True,
        allow_pseudo=arguments.allow_pseudo,
    )
    validation = MaskDataset(arguments.manifest, arguments.camera, "val", size)
    if training.roi != validation.roi:
        raise ValueError("train/validation crop contracts differ")
    serials = {
        str(item["camera_serial"])
        for item in training.records + validation.records
        if item.get("camera_serial") is not None
    }
    model = SmallTubeUNet().to(arguments.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=arguments.learning_rate, weight_decay=0.0001
    )
    loader = DataLoader(
        training, batch_size=arguments.batch_size, shuffle=True, num_workers=0
    )
    output.mkdir(parents=True, exist_ok=True)
    best, best_weights, history = -1, None, []
    for epoch in range(arguments.epochs):
        model.train()
        losses = []
        for image, labels, weights in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(
                model(image.to(arguments.device)),
                labels.to(arguments.device),
                weights.to(arguments.device),
            )
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite segmentation loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate_masks(model, validation, arguments.device)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), **metrics})
        print(json.dumps(history[-1]), flush=True)
        if metrics["tube_iou"] > best:
            best = metrics["tube_iou"]
            best_weights = copy.deepcopy(
                {name: value.cpu() for name, value in model.state_dict().items()}
            )
            torch.save(
                {
                    "schema": SCHEMA,
                    "architecture": "small_unet_v1",
                    "state_dict": best_weights,
                    "camera_role": arguments.camera,
                    "classes": CLASSES,
                    "camera_serial": next(iter(serials)) if serials else None,
                    "input_size_hw": list(size),
                    "roi_xyxy_640x480": training.roi,
                    "manifest_sha256": sha256_file(arguments.manifest),
                    "train_runs": sorted({item["run_id"] for item in training.records}),
                    "validation_metrics": metrics,
                    "seed": arguments.seed,
                    "pseudo_weight": 0.25,
                    "hardware_validated": False,
                },
                output / "best.pt",
            )
        (output / "history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
    return output / "best.pt"


class ProbabilityModel(nn.Module):
    """Explicit ONNX output contract: normalized three-class probabilities."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image).softmax(1)


def export_segmenter(checkpoint, output):
    """Export matching weights/metadata and check numerical ONNX parity."""
    import onnxruntime as ort

    checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("schema") != SCHEMA
        or checkpoint.get("architecture") != "small_unet_v1"
    ):
        raise ValueError("unsupported placement segmentation checkpoint")
    output = Path(output).resolve()
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("export destination exists; choose a new path")
    model = SmallTubeUNet()
    model.load_state_dict(checkpoint["state_dict"])
    model = ProbabilityModel(model).eval()
    generator = torch.Generator().manual_seed(17)
    example = torch.rand((1, 3, *checkpoint["input_size_hw"]), generator=generator)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        example,
        str(output),
        input_names=["image"],
        output_names=["probabilities"],
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    actual = session.run(["probabilities"], {"image": example.numpy()})[0]
    with torch.inference_mode():
        expected = model(example).numpy()
    if not np.allclose(actual, expected, atol=1e-4, rtol=1e-3):
        output.unlink()
        raise RuntimeError("placement ONNX export failed numerical parity")
    metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    metadata.update(
        input_encoding="rgb_float_0_1",
        output_name="probabilities",
        onnx_sha256=sha256_file(output),
        export_max_abs_error=float(np.max(np.abs(actual - expected))),
        runtime_geometry_required=True,
    )
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return output
