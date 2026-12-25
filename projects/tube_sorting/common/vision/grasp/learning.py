"""Supervised heatmap/DSNT training, export and held-out evaluation.

Training is an explicit offline command. Hardware paths never import torch here.
"""

from pathlib import Path
import hashlib
import json
import random

import cv2
import numpy as np

from .center import roi_bounds
from tube_sorting.common.recording.storage import atomic_json


SCHEMA = "piper-v4-keypoint-dataset-v1"


def load_dataset(path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    return validate_dataset(manifest, path.parent)


def validate_dataset(manifest, base):
    """Validate a complete merge before publishing it or starting training."""
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"Dataset requires schema {SCHEMA}")
    names = manifest["keypoints"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Semantic keypoint names must be unique and nonempty")
    if len(manifest["image_size"]) != 2 or min(manifest["image_size"]) < 2:
        raise ValueError("Invalid image dimensions")
    groups = {}
    for record in manifest["records"]:
        session = record["session_id"]
        split = record["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError("Dataset split must be train/validation/test")
        if session in groups and groups[session] != split:
            raise ValueError(f"Session leakage across splits: {session}")
        groups[session] = split
        if record.get("status") != "reviewed":
            raise ValueError(f"Review annotations before training: {record['image']}")
        if "reviewed_points" in record and not all(record["reviewed_points"]):
            raise ValueError(f"Review every semantic point before training: {record['image']}")
        if len(record["points_px"]) != len(manifest["keypoints"]):
            raise ValueError("Annotation keypoint count does not match schema")
        if len(record["visible"]) != len(manifest["keypoints"]):
            raise ValueError("Annotation visibility count does not match schema")
    # Session IDs alone cannot detect an image copied into another session.
    content_splits = {}
    for record in manifest["records"]:
        path = Path(base)/record["image"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if record.get("image_sha256") and record["image_sha256"] != digest:
            raise ValueError(f"Image changed since the annotation corpus was created: {record['image']}")
        if digest in content_splits and content_splits[digest] != record["split"]:
            raise ValueError(f"Image content leakage across splits: {record['image']}")
        content_splits[digest] = record["split"]
    return manifest


def make_model(keypoints=1, channels=16):
    import torch
    from torch import nn
    from torch.nn import functional as f

    class Block(nn.Sequential):
        def __init__(self, a, b):
            super().__init__(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(4, b), nn.ReLU(),
                             nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(4, b), nn.ReLU())

    class CenterNet(nn.Module):
        def __init__(self):
            super().__init__()
            b = channels
            self.first = Block(3, b)
            self.second = Block(b, 2*b)
            self.bottom = Block(2*b, 4*b)
            self.up2 = Block(6*b, 2*b)
            self.up1 = Block(3*b, b)
            self.heatmap = nn.Conv2d(b, keypoints, 1)
            self.rim = nn.Conv2d(b, 1, 1)
            self.visibility = nn.Linear(4*b, keypoints)

        def forward(self, image):
            a = self.first(image)
            b = self.second(f.max_pool2d(a, 2))
            c = self.bottom(f.max_pool2d(b, 2))
            d = self.up2(torch.cat([b, f.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False)], 1))
            e = self.up1(torch.cat([a, f.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False)], 1))
            return self.heatmap(e), self.rim(e), self.visibility(c.mean(dim=(-2, -1)))
    return CenterNet()


def dsnt(logits):
    import torch
    batch, keys, height, width = logits.shape
    probability = logits.flatten(2).softmax(-1)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height, device=logits.device),
                           torch.linspace(0, 1, width, device=logits.device), indexing="ij")
    return torch.stack([(probability*xx.flatten()).sum(-1),
                        (probability*yy.flatten()).sum(-1)], -1)


def make_dataset(path, manifest, split, size, *, augment=False):
    import torch
    from torch.utils.data import Dataset
    base = Path(path).resolve().parent

    class PointsDataset(Dataset):
        def __init__(self):
            self.records = [r for r in manifest["records"] if r["split"] == split]
            self.mouth = manifest["keypoints"] == ["mouth_center"]
            # Evaluate the same held-out image with five ROI acquisition errors.
            # A constant center prediction must not appear accurate just because
            # an annotation utility initialized the crop around the true point.
            self.offsets = [(0., 0.), (.2, 0.), (-.2, 0.), (0., .2), (0., -.2)]
            self.views = len(self.offsets) if self.mouth and not augment else 1

        def __len__(self):
            return len(self.records)*self.views

        def __getitem__(self, index):
            record = self.records[index//self.views]
            image = cv2.imread(str(base/record["image"]))
            if image is None:
                raise ValueError(f"Unreadable training image: {record['image']}")
            if list(image.shape[:2][::-1]) != manifest["image_size"]:
                raise ValueError("Dataset image dimensions do not match manifest")
            x0, y0, x1, y1 = map(int, record.get("roi_xyxy", [0, 0, image.shape[1], image.shape[0]]))
            if not 0 <= x0 < x1 <= image.shape[1] or not 0 <= y0 < y1 <= image.shape[0]:
                raise ValueError("ROI lies outside image")
            if self.mouth:
                width, height = x1-x0, y1-y0
                if augment:
                    scale = random.uniform(.85, 1.15)
                    offset = [random.uniform(-.2, .2) for _ in range(2)]
                else:
                    scale, offset = 1., self.offsets[index % self.views]
                cx, cy = (x0+x1)/2+width*offset[0], (y0+y1)/2+height*offset[1]
                x0, y0, x1, y1 = roi_bounds([cx, cy], round(min(width, height)*scale), image.shape)
            if min(x1-x0, y1-y0) < 2:
                raise ValueError("ROI must contain at least two pixels per axis")
            points = np.asarray(record["points_px"], np.float32)
            visible = np.asarray(record["visible"], np.float32)
            points = (points-[x0, y0])/[x1-x0-1, y1-y0-1]
            points[visible <= 0] = 0.
            if not np.isfinite(points).all():
                raise ValueError("Visible keypoint coordinates must be finite")
            outside = ((points < 0) | (points > 1)).any(axis=1)
            visible[outside] = 0.
            points[outside] = 0.
            crop = cv2.resize(image[y0:y1, x0:x1], (size, size))
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)/255.
            rim = np.zeros((size, size), np.float32)
            has_rim = 0.
            if record.get("rim_mask"):
                mask = cv2.imread(str(base/record["rim_mask"]), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != image.shape[:2]:
                    raise ValueError("Rim mask does not match the original image")
                rim = (cv2.resize(mask[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
                has_rim = 1.
            if augment:
                crop = np.clip(crop*random.uniform(.75, 1.25)+random.uniform(-.08, .08), 0, 1)
            return {"image": torch.from_numpy(crop.transpose(2, 0, 1).copy()),
                    "points": torch.tensor(points, dtype=torch.float32),
                    "visible": torch.from_numpy(visible), "rim": torch.from_numpy(rim[None]),
                    "has_rim": torch.tensor(has_rim),
                    "scale_px": torch.tensor([x1-x0-1, y1-y0-1], dtype=torch.float32)}
    return PointsDataset()


def model_loss(outputs, batch):
    import torch
    from torch.nn import functional as f
    logits, rim, visible = outputs
    points = dsnt(logits)
    valid = batch["visible"]
    denom = valid.sum().clamp(min=1)
    coordinates = (f.smooth_l1_loss(points, batch["points"], reduction="none").sum(-1)*valid).sum()/denom
    height, width = logits.shape[-2:]
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height, device=logits.device),
                           torch.linspace(0, 1, width, device=logits.device), indexing="ij")
    dx = xx[None, None]-batch["points"][..., 0, None, None]
    dy = yy[None, None]-batch["points"][..., 1, None, None]
    truth = torch.exp(-(dx*dx+dy*dy)/(2*.025**2)).flatten(2)
    truth = truth/truth.sum(-1, keepdim=True).clamp(min=1e-9)
    heat = (-(truth*logits.flatten(2).log_softmax(-1)).sum(-1)*valid).sum()/denom
    segmentation = f.binary_cross_entropy_with_logits(rim, batch["rim"], reduction="none").mean((1, 2, 3))
    segmentation = (segmentation*batch["has_rim"]).sum()/batch["has_rim"].sum().clamp(min=1)
    return 10*coordinates+heat+.2*segmentation+f.binary_cross_entropy_with_logits(visible, valid)


def evaluate_model(model, loader, device):
    import torch
    model.eval()
    errors = []
    accepted_errors = []
    visible_count = missed = false_visible = invisible_count = 0
    with torch.no_grad():
        for batch in loader:
            outputs = model(batch["image"].to(device))
            prediction = dsnt(outputs[0]).cpu()
            accepted = outputs[2].cpu().sigmoid() >= .5
            error = ((prediction-batch["points"])*batch["scale_px"][:, None, :]).norm(dim=-1)
            valid = batch["visible"] > 0
            errors.extend(error[valid].tolist())
            accepted_errors.extend(error[valid & accepted].tolist())
            visible_count += int(valid.sum())
            invisible_count += int((~valid).sum())
            missed += int((valid & ~accepted).sum())
            false_visible += int((~valid & accepted).sum())
    if not errors:
        raise ValueError("Evaluation split has no visible reviewed keypoints")
    return {"count": len(errors), "p50_px": float(np.percentile(errors, 50)),
            "p95_px": float(np.percentile(errors, 95)), "p99_px": float(np.percentile(errors, 99)),
            "within_3px": float(np.mean(np.asarray(errors) <= 3)),
            "visible_count": visible_count, "missed_visible_count": missed,
            "invisible_count": invisible_count, "false_visible_count": false_visible,
            "accepted_within_3px_per_visible": float(np.sum(np.asarray(accepted_errors) <= 3)/visible_count),
            "roi_views_per_image": loader.dataset.views}


def train(manifest_path, output, *, epochs=60, size=192, batch_size=16, device="cpu", channels=16):
    import torch
    from torch.utils.data import DataLoader
    if epochs < 1 or size < 16 or size % 4 or batch_size < 1:
        raise ValueError("Use positive epochs/batch size and an input size divisible by four")
    torch.manual_seed(4); random.seed(4); np.random.seed(4)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest = load_dataset(manifest_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty training output directory to preserve previous weights")
    output.mkdir(parents=True, exist_ok=True)
    datasets = {s: make_dataset(manifest_path, manifest, s, size, augment=s == "train")
                for s in ["train", "validation", "test"]}
    if any(len(d) == 0 for d in datasets.values()):
        raise ValueError("Reviewed, session-disjoint train/validation/test splits are required")
    loaders = {s: DataLoader(d, batch_size=batch_size, shuffle=s == "train") for s, d in datasets.items()}
    model = make_model(len(manifest["keypoints"]), channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = float("inf")
    history = []
    metadata = {"schema": "piper-v4-mouth-center-v1" if manifest["keypoints"] == ["mouth_center"] else "piper-v4-rack-keypoints-v1",
                "keypoints": manifest["keypoints"], "input_size": size,
                "image_size": manifest["image_size"], "channels": channels,
                "dataset_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
                "visibility_threshold": .5, "query_radius_px": 12.,
                "roi_training": "mouth translation +/-20 percent, scale 0.85..1.15; rack full image",
                "roi_evaluation": "mouth center plus four fixed 20 percent offsets; rack full image",
                "physical_validation": "not_performed"}
    for epoch in range(epochs):
        model.train(); losses = []
        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model_loss(model(batch["image"]), batch)
            loss.backward(); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate_model(model, loaders["validation"], device)
        history.append({"epoch": epoch+1, "loss": float(np.mean(losses)), **metrics})
        if metrics["p95_px"] < best:
            best = metrics["p95_px"]
            torch.save({"state_dict": model.state_dict(), "metadata": metadata}, output/"best.pt")
        atomic_json(output/"history.json", history)
    checkpoint = torch.load(output/"best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to("cpu").eval()
    report = evaluate_model(model, loaders["test"], "cpu")
    atomic_json(output/"test_metrics.json", report)
    export(output/"best.pt", output/"center.onnx")
    return report


def export(checkpoint_path, output):
    import torch
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    model = make_model(len(metadata["keypoints"]), metadata["channels"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    dummy = torch.zeros(1, 3, metadata["input_size"], metadata["input_size"])
    torch.onnx.export(model, dummy, str(output), input_names=["image"],
                      output_names=["heatmap_logits", "rim_logits", "visibility_logits"],
                      opset_version=17, dynamo=False)
    atomic_json(Path(output).with_suffix(".json"), metadata)
