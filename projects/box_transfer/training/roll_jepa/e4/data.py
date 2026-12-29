"""Validate and join causal D455 measurements with the existing wrist and feedback streams."""
import json
from pathlib import Path

import numpy as np
import torch

from train_placement import normalized_goal_center
from ..inputs import WEIGHTS_SHA
from ..model import Policy
from ..prepare import SOURCES, sha256
from .cache import sources
from .features import DIM, encode, geometry


def expand(policy: Policy):
    """Keep shared E2 initialization and add zero-initialized geometry columns."""
    layer = policy.state[0]
    layer.weight = torch.nn.Parameter(torch.nn.functional.pad(layer.weight.detach(), (0, DIM)))
    layer.in_features += DIM
    return policy


def manifest_path(run, task):
    return Path(run)/"cache"/task/"manifest.json"


def index(run, task):
    path = manifest_path(run, task)
    meta = json.loads(path.read_text())
    if (meta["task"] != task or meta["sources"] != sources() or
            meta["held"] != SOURCES[task][1] or meta["audit_sha256"] != SOURCES[task][2] or
            meta["weights_sha256"] != WEIGHTS_SHA or
            meta["calibration_sha256"] != sha256(path.parents[1]/"calibration.json") or
            [r["trial"] for r in meta["episodes"]] != list(range(1,51))):
        raise ValueError("Unknown camera preprocessing")
    return meta["episodes"]


def read(run, task, trial, meta):
    folder = manifest_path(run, task).parent
    rec = meta[trial-1]
    box, vision = (folder/f"{trial:02d}.{ext}" for ext in ("npz", "pt"))
    if rec["tracks_sha256"] != sha256(box) or rec["visual_sha256"] != sha256(vision):
        raise ValueError("Corrupt D455 cache")
    with np.load(box, allow_pickle=False) as data:
        prompt, tracks = data["prompt"], data["tracks"]
    visual = torch.load(vision, weights_only=True, map_location="cpu")
    n = rec["frames"]
    if (visual.shape != (n,20,256) or tracks.shape != (n,6) or
            prompt.tolist() != rec["prompt"] or not torch.isfinite(visual).all()):
        raise ValueError("Malformed D455 data")
    uv = torch.as_tensor(normalized_goal_center(prompt, (640,480)), dtype=torch.float32)
    return visual, uv.expand(n,2), geometry(task, prompt, tracks)


def replace(run, task, ids, data, stats):
    """Replace all old D455 inputs. No trajectory post-action goal is retained."""
    meta = index(run, task)
    offset, centers, extra = 0, [], []
    for trial in ids:
        visual, uv, geo = read(run, task, trial, meta)
        data["x"][offset:offset+len(uv),0] = visual.to(data["x"].device)
        centers.append(uv)
        extra.append(torch.from_numpy(encode(geo, "E4-C")))
        offset += len(uv)
    if offset != len(data["state"]):
        raise ValueError("D455 and control lengths differ")
    centers = torch.cat(centers)
    mean, scale = centers.mean(0), centers.std(0, unbiased=False).clamp_min(1e-5)
    stats["state_mean"][10:12], stats["state_std"][10:12] = mean, scale
    stats["state_mean"] = torch.cat([stats["state_mean"], torch.zeros(DIM)])
    stats["state_std"] = torch.cat([stats["state_std"], torch.ones(DIM)])
    device = data["state"].device
    data["state"][:,10:12] = ((centers-mean)/scale).to(device)
    return torch.cat(extra).to(device)
