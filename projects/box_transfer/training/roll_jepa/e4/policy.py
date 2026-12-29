"""Offline E4 causal replay. This module has no robot or camera interface."""
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch

from relative_tcp import SPEC
from train_placement import normalized_goal_center
from ..inference import ReplayPolicy
from ..inputs import HORIZON, INPUT_DIM, LAGS, SpatialFeatures, context
from ..model import Policy, WIDTH
from ..prepare import SOURCES, sha256
from .cache import DESIGN
from .data import expand, index, manifest_path, read
from .features import ACTIVE, DIM, encode, geometry, global_rgb, mark, target_box
from .tracker import Tracker


def check_pair(base, other):
    a, b = base.config, other.config
    for key in ("task", "seed", "variant", "train_trials", "validation_trials", "manifest_sha256",
                "batch", "peak_lr", "weight_decay", "block", "width", "events_sha256", "steps",
                "training_frames", "pairs", "near_switch", "selection", "backbone_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"E2 mismatch: {key}")
    for key in ("inference_parameters", "optimized_parameters"):
        if b[key] != a[key] + WIDTH*DIM:
            raise ValueError("Unexpected capacity change")
    for k, v in base.stats.items():
        right = other.stats[k]
        if k.startswith("state_"):
            ids = list(range(10)) + list(range(12, INPUT_DIM))
            v, right = v[ids], right[ids]
        if not torch.equal(v.cpu(), right.cpu()):
            raise ValueError(f"Normalization mismatch: {k}")
    for k, v in base.backbone.state_dict().items():
        if not torch.equal(v.cpu(), other.backbone.state_dict()[k].cpu()):
            raise ValueError("Backbone changed")


class Replay:
    from_features = ReplayPolicy.from_features

    def __init__(self, path, task, device="cpu"):
        path = Path(path)
        self.digest = sha256(path)
        if self.digest != json.loads(path.with_name("complete.json").read_text())["policy_sha256"]:
            raise ValueError("Corrupt E4 checkpoint")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        cfg = self.config = ck["config"]
        self.label = cfg["experiment"]
        self.task = task
        if (cfg["task"] != task or cfg["audit_sha256"] != SOURCES[task][2] or cfg["steps"] != 4000
                or cfg["action_spec"] != SPEC or cfg["horizon"] != HORIZON or cfg["fps"] != 30
                or tuple(cfg["lags"]) != LAGS or cfg["active"] != ACTIVE[self.label]
                or cfg["design_sha256"] != sha256(DESIGN)
                or any(sha256(DESIGN.parents[1]/k) != v for k,v in cfg["code"].items())):
            raise ValueError("E4 checkpoint contract changed")
        self.device = torch.device(device)
        self.stats = {k: v.to(device) for k,v in ck["stats"].items()}
        self.backbone = SpatialFeatures()
        self.backbone.load_state_dict(ck["backbone"])
        self.backbone.to(device=device, memory_format=torch.channels_last).eval()
        self.policy = expand(Policy())
        self.policy.load_state_dict(ck["policy"])
        if self.policy.state[0].weight[:, INPUT_DIM+ACTIVE[self.label]:].count_nonzero():
            raise ValueError("Inactive features have nonzero weights")
        self.policy.to(device).eval()

    def augment(self, states, geo):
        if states.ndim != 2 or states.shape[1] != INPUT_DIM:
            raise ValueError("Expected original unnormalized E2 state")
        return torch.cat([states, torch.from_numpy(encode(geo, self.label)).to(states.device)], dim=1)

    def episode(self, run, trial, ep):
        if sha256(manifest_path(run, self.task)) != self.config["camera_sha256"]:
            raise ValueError("Unexpected D455 cache")
        visual, uv, geo = read(run, self.task, trial, index(run, self.task))
        if "clean_sha256" in self.config:
            from .clean import original_geometry
            geo = original_geometry(run, self.task, trial, self.config["clean_sha256"])
        x, state = ep["x"].clone(), ep["state"].clone()
        x[:,0], state[:,10:12] = visual, uv
        return x, self.augment(state, geo)


class Stream:
    """Use one fresh instance per trial after E4 prompt lock. Advance once per control tick."""
    def __init__(self, task, prompt, *, clean=False):
        target_box(task, prompt)
        self.task, self.prompt = task, tuple(map(int, prompt))
        self.clean = clean
        if clean:
            from .clean_track import CleanTracker
            self.tracker = CleanTracker(task, self.prompt)
        else:
            self.tracker = Tracker(task, self.prompt)
        self.uv = normalized_goal_center(prompt, (640, 480))
        self.recent = deque(maxlen=5)
        self.feedback = deque(maxlen=max(LAGS)+1)

    def observe(self, raw_bgr, qpos):
        marked = mark(raw_bgr, self.prompt)
        self.recent.append(self.tracker.step(raw_bgr if self.clean else marked))
        qpos = np.asarray(qpos, np.float32)
        if qpos.shape != (7,) or not np.isfinite(qpos).all():
            raise ValueError("Expected 6 joints and jaw width")
        self.feedback.append(qpos.copy())
        geo = geometry(self.task, self.prompt, list(self.recent))
        return global_rgb(self.task, marked), {k:v[-1:] for k,v in geo.items()}

    @torch.inference_mode()
    def query(self, model, observation, wrist_rgb):
        if (model.task != self.task or self.clean != ("clean_sha256" in model.config)
                or wrist_rgb.shape != (120,160,3) or wrist_rgb.dtype != np.uint8):
            raise ValueError("Wrong task or wrist image")
        rgb, geo = observation
        state = torch.from_numpy(context(np.stack(self.feedback), self.uv)[-1:])
        state = model.augment(state, geo)
        x = model.backbone(torch.as_tensor(np.stack([rgb, wrist_rgb]), device=model.device))
        action = model.from_features(x.unsqueeze(0), state)[0][0].cpu().numpy()
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite output")
        return action  # raw, before width clipping, for offline comparisons only

    def step(self, model, raw_bgr, qpos, wrist_rgb):
        return self.query(model, self.observe(raw_bgr, qpos), wrist_rgb)
