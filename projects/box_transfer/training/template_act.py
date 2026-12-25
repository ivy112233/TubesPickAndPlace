"""Task-independent, phase-routed residuals on a frozen chunk policy."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def names(values, field):
    if (not isinstance(values, (list, tuple)) or not values
            or not all(isinstance(x, str) and x.strip() for x in values)
            or len(values) != len(set(values))):
        raise ValueError(f"Expected unique, nonempty {field}")
    return tuple(values)


def parse_template(spec, axes, horizon):
    if (not isinstance(spec, dict) or set(spec) != {"version", "goals", "confidence", "lookahead", "phases"}
            or spec["version"] != 1):
        raise ValueError("Unknown template version or keys")
    goals = names(spec["goals"], "goals")
    phases = spec["phases"]
    if not isinstance(phases, list) or not all(isinstance(p, dict) for p in phases):
        raise ValueError("Expected a list of phases")
    labels = names([p.get("name") for p in phases], "phases")
    threshold, ahead = spec["confidence"], spec["lookahead"]
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("Invalid confidence")
    if type(ahead) is not int or not 0 <= ahead < horizon:
        raise ValueError("Invalid lookahead")
    routes = torch.zeros(len(labels), len(axes), len(goals), dtype=torch.bool)
    for i, p in enumerate(phases):
        mapping = p.get("residual", p.get("routes", {}))
        if (set(p) - {"name", "routes", "residual"} or not isinstance(mapping, dict)
                or ("residual" in p and ("routes" in p or not mapping))):
            raise ValueError(f"Invalid phase {labels[i]}")
        for axis, sources in mapping.items():
            if axis not in axes:
                raise ValueError(f"Unknown axis {axis}")
            if "residual" in p and sources == []:
                continue  # Explicit bias-only residual for this axis.
            for source in names(sources, "route sources"):
                if source not in goals:
                    raise ValueError(f"Unknown route {source} -> {axis}")
                routes[i, axes.index(axis), goals.index(source)] = True
    return goals, labels, routes


class TemplateACT(nn.Module):
    """The adapter supplies action order, observation features and a frozen policy."""

    def __init__(self, act, spec, *, axes, state_dim, feature_dim, horizon, features):
        super().__init__()
        self.axes = names(axes, "axes")
        self.goals, self.phases, routes = parse_template(spec, self.axes, horizon)
        self.register_buffer("routes", routes, persistent=False)
        self.threshold, self.lookahead = spec["confidence"], spec["lookahead"]
        self.act = act.requires_grad_(False).eval()
        self.features = features
        self.register_buffer("time", torch.arange(1, horizon+1).view(1, -1, 1) / horizon)
        self.goal = nn.Linear(feature_dim, len(self.goals))
        local_dim = state_dim + len(axes) + 1
        context_dim = 3 * len(axes) + len(self.goals)
        self.phase_head = nn.Sequential(nn.Linear(local_dim + context_dim, 128), nn.SiLU(),
                                        nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, len(self.phases)))
        self.local = nn.Sequential(nn.Linear(local_dim, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                   nn.Linear(96, len(axes) * (1 + len(self.goals))))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        self.extra = nn.ModuleDict()
        autonomous = torch.zeros(len(self.phases), len(self.axes), dtype=torch.bool)
        for i, phase in enumerate(spec["phases"]):
            if "residual" in phase:
                self.extra[str(i)] = deepcopy(self.local)
                for axis, sources in phase["residual"].items():
                    autonomous[i, self.axes.index(axis)] = not sources
        self.register_buffer("autonomous", autonomous, persistent=False)

    @property
    def model(self):
        return self.act.model

    def train(self, mode=True):
        super().train(mode)
        self.act.eval()
        return self

    def local_inputs(self, q, raw):
        return torch.cat((q[:, None].expand(-1, raw.size(1), -1), raw,
                          self.time.expand(len(q), -1, -1)), -1)

    def phase_logits(self, q, raw, goal, local, visual):
        if visual is not None:
            raise ValueError("Unexpected visual phase features")
        anchors = raw[:, [0, (raw.size(1)-1)//2, -1]].flatten(1)
        context = torch.cat((anchors, goal.detach()), -1)
        return self.phase_head(torch.cat((local, context[:, None].expand(-1, raw.size(1), -1)), -1))

    def heads(self, q, raw, features, *, labels=None, visual=None):
        goal = self.goal(features)
        local = self.local_inputs(q, raw)
        logits = self.phase_logits(q, raw, goal, local, visual)
        params = self.local(local)
        if self.extra:
            current = logits[:, 0].argmax(-1) if labels is None else labels[:, 0]
            for key, head in self.extra.items():
                params = torch.where((current == int(key))[:, None, None], head(local), params)
        params = params.unflatten(-1, (len(self.axes), 1 + len(self.goals)))
        return goal, params[..., 0], params[..., 1:], logits

    def route(self, phase, confidence=None, enabled_goals=None):
        """Only the uninterrupted prefix of the current phase may change. -100 is padding."""
        same = (phase == phase[:, :1]) & (phase >= 0)
        if confidence is not None:
            same &= confidence >= self.threshold
        prefix = same.int().cumprod(1).bool()
        if confidence is not None and self.lookahead:
            prefix = F.pad(prefix[:, self.lookahead:], (0, self.lookahead), value=False)
        index = phase[:, 0].clamp_min(0)
        links = self.routes[index]
        autonomous = self.autonomous[index]
        if enabled_goals is not None:
            if isinstance(enabled_goals, str) or set(enabled_goals) - set(self.goals):
                raise ValueError("Unknown enabled goals")
            links = links & links.new_tensor([name in enabled_goals for name in self.goals])
            if not enabled_goals:
                autonomous = torch.zeros_like(autonomous)
        mask = prefix[..., None] & (links.any(-1) | autonomous)[:, None]
        return links, mask

    @staticmethod
    def correct(raw, goal, bias, gain, links, mask):
        weights = gain.masked_fill(~links[:, None], 0)
        residual = bias + (weights * goal[:, None, None]).sum(-1)
        return torch.where(mask, raw + residual, raw)

    def decode(self, q, raw, features, *, enabled_goals=None, visual=None):
        goal, bias, gain, logits = self.heads(q, raw, features, visual=visual)
        confidence, phase = logits.softmax(-1).max(-1)
        links, mask = self.route(phase, confidence, enabled_goals)
        corrected = self.correct(raw, goal, bias, gain, links, mask)
        return corrected, goal, logits, dict(raw=raw, phase=phase, confidence=confidence, mask=mask)

    def outputs(self, q, images, *, enabled_goals=None):
        return self.decode(q, self.act(q, images), self.features(images), enabled_goals=enabled_goals)

    def forward(self, q, images, *, enabled_goals=None):
        if enabled_goals is not None and len(enabled_goals) == 0:
            return self.act(q, images)
        return self.outputs(q, images, enabled_goals=enabled_goals)[0]
