"""Camera-conditioned residuals on a subset of existing template routes."""
import torch
from torch import nn

from template_act import names
from visual_phase import VisualTemplateACT


class VisualActionHead(nn.Module):
    """One shared spatial encoder, independent residual sequences per configured phase."""

    def __init__(self, grid, state_dim, horizon, count):
        super().__init__()
        channels, height, width = grid
        self.encode = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 12), nn.SiLU(),
                                    nn.Flatten(1), nn.Dropout(.1), nn.Linear(height*width*12, 32),
                                    nn.LayerNorm(32), nn.SiLU())
        self.branches = nn.ModuleList()
        for _ in range(count):
            mlp = nn.Sequential(nn.Linear(32+state_dim+1+horizon, 96), nn.SiLU(),
                                nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, horizon))
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)
            self.branches.append(mlp)
        self.register_buffer("scale", torch.ones(count, horizon))

    def forward(self, grid, q, goal, base, active):
        code = self.encode(grid.half().float().movedim(1, -1))
        x = torch.cat((code, q, goal[:, None], base), dim=1)
        changes = torch.stack([head(x) for head in self.branches], dim=1)
        return (changes.tanh()*self.scale).masked_fill(~active, 0).sum(1)


class VisualResidualACT(VisualTemplateACT):
    def __init__(self, act, spec, *, vision, residual, **kwargs):
        if not vision or set(residual) != {"camera", "phases", "axis", "goal"}:
            raise ValueError("Expected a visual phase model and camera, phases, axis, goal")
        super().__init__(act, spec, vision=vision, **kwargs)
        self.camera_index = self.phase_head.cameras.index(residual["camera"])
        self.axis = self.axes.index(residual["axis"])
        self.goal_index = self.goals.index(residual["goal"])
        self.selected = names(residual["phases"], "visual residual phases")
        indices = [self.phases.index(name) for name in self.selected]
        if not all(self.routes[i, self.axis, self.goal_index] for i in indices):
            raise ValueError("Visual correction must follow existing phase, axis and goal routes")
        self.register_buffer("selected_ids", torch.tensor(indices), persistent=False)
        self.visual_action = VisualActionHead(vision["grid"], kwargs["state_dim"],
                                             kwargs["horizon"], len(indices))

    def activation(self, info):
        phase = info["phase"][:, :1]
        return ((phase == self.selected_ids[None])[:, :, None]
                & info["mask"][:, None, :, self.axis])

    def decode(self, q, raw, features, *, enabled_goals=None, visual=None):
        base, goal, logits, info = super().decode(q, raw, features, enabled_goals=enabled_goals,
                                                  visual=visual)
        if enabled_goals is not None and self.goals[self.goal_index] not in enabled_goals:
            return base, goal, logits, info
        active = self.activation(info)
        delta = self.visual_action(visual[:, self.camera_index], q, goal[:, self.goal_index],
                                   base[..., self.axis], active)
        action = base.clone()
        action[..., self.axis] = torch.where(active.any(1), base[..., self.axis]+delta,
                                            base[..., self.axis])
        return action, goal, logits, dict(info, visual_delta=delta)


def continuous_prefix(phase, selected_ids):
    """Keep all steps until the first prediction outside the selected group."""
    inside = (phase[..., None] == selected_ids).any(-1)
    return inside.int().cumprod(1).bool()


class ContinuousResidualACT(VisualResidualACT):
    """Replace phase-specific residuals along one axis with one shared ACT correction."""

    def __init__(self, act, spec, *, vision, residual, **kwargs):
        settings = residual.copy()
        if settings.pop("continuous") is not True or type(settings.get("use_image")) is not bool:
            raise ValueError("Expected continuous mode and a boolean use_image")
        use_image = settings.pop("use_image")
        self.tcp_y_error = settings.pop("tcp_y_error", False)
        if self.tcp_y_error and (use_image or settings["axis"] != "y" or settings["goal"] != "D"):
            raise ValueError("V8-C requires the V8-A Y route")
        super().__init__(act, spec, vision=vision, residual=settings, **kwargs)
        self.use_image = use_image
        routed = (self.routes[:, self.axis].any(-1) | self.autonomous[:, self.axis]).nonzero().flatten()
        if (len(self.selected) < 2 or not torch.equal(routed, self.selected_ids.sort().values)
                or not (self.routes[:, self.axis].sum(-1) <= 1).all()):
            raise ValueError("Continuous correction requires exclusive routes for this axis")
        self.visual_action = VisualActionHead(vision["grid"], kwargs["state_dim"], kwargs["horizon"], 1)

    def activation(self, info):
        return continuous_prefix(info["phase"], self.selected_ids)[:, None]

    def forward(self, q, images, *, enabled_goals=None):
        if self.tcp_y_error and enabled_goals is not None and len(enabled_goals) == 0:
            return self.act(q[:, :-1], images)
        return super().forward(q, images, enabled_goals=enabled_goals)

    def outputs(self, q, images, *, enabled_goals=None):
        if not self.tcp_y_error:
            return super().outputs(q, images, enabled_goals=enabled_goals)
        from visual_phase import act_with_maps
        if q.ndim != 2 or q.size(1) != 8:
            raise ValueError("Expected seven state values and one signed TCP Y error")
        raw, maps = act_with_maps(self.act, q[:, :-1], images, self.phase_head.cameras)
        return self.decode(q[:, :-1], raw, self.features(images), enabled_goals=enabled_goals,
                           visual=maps, y_error=q[:, -1])

    def decode(self, q, raw, features, *, enabled_goals=None, visual=None, y_error=None):
        # Keep the frozen parent's other axes. Never add a second Y residual.
        base, goal, logits, info = VisualTemplateACT.decode(
            self, q, raw, features, enabled_goals=enabled_goals, visual=visual)
        if enabled_goals is not None and self.goals[self.goal_index] not in enabled_goals:
            return base, goal, logits, info
        active = self.activation(info)
        grid = visual[:, self.camera_index]
        if not self.use_image:
            grid = torch.zeros_like(grid)
        original = raw[..., self.axis]
        if self.tcp_y_error and (y_error is None or y_error.shape != (len(q),)):
            raise ValueError("Missing or misaligned TCP Y error")
        condition = y_error if self.tcp_y_error else goal[:, self.goal_index]
        delta = self.visual_action(grid, q, condition, original, active)
        action, mask = base.clone(), info["mask"].clone()
        mask[..., self.axis] = active[:, 0]
        action[..., self.axis] = torch.where(active[:, 0], original+delta, original)
        return action, goal, logits, dict(info, mask=mask, visual_delta=delta)
