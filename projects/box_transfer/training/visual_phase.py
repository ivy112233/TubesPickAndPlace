"""Use the ResNet maps entering ACT's per-camera projection in the same forward pass."""
import torch
from torch import nn

from template_act import TemplateACT


def act_with_maps(act, q, images, cameras):
    """ACT uses the same input_proj once per view in camera_names order."""
    views = tuple(act.model.camera_names)
    if not cameras or len(set(cameras)) != len(cameras) or not set(cameras) <= set(views):
        raise ValueError("Invalid phase camera list")
    maps = []

    def capture(module, args):
        maps.append(args[0].detach())

    handle = act.model.input_proj.register_forward_pre_hook(capture)
    try:
        raw = act(q, images)
    finally:
        handle.remove()
    if len(maps) != len(views) or len(views) != images.shape[1]:
        raise RuntimeError("Expected one ACT backbone map per camera")
    return raw, torch.stack([maps[views.index(name)] for name in cameras], dim=1)


class VisualPhaseHead(nn.Module):
    """Per-frame phase forecasts. Preserve cell locations until the spatial projection."""
    def __init__(self, cameras, use_actions, grid, state_dim, axes, horizon, classes):
        super().__init__()
        self.cameras = tuple(cameras)
        self.use_actions = use_actions
        self.grid = tuple(grid)
        self.horizon = horizon
        self.classes = classes
        if (len(set(cameras)) != len(cameras) or type(use_actions) is not bool
                or len(grid) != 3 or any(type(x) is not int or x <= 0 for x in grid)):
            raise ValueError("Invalid visual phase configuration")
        inputs = state_dim + (3*axes if use_actions else 0)
        if self.cameras:
            channels, rows, cols = grid
            self.encoder = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 16), nn.SiLU(),
                                         nn.Flatten(1), nn.Dropout(.15),
                                         nn.Linear(len(cameras)*rows*cols*16, 64), nn.LayerNorm(64), nn.SiLU())
            inputs += 64
        self.classifier = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(),
                                        nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, horizon*classes))

    def forward(self, q, raw, visual):
        context = [q]
        if self.use_actions:
            context.append(raw[:, [0, (self.horizon-1)//2, -1]].flatten(1))
        if self.cameras:
            if visual is None or visual.shape != (len(q), len(self.cameras), *self.grid):
                raise ValueError("Missing or incompatible per-camera backbone maps")
            # Match the half-precision frozen cache at inference as well.
            context.append(self.encoder(visual.half().float().movedim(2, -1)))
        elif visual is not None:
            raise ValueError("Unexpected camera maps in the nonvisual ablation")
        return self.classifier(torch.cat(context, dim=1)).view(len(q), self.horizon, self.classes)


class VisualTemplateACT(TemplateACT):
    def __init__(self, act, spec, *, vision, **kwargs):
        super().__init__(act, spec, **kwargs)
        self.phase_head = VisualPhaseHead(**vision, state_dim=kwargs["state_dim"], axes=len(self.axes),
                                         horizon=kwargs["horizon"], classes=len(self.phases))
        if not set(self.phase_head.cameras) <= set(act.model.camera_names):
            raise ValueError("Unknown ACT camera")

    def phase_logits(self, q, raw, goal, local, visual):
        return self.phase_head(q, raw, visual)

    def outputs(self, q, images, *, enabled_goals=None):
        if self.phase_head.cameras:
            raw, maps = act_with_maps(self.act, q, images, self.phase_head.cameras)
        else:
            raw, maps = self.act(q, images), None
        return self.decode(q, raw, self.features(images), enabled_goals=enabled_goals, visual=maps)
