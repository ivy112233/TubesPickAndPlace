"""An optional second-stage XYZ residual on the frozen white-table V8-C."""
import torch
from torch import nn


CONTACT = dict(version=1, phase="back_contact", axes=["x", "y", "z"],
               feature="signed_contact_error_mm", horizon=50)


class ContactHead(nn.Module):
    """Learn per-axis correction gains from the ACT chunk and signed distance."""
    def __init__(self, horizon):
        super().__init__()
        self.register_buffer("reach_mm", torch.ones(horizon, 1))
        self.register_buffer("time", torch.linspace(0., 1., horizon).view(1, horizon, 1))
        self.net = nn.Sequential(nn.Linear(7, 64), nn.SiLU(), nn.Linear(64, 64),
                                 nn.SiLU(), nn.Linear(64, 6))

    def forward(self, raw_mm, error_mm):
        # Each step is relative to the measured TCP at the start of this chunk.
        # At a large offset, use the distance covered in demonstrations at each
        # horizon, so the reference does not ask for a one-tick jump to contact.
        error = error_mm[:, None, :]
        norm = torch.linalg.vector_norm(error, dim=-1, keepdim=True)
        reference = error * (self.reach_mm / norm.clamp_min(1e-6)).clamp_max(1.)
        inputs = torch.cat((torch.asinh(raw_mm / 5.), torch.asinh(error / 5.).expand_as(raw_mm),
                            self.time.expand(len(raw_mm), -1, -1)), dim=-1)
        gain, blend = self.net(inputs).sigmoid().chunk(2, dim=-1)
        return raw_mm + blend * (gain * reference - raw_mm)


class PickContactACT(nn.Module):
    def __init__(self, base, spec):
        super().__init__()
        if spec != CONTACT or base.model.num_queries != spec["horizon"] or not base.tcp_y_error:
            raise ValueError("Unexpected V8-C contact specification")
        self.base = base.eval().requires_grad_(False)
        self.contact_id = base.phases.index(spec["phase"])
        self.head = ContactHead(spec["horizon"])
        self.register_buffer("mean_mm", torch.zeros(3))
        self.register_buffer("std_mm", torch.ones(3))

    @property
    def model(self):
        return self.base.model

    def correct(self, original, phase, error_mm):
        # A future forecast of contact may not pre-empt approach or push.
        active = (phase == self.contact_id).int().cumprod(1).bool()
        raw_mm = original[..., :3] * self.std_mm + self.mean_mm
        corrected = (self.head(raw_mm, error_mm) - self.mean_mm) / self.std_mm
        result = original.clone()
        result[..., :3] = torch.where(active[..., None], corrected, original[..., :3])
        return result, active

    def outputs(self, q, images):
        if q.ndim != 2 or q.shape[1] != 11:
            raise ValueError("Expected V8-C state plus three signed contact errors")
        old, goal, logits, info = self.base.outputs(q[:, :8], images)
        result, active = self.correct(old, info["phase"], q[:, 8:])
        mask = info["mask"].clone()
        mask[..., :3] |= active[..., None]
        return result, goal, logits, dict(info, mask=mask, contact_active=active, parent=old)

    def forward(self, q, images):
        return self.outputs(q, images)[0]
