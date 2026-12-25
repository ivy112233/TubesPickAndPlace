"""Per-query-step phase classification and hard-gated residuals on frozen relative TCP ACT."""
import torch
from torch import nn

from joint_goal_act import JointGoalACT, marker_features
from phase_data import PHASES
from relative_tcp import tcp_poses

CARRY, PUSH = PHASES.index("carry"), PHASES.index("push")


def phase_mask(phase, confidence=None, threshold=.95, *, release=True, push=True):
    """Only correct an uninterrupted prefix of the current carry or push event."""
    mask = torch.stack(((phase == CARRY) & release, (phase == PUSH) & push), -1)
    if confidence is not None:
        mask = mask & (confidence >= threshold).unsqueeze(-1)
    return mask.int().cumprod(1).bool()


def apply_residual(raw, bias, gain, goal, mask):
    # Select the original values directly, including when local biases are nonzero.
    xy = raw[..., :2]
    corrected = xy + bias + gain * goal[:, None, [0, 3]]
    return torch.cat((torch.where(mask, corrected, xy), raw[..., 2:]), -1)


class PhaseGoalACT(JointGoalACT):
    def __init__(self, act, threshold=.95):
        super().__init__(act)
        self.act.requires_grad_(False).eval()
        self.threshold = threshold
        for key, size in (("qpos_mean",7), ("qpos_std",7), ("target_mean",4), ("target_std",4)):
            self.register_buffer(key, torch.zeros(size))
        self.register_buffer("contact_y", torch.zeros(()))
        # Add distances to release height, contact and predicted end of push.
        self.phase_head = nn.Sequential(nn.Linear(15+3*7+2+3, 128), nn.SiLU(),
                                        nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, len(PHASES)))

    def train(self, mode=True):
        super().train(mode)
        self.act.eval()
        return self

    def measured_yz(self, q):
        joints = (q*self.qpos_std + self.qpos_mean)[:, :6].detach().cpu().numpy()
        return q.new_tensor(tcp_poses(joints)[0][:, 1:3])

    def distances(self, yz, goal):
        target = goal.detach()*self.target_std + self.target_mean
        travel = yz[:,0] - self.contact_y
        return torch.stack((yz[:,1]-target[:,2], travel, target[:,3]-travel), -1)

    def heads(self, q, raw, marker, yz):
        goal = self.goal(marker)
        local = torch.cat((q[:, None].expand(-1, raw.size(1), -1), raw,
                           self.time.expand(len(q), -1, -1)), -1)
        bias, gain = self.local(local).chunk(2, -1)
        distances = self.distances(yz, goal)
        context = torch.cat((raw[:, [0, 24, 49]].flatten(1), goal.detach()[:, [0, 3]],
                             (distances/.005).clamp(-4,4)), -1)
        logits = self.phase_head(torch.cat((local, context[:, None].expand(-1, raw.size(1), -1)), -1))
        return goal, bias, gain, logits

    def decode(self, q, raw, marker, yz=None, *, release=True, push=True):
        if yz is None:
            yz = self.measured_yz(q)
        goal, bias, gain, logits = self.heads(q, raw, marker, yz)
        confidence, phase = logits.softmax(-1).max(-1)
        mask = phase_mask(phase, confidence, self.threshold, release=release, push=push)
        # The expert pauses around release and contact. Avoid correcting uncertain
        # stationary states even when a single frame still resembles motion.
        height, travel, remaining = self.distances(yz, goal).unbind(-1)
        eligible = torch.stack((height > .0015, (travel > .0005) & (remaining > .005)), -1)
        # A push correction needs three more confident push steps (100 ms).
        # Never extrapolate a phase prediction past the end of a chunk.
        push_ok = torch.nn.functional.pad(mask[:, 3:, 1], (0, 3), value=False)
        mask = torch.stack((mask[..., 0], push_ok), -1) & eligible[:, None]
        action = apply_residual(raw, bias, gain, goal, mask)
        return action, goal, gain.masked_fill(~mask, 0), dict(
            raw=raw, phase=phase, confidence=confidence, mask=mask)

    def outputs(self, qpos, images, *, release=True, push=True):
        raw = self.act(qpos, images)
        return self.decode(qpos, raw, marker_features(images[:, 0]), release=release, push=push)

    def forward(self, qpos, images, *, release=True, push=True):
        if not (release or push):
            return self.act(qpos, images)
        return self.outputs(qpos, images, release=release, push=push)[0]
