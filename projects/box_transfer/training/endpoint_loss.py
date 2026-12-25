"""Extra V10-A supervision on two TCP commands, using demo stages only in training."""
import torch
from torch.nn import functional as F


def endpoint_ticks(phase, phases):
    # The first open command holds the release position. Clear starts withdrawal.
    labels = phase[:, 0]
    if tuple(labels.unique_consecutive().tolist()) != tuple(range(len(phases))):
        raise ValueError("Expected one ordered occurrence of every recording stage")
    release = int(torch.where(labels == phases.index("open"))[0][0])
    push_end = int(torch.where(labels == phases.index("clear"))[0][0]) - 1
    if labels[push_end] != phases.index("push"):
        raise ValueError("Expected push before clear")
    return release, push_end


def endpoint_mask(phase, phases):
    ticks = torch.tensor(endpoint_ticks(phase, phases), device=phase.device)
    n, horizon = phase.shape
    target = torch.arange(n, device=phase.device)[:, None] + torch.arange(horizon, device=phase.device)
    return (target[..., None] == ticks) & (phase[..., None] >= 0)


def endpoint_loss(guess, target, action_std, mask):
    # Same measured TCP anchor and action mean cancel between prediction and expert.
    # Channels 0/1 are base-frame translations. No IK or rotation approximation.
    delta_mm = (guess[..., :2].float() - target[..., :2]) * (1000 * action_std[..., :2])
    penalty = F.smooth_l1_loss(delta_mm, torch.zeros_like(delta_mm), beta=1., reduction="none")
    # Keep scale fixed across minibatches, even when neither event is sampled.
    return (penalty * mask).sum((0, 1)) / len(guess)
