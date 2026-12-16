"""Cosine weighting for MoCo. The positive key is always column zero."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


def active_mode(mode, epoch):
    """Epoch indices 0 through 29 use the upstream loss."""
    return "off" if epoch < 30 else mode


def _smoothstep(t):
    t = t.clamp(0, 1)
    return t.square() * (3 - 2 * t)


@torch.no_grad()
def positive_weight(sim):
    return _smoothstep((sim - 0.1) / 0.4)


@torch.no_grad()
def negative_weight(sim):
    return 1 - 0.8 * _smoothstep((sim - 0.5) / 0.4)


def _valid_mean(losses, valid):
    numerator = (losses * valid).sum()
    count = valid.sum().to(losses.dtype)
    if dist.is_initialized() and dist.get_world_size() > 1:
        totals = torch.stack((numerator.detach(), count))
        dist.all_reduce(totals)
        # Report the global loss. Compensate for DDP averaging local gradients.
        numerator = totals[0] + (numerator - numerator.detach()) * dist.get_world_size()
        count = totals[1]
    return numerator / count.clamp_min(1)


def cosine_infonce_loss(logits, target, similarities):
    """Apply detached cosine weights inside the positive-first MoCo softmax."""
    pos_sim, neg_sim = similarities
    weights = positive_weight(pos_sim)
    valid = weights > 0
    # Mask before taking log so even an all-invalid batch has finite gradients.
    pos = logits[:, :1] + torch.where(valid, weights, 1.0).log()
    neg = logits[:, 1:] + negative_weight(neg_sim).log()
    losses = F.cross_entropy(torch.cat((pos, neg), dim=1), target, reduction="none")
    return _valid_mean(losses, valid.squeeze(1))
