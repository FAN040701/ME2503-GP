"""Training-only half-plane cropping of the ordered 512-point observation."""
import math

import torch


def visible_mask(pool, generator):
    # X and Y are the camera's lateral axes. Crop before applying 3D rotation.
    theta = torch.rand(len(pool), device=pool.device, generator=generator) * (2 * math.pi)
    axes = torch.stack((theta.cos(), theta.sin()), dim=1)
    projection = (pool[..., :2] * axes[:, None]).sum(-1)
    fraction = 0.25 + 0.30 * torch.rand(len(pool), device=pool.device, generator=generator)
    drop = (fraction * pool.shape[1]).long()
    ranks = projection.argsort(dim=1, stable=True).argsort(dim=1)
    return ranks >= drop[:, None]


def sample_visible_cells(pool, visible, budget, generator):
    """Take one visible observation in each cell of a surviving FPS anchor."""
    batch, size = visible.shape
    index = torch.arange(size, device=pool.device).expand(batch, -1)
    anchors = index.masked_fill(~visible, size).topk(budget, largest=False, sorted=True).values
    rows = torch.arange(batch, device=pool.device)[:, None]
    centers = pool[rows, anchors]
    owner = torch.cdist(pool, centers).argmin(-1)
    owner.scatter_(1, anchors, torch.arange(budget, device=pool.device).expand(batch, -1))
    owner.masked_fill_(~visible, budget)
    permutation = torch.rand(visible.shape, device=pool.device, generator=generator).argsort(1)
    shuffled_owner = owner.gather(1, permutation)
    first = torch.full((batch, budget + 1), size, dtype=torch.long, device=pool.device)
    first.scatter_reduce_(1, shuffled_owner, index, reduce="amin")
    return permutation.gather(1, first[:, :budget])


@torch.no_grad()
def apply_occlusion(pool, original, generator):
    selected = torch.rand(len(pool), device=pool.device, generator=generator) < 0.5
    subset = pool[selected]
    if len(subset):
        mask = visible_mask(subset, generator)
        original[selected] = sample_visible_cells(subset, mask, original.shape[1], generator)
    return original
