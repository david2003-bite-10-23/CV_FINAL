"""E3 local depth geometry and E4 semantic key sampling."""

from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=2)
def local_pairs(device):
    y, x = torch.meshgrid(torch.arange(21, device=device), torch.arange(10, device=device), indexing='ij')
    coordinates = torch.stack((y.flatten(), x.flatten()), -1)
    return (coordinates[:, None] - coordinates[None, :]).abs().sum(-1) <= 3


def build_depth_guide(depth):
    if depth is None or depth.ndim != 4 or depth.shape[1:] != (2, 256, 128):
        raise ValueError('E3 requires aligned depth and validity maps at 256x128')
    with torch.no_grad(), torch.autocast(depth.device.type, enabled=False):
        patch = F.avg_pool2d(depth.float(), 16, stride=12).flatten(2)
        values, valid = patch[:, 0], patch[:, 1].eq(1)
        pairs = valid[:, :, None] & valid[:, None, :] & local_pairs(depth.device)[None]
        delta = (values[:, :, None] - values[:, None, :]).abs()
        return delta.masked_fill(~pairs, 0), valid


def mask_probability(epoch):
    return min(0.5, max(0, epoch - 3) / 6)


def semantic_mask(batch, group_size, probability, generator):
    triggered = torch.rand(batch, 1, generator=generator) < probability
    index = torch.rand(batch, 2, group_size, generator=generator).topk(2, dim=-1).indices
    mask = torch.zeros(batch, 2, group_size, dtype=torch.bool)
    mask.scatter_(2, index, True)
    mask = mask.flatten(1) & triggered
    return F.pad(mask, (1, 0), value=False)
