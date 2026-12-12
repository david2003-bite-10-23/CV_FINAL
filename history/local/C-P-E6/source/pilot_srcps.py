"""Parameter-free ranked selector for the shared DLFM graph."""

import torch
from torch.nn import functional as F


def original_top64(raw):
    return raw.topk(64, dim=-1).indices


def grid_positions(height, width, device):
    index = torch.arange(height * width, device=device)
    return torch.stack((index // width, index % width), dim=-1).float()


def kernel(features, coordinates, reference, reference_coordinates):
    cosine = (features @ reference.transpose(1, 2)).clamp(0, 1)
    delta = coordinates.unsqueeze(2) - reference_coordinates.unsqueeze(1)
    return cosine * (-delta.square().sum(-1) / 2).exp()


def ordered_indices(raw, original):
    # Stable index order for ties, with the native Top-64 set taking priority.
    native = torch.zeros_like(raw, dtype=torch.bool).scatter_(1, original, True)
    priority = torch.argsort(native.to(torch.int8), dim=1, descending=True, stable=True)
    scores = raw.gather(1, priority)
    return priority.gather(1, torch.argsort(scores, dim=1, descending=True, stable=True))


def select_branch(raw, features, coords, original, lam, beta, membership=None):
    if not (lam or beta):
        return original, torch.zeros(raw.shape[0], dtype=torch.int8, device=raw.device)

    order = ordered_indices(raw, original)[:, :96]
    protected, candidates = order[:, :48], order[:, 48:]
    score_range = raw.amax(dim=1, keepdim=True) - raw.amin(dim=1, keepdim=True)
    relevance = (raw.gather(1, candidates) - raw.amin(dim=1, keepdim=True)) / score_range.clamp_min(1e-8)
    invalid_features = torch.zeros(raw.shape[0], dtype=torch.bool, device=raw.device)
    if lam:
        local = features.gather(1, order.unsqueeze(-1).expand(-1, -1, features.size(-1))).float()
        invalid_features = ~local.isfinite().flatten(1).all(1)
        local = F.normalize(torch.where(local.isfinite(), local, 0), dim=-1, eps=1e-12)
        positions = coords[order]
        similarity = kernel(local[:, 48:], positions[:, 48:], local, positions)
        redundancy = similarity[:, :, :48].amax(dim=-1)
        candidate_kernel = similarity[:, :, 48:].contiguous()
    else:
        redundancy = torch.zeros_like(relevance)

    overlap_penalty = beta * membership.gather(1, candidates) if beta else 0
    available = torch.ones_like(relevance, dtype=torch.bool)
    picked = []
    for _ in range(16):
        score = relevance - lam * redundancy - overlap_penalty
        next_position = score.masked_fill(~available, -torch.inf).argmax(1, keepdim=True)
        picked.append(next_position)
        available.scatter_(1, next_position, False)
        if lam:
            column = candidate_kernel.gather(2, next_position.unsqueeze(1).expand(-1, candidates.size(1), -1))
            redundancy = torch.maximum(redundancy, column.squeeze(-1))

    # Candidate offsets express the original descending score order, not greedy order.
    offsets = torch.cat(picked, dim=1).sort(dim=1).values
    selected = torch.cat((protected, candidates.gather(1, offsets)), dim=1)
    lawful = (offsets[:, 1:] > offsets[:, :-1]).all(1)
    finite = score_range.squeeze(1).isfinite() & relevance.isfinite().all(1) & redundancy.isfinite().all(1)
    reason = torch.zeros(raw.shape[0], dtype=torch.int8, device=raw.device)
    reason.masked_fill_(score_range.squeeze(1) <= 1e-8, 1)
    reason.masked_fill_(invalid_features, 2)
    reason.masked_fill_(~finite | ~lawful, 3)
    return torch.where(reason[:, None] != 0, original, selected), reason


@torch.no_grad()
def select_patches(raw_inv, raw_spe, features, height, width, lam=0.10, beta=0.03):
    if (raw_inv.ndim != 2 or raw_spe.shape != raw_inv.shape
            or features.ndim != 3 or features.shape[:2] != raw_inv.shape
            or raw_inv.size(1) != height * width or raw_inv.size(1) < 64):
        raise ValueError('SRCPS requires at least 64 real, shared, row-major patches')
    with torch.autocast(device_type=raw_inv.device.type, enabled=False):
        # Device-side predicate avoids a GPU-to-CPU sync during training.
        torch._assert_async(raw_inv.isfinite().all() & raw_spe.isfinite().all(),
                            'SRCPS encountered nonfinite original cosine scores')
        original_inv, original_spe = original_top64(raw_inv), original_top64(raw_spe)
        coords = grid_positions(height, width, raw_inv.device)
        inv, inv_reason = select_branch(raw_inv.float(), features, coords, original_inv, lam, 0)
        membership = torch.zeros_like(raw_inv, dtype=torch.bool).scatter_(1, inv, True) if beta else None
        spe, spe_reason = select_branch(raw_spe.float(), features, coords, original_spe, lam, beta, membership)
    return inv, spe, torch.stack((inv_reason, spe_reason), dim=1)
