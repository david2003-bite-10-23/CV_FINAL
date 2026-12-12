"""The revised E6 and E7 changes to the common pilot."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def apply_experiment(model, variant):
    backbone = model.backbone
    if variant == 'E6':
        if backbone.graph_per_query or backbone.gtop_k != 64:
            raise ValueError('E6 applies to the shared selection Top-64 graph path')
        if (backbone.base.patch_embed.num_y, backbone.base.patch_embed.num_x) != (21, 10):
            raise ValueError('E6 requires the pinned row-major 21x10 patch grid')
        backbone.pilot_part_guided = True
    elif variant == 'E7':
        for group_number, router in enumerate(router_groups(backbone).values()):
            if router.balance != 'official' or router.noise_std != 0 or router.top_k != 2:
                raise ValueError('E7 requires official balance, zero noise, and Top-2')
            gate = router.gate
            if (gate.in_features, gate.out_features) != (768, 4):
                raise ValueError('Unexpected original E7 router dimensions')
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7000 + group_number)
                mlp = nn.Sequential(nn.Linear(768, 64), nn.GELU(), nn.Linear(64, 4))
            router.gate = mlp.to(device=gate.weight.device, dtype=gate.weight.dtype)
            router.pilot_actual_load = True
    else:
        raise ValueError(f'Unknown experiment {variant}')
    return model


def router_groups(backbone):
    return dict(shared=backbone.share_router, aerial=backbone.sky_router, ground=backbone.ground_router)


@torch.no_grad()
def part_top64(cosine, probability, parser_valid):
    """Keep original Top-48, then greedily update each image's soft part counts."""
    if cosine.ndim != 2 or cosine.size(1) != 210 or probability.shape != (*cosine.shape, 8):
        raise ValueError('Expected [B,210] cosine scores and [B,210,8] parser probabilities')
    if parser_valid.shape != (cosine.size(0),):
        raise ValueError('Expected one parser validity flag per image')
    torch._assert_async(torch.isfinite(cosine).all(), 'Non-finite cosine score')
    torch._assert_async(torch.isfinite(probability).all(), 'Non-finite parser probability')
    foreground_parts = probability[:, :, 1:7].float()
    foreground = foreground_parts.sum(-1)
    order = torch.argsort(cosine, descending=True, dim=1, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(210, device=cosine.device).expand_as(order))
    rank_score = 1 - rank.float() / 209
    head = cosine.topk(48, dim=1).indices
    chosen = torch.zeros_like(cosine, dtype=torch.bool).scatter_(1, head, True)
    eligible = foreground.ge(.5) & parser_valid.bool()[:, None]
    counts = foreground_parts.gather(1, head[:, :, None].expand(-1,-1,6)).sum(1)
    rows = torch.arange(cosine.size(0), device=cosine.device)
    additions = []
    fallback = torch.zeros(cosine.size(0), dtype=torch.long, device=cosine.device)
    for _ in range(16):
        candidates = eligible & ~chosen
        available = candidates.any(1)
        need = (foreground_parts / (1+counts[:, None, :])).sum(-1)
        scores = foreground * rank_score * (1+.5*need)
        guided = scores.masked_fill(~candidates, -torch.inf).argmax(1)
        unselected = rank.masked_fill(chosen, 210).argmin(1)
        index = torch.where(available, guided, unselected)
        additions.append(index)
        chosen[rows, index] = True
        counts += foreground_parts[rows, index]
        fallback += ~available
    selected = torch.cat((head, torch.stack(additions, dim=1)), dim=1)
    selected = selected.gather(1, rank.gather(1, selected).argsort(1))
    # On total fallback preserve original Top-64 including PyTorch's tie order.
    original = cosine.topk(64, dim=1).indices
    return torch.where(fallback.eq(16)[:, None], original, selected), fallback, original


@torch.no_grad()
def part_stats(probability, selected, fallback, original, camera, valid):
    parts = probability[:, :, 1:7].float()
    old = parts.gather(1, original[:, :, None].expand(-1,-1,6))
    new = parts.gather(1, selected[:, :, None].expand(-1,-1,6))
    overlap = selected[:, :, None].eq(original[:, None, :]).any(2).sum(1).float()
    values = torch.cat((old.sum(-1).mean(1)[:, None], new.sum(-1).mean(1)[:, None],
                        old.sum(1), new.sum(1), old.sum(1).ge(.5).sum(1)[:, None],
                        new.sum(1).ge(.5).sum(1)[:, None], (overlap/(128-overlap))[:, None],
                        fallback[:, None], fallback.eq(16)[:, None], (~valid.bool())[:, None],
                        torch.ones_like(fallback[:, None])), dim=1)
    by_camera = F.one_hot(camera.long() - 1, num_classes=13).transpose(0,1)
    return by_camera.float() @ values.float()


def actual_balance(probabilities, indices):
    count = probabilities.size(-1)
    with torch.no_grad():
        flat = indices.flatten()
        assignment = torch.zeros(count, device=indices.device, dtype=torch.long)
        assignment.scatter_add_(0, flat, torch.ones_like(flat))
        frequency = assignment.float() / assignment.sum().clamp_min(1)
    mean = probabilities.float().sum(0) / max(1, len(probabilities))
    return count * (mean * frequency).sum(), assignment, mean


def summarize_router(stats, coefficient, top_k):
    assignments, probability_mass, old_mass, new_mass, samples, weight_mass, weight_sq = stats
    if not samples:
        return dict(samples=0, assignments=[0] * len(assignments), top_k=top_k)
    frequency = [x / sum(assignments) for x in assignments]
    entropy = -sum(x * math.log(x) for x in frequency if x)
    uniform = 1 / len(frequency)
    cv = math.sqrt(sum((x-uniform)**2 for x in frequency) / len(frequency)) / uniform
    return dict(samples=samples, assignments=assignments, top_k=top_k, frequency=frequency,
                mean_probability=[x / samples for x in probability_mass], entropy=entropy, cv=cv,
                effective_experts=math.exp(entropy), min_frequency=min(frequency), max_frequency=max(frequency),
                original_raw=old_mass / samples, new_raw=new_mass / samples,
                weighted_old=coefficient * old_mass / samples, weighted_new=coefficient * new_mass / samples,
                top2_weight_mean=[v/samples for v in weight_mass],
                top2_weight_std=[math.sqrt(max(0., sq/samples-(v/samples)**2)) for v,sq in zip(weight_mass,weight_sq)])
