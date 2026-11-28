"""The independent E5, E6, and E7 changes to the common pilot."""

import math

import torch
from torch import nn


class SingleKeyProjection(nn.Module):
    """Equivalent single-key CrossAttention at initialization."""

    def __init__(self, attention):
        super().__init__()
        if attention.smax is not None or attention.qk_norm:
            raise ValueError('E5 requires ordinary single-key softmax attention')
        value, output = attention.v_proj, attention.out_proj
        with torch.no_grad(), torch.autocast(value.weight.device.type, enabled=False):
            w_out = output.weight.float()
            weight = w_out @ value.weight.float()
            bias = None if value.bias is None else w_out @ value.bias.float()
            if output.bias is not None:
                bias = output.bias.float().clone() if bias is None else bias + output.bias.float()
        # Meta construction leaves the original model's RNG sequence untouched.
        self.projection = nn.Linear(value.in_features, output.out_features, bias=bias is not None, device='meta')
        self.projection.weight = nn.Parameter(weight.to(value.weight.dtype))
        if bias is not None:
            self.projection.bias = nn.Parameter(bias.to(value.weight.dtype))

    def forward(self, q, k, v):
        if k.size(1) != 1 or v.size(1) != 1:
            raise ValueError('E5 requires one unmasked K/V token')
        return self.projection(v).expand(-1, q.size(1), -1)


def apply_experiment(model, variant, check_amp=False):
    backbone = model.backbone
    if variant == 'E5':
        if backbone.expert_kv != 'global':
            raise ValueError('E5 cannot merge an expert that attends to patch keys')
        amp_report = {}
        for name, group in zip(('shared', 'aerial', 'ground'),
                               (backbone.share_experts, backbone.sky_experts, backbone.ground_experts)):
            for index, expert in enumerate(group):
                original = expert.prm.cross_attn
                fused = SingleKeyProjection(original)
                if check_amp and index == 0:
                    amp_report[name] = amp_error(original, fused)
                expert.prm.cross_attn = fused
        if amp_report:
            backbone.pilot_amp_equivalence = amp_report
    elif variant == 'E6':
        if backbone.graph_per_query or backbone.gtop_k != 64:
            raise ValueError('E6 applies to the shared selection Top-64 graph path')
        if (backbone.base.patch_embed.num_y, backbone.base.patch_embed.num_x) != (21, 10):
            raise ValueError('E6 requires the pinned row-major 21x10 patch grid')
        backbone.pilot_balanced_patches = True
    elif variant == 'E7':
        for router in router_groups(backbone).values():
            if router.balance != 'official' or router.noise_std != 0 or router.top_k != 2:
                raise ValueError('E7 requires official balance, zero noise, and Top-2')
            router.pilot_actual_load = True
    else:
        raise ValueError(f'Unknown experiment {variant}')
    return model


@torch.no_grad()
def amp_error(original, fused):
    weight = original.v_proj.weight
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(3, 16, weight.shape[1], generator=generator).to(weight.device)
    v = torch.randn(3, 1, weight.shape[1], generator=generator).to(weight.device)
    with torch.autocast('cuda', dtype=torch.float16):
        expected, actual = original(q, v, v), fused(q, v, v)
    delta = (expected.float()-actual.float()).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError('E5 AMP equivalence produced non-finite output')
    return dict(dtype=str(actual.dtype), max_abs=float(delta.max()), mean_abs=float(delta.mean()))


def router_groups(backbone):
    return dict(shared=backbone.share_router, aerial=backbone.sky_router, ground=backbone.ground_router)


def region_ids(device):
    # Boundaries are floor(r * 21 / 4): [0,5), [5,10), [10,15), [15,21).
    rows = torch.arange(210, device=device) // 10
    return torch.bucketize(rows, rows.new_tensor([5, 10, 15]), right=True)


def spatial_top64(score, valid=None):
    if score.ndim != 2 or score.size(1) != 210:
        raise ValueError('Expected [batch, 210] patch scores in row-major order')
    if valid is None:
        valid = torch.ones_like(score, dtype=torch.bool)
    elif valid.shape != score.shape or valid.dtype != torch.bool:
        raise ValueError('Patch validity must be a boolean mask matching the scores')
    torch._assert_async((torch.isfinite(score) | ~valid).all(), 'Non-finite valid patch scores')
    torch._assert_async(valid.sum(dim=1).ge(64).all(), 'Fewer than 64 valid patches')
    order = torch.argsort(score.masked_fill(~valid, -torch.inf), dim=1, descending=True, stable=True)
    position = torch.arange(210, device=score.device).expand_as(order)
    sorted_valid = valid.gather(1, order)
    global_keep = position < 48
    regions = region_ids(score.device)[order]
    membership = regions[:, :, None].eq(torch.arange(4, device=score.device))
    candidates = membership & (sorted_valid & ~global_keep)[:, :, None]
    regional_keep = (candidates & (candidates.cumsum(1) <= 4)).any(dim=2)
    keep = global_keep | regional_keep
    missing = 64 - keep.sum(1, keepdim=True)
    remaining = sorted_valid & ~keep
    keep |= remaining & (remaining.cumsum(1) <= missing)
    kept_positions = position.masked_fill(~keep, 210).topk(64, dim=1, largest=False, sorted=True).values
    return order.gather(1, kept_positions)


@torch.no_grad()
def patch_stats(score, selected):
    original = score.topk(64, dim=1).indices
    overlap = selected[:, :, None].eq(original[:, None, :]).any(2).sum()
    regions = region_ids(score.device)[selected]
    counts = regions[:, :, None].eq(torch.arange(4, device=score.device)).sum(1)
    ordered = selected.sort(1).values
    duplicates = ordered[:, 1:].eq(ordered[:, :-1]).sum()
    return torch.cat((counts.sum(0), counts.gt(0).sum()[None], overlap[None], duplicates[None],
                      counts.new_tensor([len(selected)])))


def actual_balance(probabilities, indices):
    count = probabilities.size(-1)
    with torch.no_grad():
        assignment = torch.bincount(indices.flatten(), minlength=count)
        frequency = assignment.float() / assignment.sum().clamp_min(1)
    mean = probabilities.float().sum(0) / max(1, len(probabilities))
    return count * (mean * frequency).sum(), assignment, mean


def summarize_router(stats, coefficient, top_k):
    assignments, probability_mass, old_mass, new_mass, samples = stats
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
                weighted_new=coefficient * new_mass / samples)
