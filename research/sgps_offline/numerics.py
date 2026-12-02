"""Pure offline SGPS scoring, ranking and cross-branch overlap."""
import numpy as np
from scipy.stats import rankdata

K = 64
EPS = 1e-8
ALPHA = 0.1
BRANCHES = ("INV", "SPE")
RANKS = (16, 24, 32, 40, 48, 56, 64, 80, 96)
MARKS = (16, 32, 48, 63, 64, 65, 80, 96)
LEVELS = (.70, .80, .85, .90, .95, .99)


def minmax(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite input: NaN={np.isnan(values).sum()}, Inf={np.isinf(values).sum()}")
    lo = values.min(-1, keepdims=True)
    span = values.max(-1, keepdims=True) - lo
    good = span > EPS
    return np.divide(values-lo, span, out=np.zeros_like(values), where=good), ~good[..., 0]


def align(logits, grid, patch_size):
    """Upsample cell-centered logits as official demo, crop padding, average native footprints."""
    import torch.nn.functional as F

    h, w = grid["size"]
    y, x = grid["grid"]
    kh, kw = grid["kernel"]
    sh, sw = grid["stride"]
    ph, pw = grid["padding"]
    if tuple(logits.shape[-2:]) != ((h+patch_size-1)//patch_size,(w+patch_size-1)//patch_size):
        raise ValueError("Unexpected CLIP-DINOiser dense grid")
    pixel = F.interpolate(logits.float(), scale_factor=patch_size, mode="bilinear",
                          align_corners=False)[..., :h, :w]
    footprint = F.avg_pool2d(pixel, (kh, kw), (sh, sw), (ph, pw), count_include_pad=False)
    if tuple(footprint.shape[-2:]) != (y, x) or not footprint.isfinite().all():
        raise ValueError("Nonfinite or misaligned footprint")
    return footprint.flatten(2)


def take(x, order):
    return np.take_along_axis(x, order, axis=-1)


def build_arrays(cosine, native, logits, alpha=ALPHA):
    cosine = np.asarray(cosine, dtype=np.float32)
    native = np.asarray(native)
    logits = np.asarray(logits, dtype=np.float32)
    n, branches, p = cosine.shape
    if branches != 2 or native.shape != (n, 2, K) or logits.shape != (n, 12, p):
        raise ValueError("Unexpected SGPS score shapes")
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite dense logits")
    if np.any(native < 0) or np.any(native >= p) or (np.diff(np.sort(native), axis=-1) == 0).any():
        raise ValueError("Native top-k index range or uniqueness failed")
    pos, neg = logits[:, :6], logits[:, 6:]
    positive, negative = pos.max(1), neg.max(1)
    semantic_raw = positive-negative
    semantic_norm, flat_semantic = minmax(semantic_raw)
    cosine_norm, flat_cosine = minmax(cosine)
    # Native torch.topk determines the exact first 64, including boundary ties.
    if (np.diff(take(cosine, native), axis=-1) > 0).any():
        raise ValueError("Native Top-64 indices aren't in score order")
    remaining = cosine.copy()
    np.put_along_axis(remaining, native, -np.inf, axis=-1)
    tail = np.argsort(-remaining, axis=-1, kind="stable")[..., :p-K]
    original = np.concatenate((native, tail), axis=-1)
    if (np.diff(take(cosine, original), axis=-1) > 0).any():
        raise ValueError("Native Top-64 disagrees with full ranking")
    fused = (1-alpha)*cosine_norm + alpha*semantic_norm[:, None]
    relative_order = np.argsort(-take(fused, original), axis=-1, kind="stable")
    fused_order = take(original, relative_order)
    if alpha == 0:
        if not np.array_equal(fused_order, original):
            raise ValueError("Alpha=0 did not preserve native ties")
    fused_order[flat_semantic] = original[flat_semantic]
    return dict(cosine_raw=cosine, cosine_norm=cosine_norm, semantic_raw=semantic_raw,
                semantic_norm=semantic_norm, positive=positive, negative=negative,
                positive_logits=pos, negative_logits=neg, fused_scores=fused,
                original_rank_indices=original.astype(np.int16), fused_rank_indices=fused_order.astype(np.int16),
                native_top64_indices=native.astype(np.int16), flat_semantic=flat_semantic, flat_cosine=flat_cosine)


def mass_curve(values, reference=None):
    cumulative = np.cumsum(values, axis=-1, dtype=np.float64)
    denominator = cumulative[..., (reference or values.shape[-1])-1, None]
    out = np.divide(cumulative, denominator, out=np.full_like(cumulative, np.nan), where=denominator > EPS)
    if reference:
        out[..., reference:] = np.nan
    return out


def position_mask(order, k=K):
    mask = np.zeros_like(order, dtype=bool)
    np.put_along_axis(mask, order[..., :k], True, axis=-1)
    return mask


def overlap(order, k=K):
    mask = position_mask(order, k)
    common = (mask[:, 0] & mask[:, 1]).sum(-1)
    return common, common/k, common/(2*k-common)


def numerics(raw):
    original, fused = raw["original_rank_indices"], raw["fused_rank_indices"]
    c, s, sem = raw["cosine_norm"], raw["fused_scores"], raw["semantic_norm"]
    m = np.broadcast_to(sem[:, None], c.shape)
    raw_cos = raw["cosine_raw"]
    out = {"ranks": {"raw_cos_original": take(raw_cos, original), "cos_original": take(c, original),
                     "fused": take(s, fused)}, "curves": {}, "gaps": {}, "max_gaps": {}, "overlap": {}}
    for mode, order in (("original", original), ("fused", fused)):
        for name, values in (("cos", c), ("fuse", s), ("sem", m)):
            ranked = take(values, order)
            for limit in (K, None):
                out["curves"][f"{mode}/{name}{limit or 'All'}"] = mass_curve(ranked, limit)
        out["overlap"][mode] = overlap(order)
    for name, values in out["ranks"].items():
        gap = values[..., :-1] - values[..., 1:]
        out["gaps"][name] = gap
        if name != "raw_cos_original":
            out["gaps"][f"{name}_relative"] = gap/(np.abs(values[..., :-1])+EPS)
        mode = "fused" if name == "fused" else "original"
        for start in (1, 16, 32):
            span = gap[..., start-1:63]
            rank = span.argmax(-1)+start
            out["max_gaps"][f"{name}/{start}-63"] = dict(
                max_gap=span.max(-1), rank=rank, **{f"Q_{v}64": take(out["curves"][f"{mode}/{v}64"],
                    (rank-1)[..., None])[..., 0] for v in ("sem", "fuse", "cos")})
    a, b = position_mask(original), position_mask(fused)
    replaced = (b & ~a).sum(-1)
    out["replacement"] = dict(replaced=replaced, rate=replaced/K, jaccard=(K-replaced)/(K+replaced),
                             top1_changed=original[..., 0] != fused[..., 0])
    for name, values in (("cos_raw", raw_cos), ("semantic", m), ("fused", s)):
        enters, leaves = np.where(b & ~a, values, 0).sum(-1), np.where(a & ~b, values, 0).sum(-1)
        out["replacement"][f"{name}_mass_delta"] = enters-leaves
        out["replacement"][f"{name}_enter_mean"] = np.divide(
            enters, replaced, out=np.full_like(enters, np.nan), where=replaced>0)
        out["replacement"][f"{name}_leave_mean"] = np.divide(
            leaves, replaced, out=np.full_like(leaves, np.nan), where=replaced>0)
    out["enter_rank"] = np.where(b & ~a, np.argsort(original, axis=-1)+1, np.nan)
    # Spearman uses average ranks of tied scores. Constant score vectors are undefined.
    ar, br = (rankdata(z, axis=-1, method="average") for z in (raw_cos, s))
    ar -= ar.mean(-1, keepdims=True)
    br -= br.mean(-1, keepdims=True)
    denom = np.sqrt((ar*ar).sum(-1)*(br*br).sum(-1))
    out["spearman"] = np.divide((ar*br).sum(-1), denom, out=np.full_like(denom, np.nan), where=denom>0)
    out["first_reach"] = {}
    for name, curve in out["curves"].items():
        for threshold in LEVELS:
            passes = np.isfinite(curve) & (curve>=threshold)
            out["first_reach"][f"{name}@{threshold}"] = np.where(passes.any(-1), passes.argmax(-1)+1, np.nan)
    out["concept_curves"] = {}
    concept, _ = minmax(raw["positive_logits"])
    for mode, order in (("original", original), ("fused", fused)):
        for b in range(2):
            v = take(concept, order[:, b, None])
            coverage = np.maximum.accumulate(v, axis=-1)
            coverage[concept.max(-1)==0] = np.nan
            out["concept_curves"][f"{mode}/{BRANCHES[b]}"] = (mass_curve(v), coverage)
    return out

