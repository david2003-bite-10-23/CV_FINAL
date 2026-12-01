"""Rank, concentration, pair and identity-block statistics."""
import numpy as np

from numerics import Blocks, entropy


BINS = (.5, .6, .7, .8, .9, .95, .99, 1.)
THRESHOLDS = (.7, .8, .9, .95, .99)
QUANTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def normalize(ids, selected_scores, router, aggregate=None, active=None, experts=8):
    """Take actual forwarded slots; order by selected score with stable exact ties."""
    ids, selected_scores, router = (np.asarray(x) for x in (ids, selected_scores, router))
    aggregate = router if aggregate is None else np.asarray(aggregate)
    typical = (len(ids), 2)
    if any(x.shape != typical for x in (ids, selected_scores, router, aggregate)):
        raise ValueError("All rank columns must have shape (N, 2)")
    active = np.ones(len(ids), dtype=bool) if active is None else np.asarray(active, dtype=bool)
    if active.shape != (len(ids),):
        raise ValueError("Active mask does not align with rows")
    order = np.argsort(-selected_scores, axis=1, kind="stable")
    ids, scores, r, a = (np.take_along_axis(x, order, 1)[active] for x in
                         (ids, selected_scores, router, aggregate))
    a, r = a.astype(float), r.astype(float)
    nonfinite = ~np.isfinite(np.column_stack((scores, r, a))).all(1)
    negative = ~nonfinite & (np.minimum(a.min(1), r.min(1)) < 0)
    zero = ~(negative | nonfinite) & ((a.sum(1) <= 0) | (r.sum(1) <= 0))
    bad_ids = ~(negative | nonfinite | zero) & (
        (ids < 0).any(1) | (ids >= experts).any(1) | (ids[:, 0] == ids[:, 1]))
    good = ~(nonfinite | negative | zero | bad_ids)
    return dict(ids=ids[good], scores=scores[good], router=r[good], aggregate=a[good],
                keep=np.flatnonzero(active)[good],
                excluded=np.flatnonzero(active)[~good],
                invalid=dict(nonfinite=int(nonfinite.sum()), negative=int(negative.sum()),
                             zero_sum=int(zero.sum()), invalid_experts=int(bad_ids.sum())))


def stats(x):
    if len(x) == 0:
        return None
    q = dict(zip((f"p{n}" for n in QUANTILES), np.percentile(x, QUANTILES).tolist()))
    return dict(mean=float(np.mean(x)), std=float(np.std(x)), min=float(np.min(x)),
                max=float(np.max(x)), iqr=q["p75"]-q["p25"], **q)


def analyze(ids, scores, raw, pids, experts, seed=42):
    n = len(ids)
    pids = np.asarray(pids)
    if not n or pids.shape != (n,):
        raise ValueError("Each nonempty group must have one PID per valid row")
    total = raw.sum(1)
    w = raw / total[:, None]
    top, second = w.T
    hi, low = w.max(1), w.min(1)
    gap = scores[:, 0] - scores[:, 1]
    h = -(w * np.log(np.where(w > 0, w, 1.))).sum(1)
    counts = np.stack([np.bincount(ids[:, k], minlength=experts) for k in (0, 1)])
    slot = counts.sum(0)
    weight = np.bincount(ids.ravel(), weights=w.ravel(), minlength=experts)
    max_ties = top == second
    dominant = np.bincount(ids[np.arange(n), w.argmax(1)][~max_ties], minlength=experts)
    cond = []
    for e in range(experts):
        sel = ids == e
        cond.append(dict(expert=e, first_count=int(counts[0,e]), second_count=int(counts[1,e]),
                         first_rate=float(counts[0,e]/n), second_rate=float(counts[1,e]/n),
                         hit_rate=float(slot[e]/n), slot_share=float(slot[e]/(2*n)),
                         global_weight_share=float(weight[e]/n), dominant_count=int(dominant[e]),
                         dominant_rate=float(dominant[e]/n),
                         selected_mean=float(w[sel].mean()) if sel.any() else None,
                         first_weights=stats(top[sel[:,0]]), second_weights=stats(second[sel[:,1]])))
    pairs = []
    pair_ids = ids[:,0]*experts+ids[:,1]
    for pair in np.unique(pair_ids):
        i, j = (int(c) for c in divmod(pair, experts))
        mask = pair_ids == pair
        k = int(mask.sum())
        pairs.append(dict(first=i, second=j, count=k, fraction=k/n, n_pids=len(np.unique(pids[mask])),
                          rank1=stats(top[mask]), rank2=stats(second[mask]),
                          max_mean=float(hi[mask].mean()), near_equal=float((hi[mask]<.6).mean()),
                          major_90=float((hi[mask]>=.9).mean()), support="LOW_SUPPORT" if k<30 else "OK"))
    directions = {(r["first"],r["second"]):r for r in pairs}
    unordered = []
    for a,b in sorted({tuple(sorted((r["first"],r["second"]))) for r in pairs}):
        ab, ba = directions.get((a,b)), directions.get((b,a))
        na, nb = (r["count"] if r else 0 for r in (ab,ba))
        unordered.append(dict(a=a,b=b,count=na+nb,fraction=(na+nb)/n,
                              a_first_rate=na/(na+nb), b_first_rate=nb/(na+nb), a_first=ab,b_first=ba))
    bucket = np.searchsorted(BINS[1:-1], hi, side="right")
    bin_counts = np.bincount(bucket, minlength=len(BINS)-1)
    if (not np.allclose(w.sum(1),1,atol=1e-12) or not np.all(counts.sum(1) == n)
            or slot.sum() != 2*n or bin_counts.sum() != n or sum(p["count"] for p in pairs) != n):
        raise ArithmeticError("Top-2 denominators or normalization failed")
    hist_edges = np.linspace(.5,1,21)
    hist = np.histogram(hi.clip(.5,1), bins=hist_edges)[0]
    blocks = Blocks(pids, seed)
    measures = dict(top1=top, top2=second, p_max=hi, near_equal=hi<.6,
                    major_80=hi>=.8, major_90=hi>=.9, major_95=hi>=.95)
    ci = {name: dict(image_mean=float(a.mean()), pid_equal=blocks.equal(a), ci95=blocks.ci(a))
          for name, a in measures.items()}
    metrics = dict(top1=top, top2=second, p_max=hi, p_min=low, coefficient_sum=total,
                   abs_gap=np.abs(top-second), rank_gap=top-second, logit_gap=gap, effective_mix=np.exp(h),
                   finite_ratio=hi[low>0]/low[low>0], raw_top1=raw[:,0], raw_top2=raw[:,1])
    return dict(n=n, pids=len(blocks.counts), stats={k:stats(v) for k,v in metrics.items()},
                bins=[dict(low=lo, high=up, count=int(k), fraction=float(k/n))
                      for lo,up,k in zip(BINS[:-1],BINS[1:],bin_counts,strict=True)],
                experts=cond, pairs=pairs, unordered=unordered, ci=ci,
                max_ge={str(t):float((hi>=t).mean()) for t in THRESHOLDS},
                min_le={str(t):float((low<=t).mean()) for t in (.30,.20,.10,.05,.01)},
                zero_second=int((low==0).sum()), inversion=float((second>top).mean()),
                equal=int(max_ties.sum()), near_logit_ties=float((gap<=1e-6).mean()),
                dominant_matches_first=float((top[~max_ties]>second[~max_ties]).mean()) if (~max_ties).any() else None,
                effective_slot=float(np.exp(entropy(slot/(2*n)))),
                effective_weight=float(np.exp(entropy(weight/n))),
                histogram=dict(edges=hist_edges.tolist(), counts=hist.tolist()),
                top1_first_95=[e["expert"] for e in cond if e["first_rate"]>=.95],
                top1_first_99=[e["expert"] for e in cond if e["first_rate"]>=.99]), hi
