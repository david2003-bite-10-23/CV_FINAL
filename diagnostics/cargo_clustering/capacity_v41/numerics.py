"""Numerics for fixed Top-2 prototype and routing diagnostics."""
import numpy as np
import torch


def unit(x):
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or (norms <= 1e-12).any():
        raise ValueError("Nonfinite or zero feature")
    return x / norms[:, None]


def spherical(x, m, seed, starts=10, limit=300):
    """Unit centroids, with restarts selected by fitting cosine objective."""
    device = x.device
    rng = torch.Generator(device=device).manual_seed(seed)
    best = None
    proofs = []
    if m == 1:
        center = torch.nn.functional.normalize(x.mean(0, keepdim=True))
        loss = (1 - x @ center.T).mean().item()
        return center, dict(seed=seed, loss=loss, converged=True, iterations=1, starts=[])
    for start in range(starts):
        first = torch.randint(len(x), (), generator=rng, device=device)
        centers = [x[first]]
        distance = (1 - x @ centers[0]).clamp_min(0)
        for _ in range(1, m):
            p = distance + 1e-12
            center = x[torch.multinomial(p, 1, generator=rng)[0]]
            centers.append(center)
            distance = torch.minimum(distance, (1 - x @ center).clamp_min(0))
        c = torch.stack(centers)
        previous = None
        for step in range(1, 2 * limit + 1):
            labels = (x @ c.T).argmax(1)
            converged = previous is not None and torch.equal(labels, previous)
            if converged:
                break
            memberships = (torch.arange(m, device=device) == labels[:, None]).to(x.dtype)
            sums = memberships.T @ x
            bad = sums.norm(dim=1) <= 1e-12
            if bad.any():
                sums[bad] = x[torch.randint(len(x), (int(bad.sum()),), generator=rng, device=device)]
            c = torch.nn.functional.normalize(sums)
            previous = labels
        loss = (1 - (x @ c.T).amax(1)).mean().item()
        proof = dict(start=start, iterations=step, converged=converged, loss=loss)
        proofs.append(proof)
        if best is None or loss < best[1]["loss"]:
            best = c, proof
    return best[0], dict(best[1], seed=seed, starts=proofs)


def top2(scores):
    return np.argsort(-scores, axis=1, kind="stable")[:, :2]


def reconstruction(x, centers, chunk):
    """Nearest two and all-pairs oracle, with no normalization in the L2 loss."""
    c = centers.astype(np.float64)
    cosine = x @ centers.T
    ids = top2(cosine)
    xa = x.astype(np.float64)
    a, b = c[ids[:, 0]], c[ids[:, 1]]
    v = a - b
    denominator = np.einsum("ij,ij->i", v, v)
    t = np.divide(np.einsum("ij,ij->i", xa - b, v), denominator,
                  out=np.ones(len(x)), where=denominator > 1e-12).clip(0, 1)
    recon = b + t[:, None] * v
    d = np.einsum("ij,ij->i", xa - recon, xa - recon)
    norm = np.linalg.norm(recon, axis=1)
    angular = 1 - (np.einsum("ij,ij->i", xa, recon)
                   / np.where(norm > 1e-12, norm, np.nan)).clip(-1, 1)
    nearest1 = np.square(xa - a).sum(1)
    i, j = np.triu_indices(len(c), 1)
    pair_sq = np.square(c[i] - c[j]).sum(1)
    oracle = np.empty(len(x))
    for start in range(0, len(x), chunk):
        stop = min(start + chunk, len(x))
        rows = xa[start:stop]
        sim = rows @ c.T
        dist_b = np.square(rows).sum(1)[:, None] + np.square(c[j]).sum(1) - 2 * sim[:, j]
        numerator = sim[:, i] - sim[:, j] - np.einsum("ij,ij->i", c[j], c[i] - c[j])
        coef = np.divide(numerator, pair_sq, out=np.zeros_like(numerator),
                         where=pair_sq > 1e-12).clip(0, 1)
        oracle[start:stop] = (dist_b - 2 * coef * numerator + coef ** 2 * pair_sq).min(1).clip(0)
    if (np.any(d > nearest1 + 2e-6) or np.any(oracle > d + 2e-6)
            or len(c) == 2 and not np.allclose(d, oracle, atol=2e-6, rtol=0)):
        raise ValueError("Prototype reconstruction invariants failed")
    return d, dict(oracle=stats(oracle), angular=stats(angular[np.isfinite(angular)]),
                   nearest1=stats(nearest1), degenerate=int((denominator <= 1e-12).sum()),
                   zero_recon=int((norm <= 1e-12).sum()), both_coeff_gt_005=float(((t > .05) & (t < .95)).mean()))


def stats(x):
    if not len(x):
        return None
    q = np.quantile(x, [.1, .25, .5, .75, .9, .95])
    return dict(mean=float(np.mean(x)), p10=float(q[0]), median=float(q[2]),
                iqr=float(q[3]-q[1]), p90=float(q[4]), p95=float(q[5]))


class Blocks:
    def __init__(self, pids, seed, repeats=1000):
        _, self.index, self.counts = np.unique(pids, return_inverse=True, return_counts=True)
        n = len(self.counts)
        self.weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=repeats)
        self.sizes = self.weights @ self.counts

    def by_pid(self, values):
        return np.bincount(self.index, weights=values, minlength=len(self.counts))

    def equal(self, values):
        return float(np.mean(self.by_pid(values) / self.counts))

    def ci(self, values):
        return np.quantile((self.weights @ self.by_pid(values)) / self.sizes, [.025, .975]).tolist()


def entropy(p):
    y = p[p > 0]
    return float(-np.sum(y * np.log(y)))


def routing(fit, held, m, blocks, weights=None):
    for ids in (fit, held):
        if ids.shape[1:] != (2,) or (ids < 0).any() or (ids >= m).any() or (ids[:, 0] == ids[:, 1]).any():
            raise ValueError("Invalid Top-2 expert indices")
    order = np.argsort(-np.bincount(fit.ravel(), minlength=m), kind="stable")
    rank = np.argsort(order)
    sections = {}
    for section, ids in (("fit", fit), ("held", held)):
        n = len(ids)
        counts = np.stack([np.bincount(ids[:, r], minlength=m) for r in (0, 1)])
        pairs = np.bincount(ids[:, 0] * m + ids[:, 1], minlength=m*m).reshape(m, m)
        shares = counts.sum(0) / (2*n)
        h = entropy(shares)
        experts = [dict(expert=i, first=int(counts[0, i]), second=int(counts[1, i]),
                        first_rate=float(counts[0, i]/n), second_rate=float(counts[1, i]/n),
                        hit=float(2*shares[i]), slot=float(shares[i])) for i in range(m)]
        w = None if weights is None else weights[section]
        if w is not None:
            if w.shape != ids.shape or not np.isfinite(w).all() or np.min(w) < 0:
                raise ValueError("Invalid Router weights")
            sums = np.bincount(ids.ravel(), weights=w.ravel(), minlength=m)
            if sums.sum() <= 0:
                raise ValueError("No nonzero Router mass")
            for i, e in enumerate(experts):
                e.update(weight=float(sums[i]/sums.sum()),
                         mean_selected_weight=float(sums[i]/counts[:, i].sum()) if counts[:, i].any() else None)
        upper = np.triu(pairs + pairs.T, 1)
        pair_mass = upper[np.triu_indices(m, 1)] / n
        hit_rates = shares * 2
        sections[section] = dict(experts=experts, pairs=pairs.tolist(), unordered=upper.tolist(),
                                 pair_entropy=entropy(pair_mass), nonzero_pairs=int(np.count_nonzero(upper)),
                                 pair_condition=(pairs / np.maximum(pairs.sum(1, keepdims=True), 1)).tolist(),
                                 effective=float(np.exp(h)), entropy=h, effective_ratio=float(np.exp(h)/m),
                                 used=int(np.count_nonzero(shares)),
                                 hit_ge={str(t): int(np.sum(hit_rates >= t)) for t in (.01, .05, .10)},
                                 slot_min=float(shares.min()), slot_max=float(shares.max()),
                                 slot_cv=float(shares.std()/shares.mean()),
                                 slot_gini=float(np.abs(shares[:, None]-shares).sum()/(2*m)),
                                 ranked=order.tolist(), first_effective=float(np.exp(entropy(counts[0]/n))),
                                 second_effective=float(np.exp(entropy(counts[1]/n))))
        if w is not None:
            sections[section].update(weight_effective=float(np.exp(entropy(sums/sums.sum()))),
                                     weight_entropy=entropy(sums/sums.sum()), weight_sum=stats(w.sum(1)),
                                     weight_gap=stats(w[:, 0]-w[:, 1]), second_weight=stats(w[:, 1]),
                                     weak_second={str(a): float((w[:, 1] <= a).mean()) for a in (.01, .05, .10)})
    cover = []
    for keep in range(1, m+1):
        chosen = rank[held] < keep
        measures = dict(slot=chosen.mean(1), pair=chosen.all(1), any=chosen.any(1), none=~chosen.any(1))
        if weights is not None:
            w = weights["held"]
            measures["weight"] = (w * chosen).sum(1)
        row = dict(keep=keep)
        for kind, values in measures.items():
            row[kind] = float(values.mean())
            if kind == "weight" and not np.allclose(w.sum(1), 1):
                row["weight_global_share"] = float(values.sum()/w.sum())
            if kind != "weight" or np.allclose(w.sum(1), 1):
                row[f"{kind}_ci95"] = blocks.ci(values)
        cover.append(row)
    thresholds = {kind: {str(t): next((r["keep"] for r in cover if r[kind] >= t), None)
                         for t in (.80, .90, .95, .99)}
                  for kind in ("slot", "pair", "weight") if kind in cover[-1]}
    return dict(sections, coverage=cover, thresholds=thresholds)
