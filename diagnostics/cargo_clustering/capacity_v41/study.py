"""Clustering, capacity comparisons and control analyses."""
import numpy as np
import torch
from hdbscan import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture

from numerics import Blocks, reconstruction, spherical, stats, top2, unit


def nearest(train, held, chunk):
    neighbors = []
    n = min(len(train), 50)
    for x in held.split(chunk):
        neighbors.append((x @ train.T).topk(n, dim=1, sorted=True).indices.cpu().numpy())
    return np.concatenate(neighbors)


def silhouette(x, labels, centers, chunk):
    device = x.device
    membership = torch.as_tensor(labels[:, None] == np.arange(centers), device=device, dtype=x.dtype)
    count = membership.sum(dim=0)
    scores, intra, inter = [], [], []
    if (count > 0).sum() < 2:
        return dict(silhouette=None, intra=None, inter=None)
    for start in range(0, len(x), chunk):
        block = x[start:start+chunk]
        index = torch.arange(len(block), device=device)
        lab = torch.as_tensor(labels[start:start+len(block)], device=device)
        d = (1 - block @ x.T).clamp(0, 2)
        d[index, start+index] = 0
        sums = d @ membership
        within = sums[index, lab] / (count[lab] - 1).clamp_min(1)
        means = sums / count.clamp_min(1)
        means[:, count == 0] = torch.inf
        means[index, lab] = torch.inf
        outside = means.min(dim=1).values
        score = (outside - within) / torch.maximum(outside, within).clamp_min(1e-12)
        scores.extend(torch.where(count[lab] > 1, score, 0).cpu().tolist())
        intra.extend(within.cpu().tolist())
        inter.extend(outside.cpu().tolist())
    return dict(silhouette=stats(scores), intra=stats(intra), inter=stats(inter))


def contingency(labels, values):
    keys, index = np.unique(values, return_inverse=True, axis=0)
    table = np.zeros((labels.max()+1, len(keys)), dtype=int)
    np.add.at(table, (labels, index), 1)
    # Do not export the actual PID strings.
    return dict(categories=len(keys), counts=table.tolist(),
                ami=float(adjusted_mutual_info_score(labels, index)),
                nmi=float(normalized_mutual_info_score(labels, index)))


def stability(train, held, fit_pid, labels, m, seed, progress):
    people = np.unique(fit_pid)
    results, predictions = [], []
    for i in range(10):
        progress(f"M={m} PID 重抽 {i+1}/10")
        s = seed + 1000 + i
        chosen = np.random.default_rng(s).choice(people, max(1, int(.8*len(people))), replace=False)
        c, proof = spherical(train[np.isin(fit_pid, chosen)], m, s, starts=1)
        fit_predictions = (held @ c.T).argmax(1).cpu().numpy()
        predictions.append(c.cpu().numpy())
        results.append(dict(seed=s, converged=proof["converged"],
            ari=float(adjusted_rand_score(labels, fit_predictions)),
            ami=float(adjusted_mutual_info_score(labels, fit_predictions))))
    return results, predictions


def geometry(train, held, fit_meta, held_meta, centers, neighbors, chunk):
    a, b = (x.cpu().numpy() for x in (train, held))
    m = len(centers)
    fit_labels = (a @ centers.T).argmax(1)
    cosine = b @ centers.T
    ids = top2(cosine)
    labels = ids[:, 0]
    score = silhouette(held, labels, m, chunk)
    score.update(angular=stats(np.clip(1-cosine.max(1), 0, 2)),
                 fit_sizes=np.bincount(fit_labels, minlength=m).tolist(),
                 held_sizes=np.bincount(labels, minlength=m).tolist(),
                 centroid_cosine=(centers @ centers.T).tolist(),
                 cosine_gap=stats(np.take_along_axis(cosine, ids, axis=1) @ np.array([1., -1.])),
                 held_association={key: contingency(labels, held_meta[:, index])
                                   for key, index in (("pid", 0), ("camera", 1), ("view", 2))})
    score["neighbors"] = {}
    for n in (10, 30, 50):
        if neighbors.shape[1] < n:
            continue
        local = fit_labels[neighbors[:, :n]]
        purity = (local == labels[:, None]).mean(1)
        score["neighbors"][str(n)] = dict(purity=stats(purity), cross_group=stats(1-purity))
    return score, labels


def capacity(errors, blocks, eligible):
    first = errors[2].mean()
    usable = {m: errors[m].mean() for m in eligible}
    best = min(usable.values()) if usable else None
    rows = []
    for m, v in sorted(errors.items()):
        mean = v.mean()
        rows.append(dict(m=m, **stats(v), pid_equal=blocks.equal(v), ci95=blocks.ci(v),
                         relative_m2=float(mean / first) if first > 1e-12 else None,
                         relative_m1=float(mean / errors[1].mean()) if errors[1].mean() > 1e-12 else None))
    comparisons = []
    pairs = [(m, m+1) for m in range(2, 16)] + [(2,4), (4,6), (6,8), (8,16)]
    for a, b in pairs:
        if a not in errors or b not in errors:
            continue
        d = errors[a] - errors[b]
        baseline = errors[a].mean()
        comparisons.append(dict(start=a, end=b, delta=float(d.mean()), ci95=blocks.ci(d),
                                relative=float(d.mean()/baseline) if baseline > 1e-12 else None))
    denominator = first - best if best is not None else 0.
    boundary = bool(usable and min(usable, key=usable.get) == 16)
    knee = None
    if len(usable) >= 3 and denominator > 1e-12 and 2 in usable:
        endpoint = max(usable)
        endpoint_gain = first - usable[endpoint]
        if endpoint_gain > 1e-12:
            distance = {m: (first - value) / endpoint_gain - (m - 2) / (endpoint - 2)
                        for m, value in usable.items() if 2 < m < endpoint}
            if distance and max(distance.values()) >= .10:
                knee = max(distance, key=distance.get)
    def threshold(target):
        return next((m for m, value in sorted(usable.items()) if value <= target), None)
    return dict(rows=rows, comparisons=comparisons, upper_boundary=boundary,
                elbow_m=knee, elbow_rule="normalized endpoint chord, minimum vertical advantage 0.10; descriptive",
                gain_threshold={str(t): threshold(first-t*denominator) if denominator>1e-12 else None
                                for t in (.8,.9,.95)},
                tolerance={str(t): threshold(best*(1+t)) if best is not None else None for t in (.02,.05,.10)})


def structure(train, held, seed, progress=lambda phase: None):
    """Fitting PCA, density and Gaussian overlap; held is transformed only."""
    progress("PCA")
    pca = PCA(n_components=min(128, train.shape[1], len(train)-1), svd_solver="randomized", random_state=seed)
    a = pca.fit_transform(train)
    b = pca.transform(held)
    ratios = pca.explained_variance_ratio_
    p = ratios / ratios.sum()
    h = -np.sum(p[p > 0]*np.log(p[p > 0]))
    d = min(64, a.shape[1])
    x, y = a[:, :d], b[:, :d]
    progress("HDBSCAN")
    density = HDBSCAN(min_cluster_size=max(10, int(.01*len(x))), min_samples=10,
                      metric="euclidean", algorithm="boruvka_balltree",
                      core_dist_n_jobs=1).fit(x.astype(np.float64))
    progress("GMM")
    gmm = []
    for m in (2, 4, 6, 8):
        model = GaussianMixture(n_components=m,covariance_type="diag", random_state=seed, reg_covar=1e-6).fit(x)
        gmm.append(dict(m=m, converged=bool(model.converged_), held_loglik=model.score(y),
                        fit_aic=model.aic(x), fit_bic=model.bic(x)))
    return dict(pca_dimensions=a.shape[1], pca_explained={str(k): float(ratios[:k].sum())
                for k in (32,64,128) if k<=len(ratios)}, pca_effective_rank=float(np.exp(h)),
                hdbscan=dict(fit_groups=int(len(set(density.labels_)-{-1})), dimensions=d,
                             metric="euclidean", algorithm="boruvka_balltree",
                             min_cluster_size=int(density.min_cluster_size),
                             fit_noise=float((density.labels_==-1).mean()), held_assignment="NOT_RUN"),
                gmm=gmm), b[:, :2]


def reference(train, held, seed, chunk, progress=lambda m: None):
    """Single covariance-matched Gaussian on the unit sphere, fitting-only covariance."""
    rng = np.random.default_rng(seed)
    a = train.cpu().numpy()
    mu = a.mean(0)
    transform = np.linalg.cholesky(np.atleast_2d(np.cov(a, rowvar=False)) + np.eye(a.shape[1])*1e-7)
    sample = lambda n: torch.as_tensor(unit((rng.normal(size=(n, a.shape[1])) @ transform.T + mu).astype("f4")),
                                      device=train.device)
    fit, test = sample(len(train)), sample(len(held))
    results = []
    for m in (2, 4, 6, 8, 16):
        progress(m)
        c, proof = spherical(fit, m, seed, starts=10)
        labels = (test @ c.T).argmax(1).cpu().numpy()
        results.append(dict(m=m, seed=seed, converged=proof["converged"], **silhouette(test, labels, m, chunk)))
    return results


if __name__ == "__main__":
    from pathlib import Path
    import json
    import sys

    from threadpoolctl import threadpool_limits

    folder, seed, threads = sys.argv[1:]
    folder = Path(folder)
    with threadpool_limits(limits=int(threads)):
        result, projection = structure(np.load(folder / "fit.npy", allow_pickle=False),
            np.load(folder / "held.npy", allow_pickle=False), int(seed),
            lambda phase: (folder / f"{phase}.phase").touch())
    (folder / "structure.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    np.save(folder / "projection.npy", projection)
