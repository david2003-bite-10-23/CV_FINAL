"""Predeclared CARGO clustering grids, stability and router associations."""
from itertools import combinations
from math import ceil
import warnings

import hdbscan
import numpy as np
from scipy.special import xlogy
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score, pairwise_distances,
                             silhouette_score)
from sklearn.mixture import GaussianMixture

SEEDS = (42, 43, 44, 45, 46)
SPACES = ("raw", "sphere", "pca32", "pca64", "pca128", "pca64_sphere", "logits_centered", "logits_raw")
GROUPS = ("shared", "aerial", "ground")


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def stratified(ids, views, limit, seed=42, balanced=False):
    """Round-robin over identity/view strata, or proportional sampling for the main grid."""
    rng = np.random.default_rng(seed)
    if limit >= len(ids) and not balanced:
        return np.arange(len(ids))
    buckets = {}
    for i in rng.permutation(len(ids)):
        buckets.setdefault((ids[i], views[i]), []).append(i)
    groups = list(buckets.values())
    if balanced:
        return np.sort([group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)][:limit])
    sizes = np.asarray([len(x) for x in groups])
    quotas = sizes * (limit / len(ids))
    counts = quotas.astype(int)
    order = np.argsort(-(quotas-counts), kind="stable")
    counts[order[:limit-counts.sum()]] += 1
    return np.sort([i for group, count in zip(groups, counts, strict=True) for i in group[:count]])


class Spherical:
    def __init__(self, k, seed, starts, iterations):
        self.k, self.seed, self.starts, self.iterations = k, seed, starts, iterations

    def fit(self, x):
        rng = np.random.default_rng(self.seed)
        best = np.inf
        for _ in range(self.starts):
            center = [x[rng.integers(len(x))]]
            nearest = np.clip(1-x@center[0], 0, 2)
            while len(center) < self.k:
                prob = nearest.sum(dtype=np.float64)
                idx = rng.choice(len(x), p=nearest.astype(np.float64)/prob) if prob > 0 else rng.integers(len(x))
                center.append(x[idx])
                nearest = np.minimum(nearest, np.clip(1-x@center[-1], 0, 2))
            center = np.asarray(center)
            old = None
            for iteration in range(self.iterations):
                similarity = x @ center.T
                labels = similarity.argmax(1)
                converged = np.array_equal(old, labels)
                if converged:
                    break
                updated = np.zeros_like(center)
                np.add.at(updated, labels, x)
                empty = np.linalg.norm(updated, axis=1) <= 1e-12
                updated[empty] = x[rng.integers(len(x), size=empty.sum())]
                center = normalized(updated)
                old = labels
            loss = float(np.maximum(1-(x@center.T).max(1), 0).sum(dtype=np.float64))
            if loss < best:
                best, self.centers, self.converged = loss, center.copy(), converged
        self.loss = best
        return self

    def predict(self, x):
        return (x@self.centers.T).argmax(1)

    def score_loss(self, x):
        return float(np.maximum(1-(x@self.centers.T).max(1), 0).sum(dtype=np.float64))


def fit(x, method, params, seed, plan):
    k = params.get("k")
    if method == "KMeans":
        model = KMeans(n_clusters=k, random_state=seed, n_init=plan["starts"], max_iter=plan["iterations"]).fit(x)
        return model, model.predict, model.inertia_, model.n_iter_ < plan["iterations"]
    if method == "Spherical":
        model = Spherical(k, seed, plan["starts"], plan["iterations"]).fit(x)
        return model, model.predict, model.loss, model.converged
    if method == "GMM":
        model = GaussianMixture(n_components=k, covariance_type=params["covariance"], reg_covar=params["reg"],
                                random_state=seed, n_init=plan["gmm_starts"],
                                max_iter=plan["iterations"]).fit(x)
        return model, model.predict, None, model.converged_
    if method == "HDBSCAN":
        size = max(10, ceil(len(x)*params["fraction"]))
        model = hdbscan.HDBSCAN(min_cluster_size=size, min_samples=params["min_samples"], prediction_data=True,
                                core_dist_n_jobs=1, cluster_selection_method=params["selection"],
                                allow_single_cluster=params["allow_single"]).fit(np.ascontiguousarray(x,dtype=np.float64))

        def predict(data):
            if not len(model.cluster_persistence_):
                return np.full(len(data), -1, dtype=int)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Clusterer does not have any defined clusters")
                return hdbscan.approximate_predict(model, np.ascontiguousarray(data,dtype=np.float64))[0]
        return model, predict, None, True
    raise ValueError(method)


def score(pred, positions, distances, x, cosine):
    labels = pred[positions]
    valid = labels >= 0
    groups = np.unique(labels[valid])
    result = dict(silhouette=None, db=None, ch=None, coverage=float((pred>=0).mean()),
                  sizes=np.bincount(pred[pred>=0]).tolist(), noise=float((pred<0).mean()))
    if 1 < len(groups) < valid.sum():
        result["silhouette"] = float(silhouette_score(distances[np.ix_(valid,valid)], labels[valid], metric="precomputed"))
        if not cosine:
            result.update(db=float(davies_bouldin_score(x[positions][valid], labels[valid])),
                          ch=float(calinski_harabasz_score(x[positions][valid], labels[valid])))
    result["tiny"] = {str(q): sum(n / max(1, len(pred)) < q for n in result["sizes"] if n)
                      for q in (.005, .01, .02)}
    return result


def null_sample(x, method, rng):
    if method == "KMeans":
        low, high = x.min(0), x.max(0)
        return rng.uniform(low, high, size=x.shape).astype("float32")
    resultant = x.mean(0)
    r = min(.9999, float(np.linalg.norm(resultant)))
    shift = resultant * (np.sqrt(x.shape[1]/max(1-r*r, 1e-6)))
    return normalized(rng.standard_normal(x.shape, dtype=np.float32)+shift)


def gap(x, method, params, observed_loss, plan, count):
    values = []
    for replicate in range(count):
        ref = null_sample(x, method, np.random.default_rng(4200+replicate))
        _, _, loss, _ = fit(ref, method, params, 4200+replicate, plan)
        values.append(np.log(max(loss, 1e-12)))
    return float(np.mean(values)-np.log(max(observed_loss, 1e-12))), float(np.std(values, ddof=1)*np.sqrt(1+1/count))


def gap_choice(rows):
    candidates = [row for row in rows if row.get("gap") is not None and row["converged"]]
    for a,b in zip(candidates,candidates[1:]):
        if a["params"]["k"]+1 == b["params"]["k"] and a["gap"] >= b["gap"]-b["gap_se"]:
            return a["params"]["k"]
    return candidates[-1]["params"]["k"] if candidates else None


def ari_summary(labels, drop_noise=False):
    values = []
    for a,b in combinations(labels,2):
        keep = (a>=0)&(b>=0) if drop_noise else np.ones(len(a),bool)
        if keep.sum() > 1 and (not drop_noise or (len(np.unique(a[keep]))>1 and len(np.unique(b[keep]))>1)):
            values.append(adjusted_rand_score(a[keep],b[keep]))
    return [float(x) for x in np.quantile(values,[.25,.5,.75])] if values else None


def stability(x, y, ids, method, params, plan, positions, distances, cosine):
    labels, seed_scores, subsamples = [], [], []
    people = np.unique(ids)
    for seed in SEEDS:
        _, predict, _, _ = fit(x,method,params,seed,plan)
        pred = predict(y)
        labels.append(pred)
        seed_scores.append(score(pred,positions,distances,y,cosine)["silhouette"])
        chosen = np.random.default_rng(1000+seed).choice(people,max(1,int(.8*len(people))),replace=False)
        _, predict, _, _ = fit(x[np.isin(ids,chosen)],method,params,seed,plan)
        subsamples.append(predict(y))
    return dict(seed_ari=ari_summary(labels), id_ari=ari_summary(subsamples), seed_silhouette=seed_scores,
                seed_non_noise_ari=ari_summary(labels,True) if method=="HDBSCAN" else None,
                id_non_noise_ari=ari_summary(subsamples,True) if method=="HDBSCAN" else None,
                id_coverage=[float((item>=0).mean()) for item in subsamples])


def representations(cache, fit_mask):
    raw = np.ascontiguousarray(cache["z"])
    dimension = min(128, int(fit_mask.sum())-1, raw.shape[1])
    pca = PCA(n_components=dimension, svd_solver="randomized", random_state=42).fit(raw[fit_mask])
    projected = pca.transform(raw)
    rank = int(np.count_nonzero(pca.singular_values_ > pca.singular_values_[0]*np.finfo(np.float32).eps))
    pca_out = {f"pca{k}": projected[:,:min(k,rank)] for k in (32,64,128)}
    yield "raw",raw,{}
    yield "sphere",normalized(raw),{"zero_vectors":int((np.linalg.norm(raw,axis=1)<1e-12).sum())}
    for name, data in pca_out.items():
        yield name,np.ascontiguousarray(data),{"pca_dim":data.shape[1],"pca_evr":float(pca.explained_variance_ratio_[:data.shape[1]].sum())}
    data = normalized(pca_out["pca64"])
    yield "pca64_sphere",np.ascontiguousarray(data),{"pca_dim":data.shape[1],
        "pca_evr":float(pca.explained_variance_ratio_[:data.shape[1]].sum())}
    yield "logits_centered",np.ascontiguousarray(cache["centered"]),{}
    yield "logits_raw",np.ascontiguousarray(cache["logits"]),{}


def router_summary(cache):
    ids, weights, p = cache["ids"], cache["weights"], cache["probs"].astype(np.float64)
    n,e = p.shape
    count = np.bincount(ids.ravel(),minlength=e)
    weighted = np.bincount(ids.ravel(),weights=weights.ravel(),minlength=e)
    f = count/(2*n)
    q = weighted/weighted.sum()
    pair = np.sort(ids,axis=1)
    all_pairs, occurrence = np.unique(pair,axis=0,return_counts=True)
    order = np.sort(cache["logits"],axis=1)
    importance = p.mean(0)
    return dict(n=n, experts=e, count=count.tolist(), dispatch=f.tolist(), activation=(count/n).tolist(),
                gate_share=q.tolist(), probability=importance.tolist(), never=int((count==0).sum()),
                near_idle={str(v):int((f<v).sum()) for v in (.005,.01,.02)},
                effective_dispatch=float(np.exp(-xlogy(f,f).sum())),
                effective_weight=float(np.exp(-xlogy(q,q).sum())),
                top2_dispatch=float(np.sort(f)[-2:].sum()),
                entropy=float(-xlogy(p,p).sum(1).mean()),
                margin=float((order[:,-2]-order[:,-3]).mean()) if e>=3 else None,
                pair_counts={f"{a}/{b}":int(c) for (a,b),c in zip(all_pairs,occurrence)},
                balance_raw=float(e*np.square(importance/(importance.sum()+1e-6)).sum()),
                balance_weighted=float(.0001*e*np.square(importance/(importance.sum()+1e-6)).sum()))


def association(cache, labels, metadata):
    e = cache["probs"].shape[1]
    pairs = np.sort(cache["ids"],axis=1).astype(np.int64)
    pair = pairs[:,0]*e+pairs[:,1]
    clusters = []
    for i in np.unique(labels):
        mask = labels==i
        part = [r for r,keep in zip(metadata,mask) if keep]
        info = router_summary(cache[mask])
        clusters.append(dict(cluster=int(i), n=int(mask.sum()), dispatch=info["dispatch"],
                             gate_share=info["gate_share"], pairs=info["pair_counts"],
                             views={v:sum(r[3]==v for r in part) for v in ("Aerial","Ground")},
                             cameras={str(v):sum(r[2]==v for r in part) for v in sorted({r[2] for r in part})},
                             people=len({r[1] for r in part}),
                             max_pid_share=max(np.unique([r[1] for r in part],return_counts=True)[1])/len(part)))
    constant = len(np.unique(pair))<2 or len(np.unique(labels))<2
    nmi = 0. if constant else normalized_mutual_info_score(labels,pair)
    ami = 0. if constant else adjusted_mutual_info_score(labels,pair)
    rng = np.random.default_rng(42)
    block = np.asarray([f"{r[1]}:{r[3]}" for r in metadata])
    _, inv = np.unique(block,return_inverse=True)
    by_block = np.split(np.argsort(inv),np.cumsum(np.bincount(inv))[:-1])
    null = []
    if not constant:
        for _ in range(100):
            perm = pair.copy()
            for inds in by_block:
                perm[inds] = rng.permutation(pair[inds])
            null.append(normalized_mutual_info_score(labels,perm))
    return dict(nmi=nmi, ami=ami, constant_pair_or_cluster=constant,
                permutation="within PID and view", null_nmi=float(np.mean(null)) if null else None,
                null_p=(1+sum(v>=nmi for v in null))/101 if null else None, clusters=clusters)
