"""Repeatable model search for a single representation, with restart at grid rows."""
from itertools import product
from pathlib import Path
import warnings

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.exceptions import ConvergenceWarning

from visa_workspace.spec import digest, put, read
from clustering import association, fit, gap, gap_choice, score, stability, stratified

FULL = dict(k=16, expansion=[24,32], starts=20, iterations=300, gmm_starts=3,
            null=10, null_retry=30, pair_sample=4000, mixture_sample=20000,
            fractions=[.005,.01,.02,.05], min_samples=[5,15,30])
SMOKE = dict(k=3, expansion=[], starts=2, iterations=30, gmm_starts=1,
             null=2, null_retry=2, pair_sample=64, mixture_sample=120,
             fractions=[.05], min_samples=[5])


def space_search(name, data, cache, meta, fit_mask, output, plan, report, progress, sensitivities=False):
    folder = output / name
    folder.mkdir(parents=True,exist_ok=True)
    y = data[~fit_mask]
    fit_meta = [m for m, keep in zip(meta,fit_mask) if keep]
    held_meta = [m for m, keep in zip(meta,fit_mask) if not keep]
    fit_ids, held_ids = (np.asarray([row[1] for row in rows]) for rows in (fit_meta,held_meta))
    fit_views, held_views = (np.asarray([row[3] for row in rows]) for rows in (fit_meta,held_meta))
    positions = stratified(held_ids,held_views,plan["pair_sample"],balanced=True)
    metric = "cosine" if name in ("sphere","pca64_sphere") else "euclidean"
    cosine = metric=="cosine"
    distances = pairwise_distances(y[positions],metric=metric)
    np.fill_diagonal(distances,0)
    primary = "Spherical" if cosine else "KMeans"
    main = name in ("raw","sphere")
    caps = plan["mixture_sample"]
    all_x = data[fit_mask]
    mix = stratified(fit_ids,fit_views,caps)
    variants = {primary: (all_x,fit_ids)}
    if name in ("pca32","pca64"):
        variants["GMM"] = (all_x[mix],fit_ids[mix])
    if name in ("pca32","pca64","pca64_sphere"):
        variants["HDBSCAN"] = (all_x[mix],fit_ids[mix])
    rows, selected = [], []
    for method_index,(method,(x,ids)) in enumerate(variants.items()):
        method_label = f"{name}/{method}"
        def update(fraction, detail, cached=False):
            progress(f"{method_label} {detail}",(method_index+fraction)/len(variants),cached)

        update(0, "開始")
        current = []
        grids = []
        if method=="GMM":
            grids = [dict(covariance=c,reg=r) for c,r in product(("diag","tied"),(1e-6,1e-4))]
        elif method=="HDBSCAN":
            grids = [dict(fraction=f,min_samples=m,selection=s,allow_single=a)
                     for f,m,s,a in product(plan["fractions"], plan["min_samples"], ("eom","leaf"), (False,True))]
        else:
            grids = [{}]
        max_k = min(plan["k"],len(x)-1)
        grid_total = len(grids) * (1 if method=="HDBSCAN" else max_k)
        grid_done = 0

        def planned_row(params, null_count=0):
            nonlocal grid_done
            token = digest([method,params])[:20]
            path = folder / f"{method}-{token}.json"
            prior = read(path)
            cached = bool(prior and (not null_count or prior.get("null_replicates",0)>=null_count or prior["status"]=="FAILED"))
            update(.75*grid_done/max(1,grid_total),f"搜尋 {grid_done+1}/{grid_total}")
            result = prior if cached else grid_row(params,null_count,path)
            grid_done += 1
            update(.75*grid_done/max(1,grid_total),f"搜尋 {grid_done}/{grid_total}",cached)
            return result

        for settings in grids:
            def grid_row(params, null_count, path):
                row = dict(method=method,space=name,params=params,fit_n=len(x),held_n=len(y),status="DONE")
                try:
                    with warnings.catch_warnings(record=True) as failures:
                        warnings.simplefilter("always",ConvergenceWarning)
                        model,predict,loss,converged = fit(x,method,params,42,plan)
                        held = predict(y)
                        row.update(score(held,positions,distances,y,cosine),loss=loss,converged=bool(converged))
                        if method=="GMM":
                            row.update(bic=float(model.bic(x)),held_loglik=float(model.score(y)))
                        if method=="HDBSCAN":
                            row.update(persistence=model.cluster_persistence_.tolist(),
                                       fit_clusters=len(model.cluster_persistence_),
                                       fit_coverage=float((model.labels_>=0).mean()),
                                       min_cluster_size=max(10,int(np.ceil(len(x)*params["fraction"]))))
                        if null_count:
                            row["gap"],row["gap_se"] = gap(x,method,params,loss,plan,null_count)
                            row["null_replicates"] = null_count
                        row["warnings"] = sorted({str(w.message) for w in failures})
                except (ArithmeticError, ValueError, RuntimeError) as error:
                    row.update(status="FAILED",error=f"{type(error).__name__}: {error}")
                put(path,row)
                return row

            if method=="HDBSCAN":
                current.append(planned_row(settings))
                continue
            subset=[]
            start=1
            for stop in (max_k, *(min(k,len(x)-1) for k in plan["expansion"])):
                if stop < start:
                    break
                if start>1:
                    grid_total += stop-start+1
                subset.extend(planned_row(dict(settings,k=k),plan["null"] if main and method==primary else 0)
                              for k in range(start,stop+1))
                valid = [r for r in subset if r["status"]=="DONE" and r["converged"]]
                quality = [r for r in valid if r["silhouette"] is not None]
                at_edge = bool(quality and max(quality,key=lambda r:r["silhouette"])["params"]["k"]==stop)
                if method=="GMM":
                    at_edge |= bool(valid and min(valid,key=lambda r:r["bic"])["params"]["k"]==stop)
                elif main:
                    at_edge |= gap_choice(valid)==stop
                if not at_edge:
                    break
                start=stop+1
            if main and method==primary and plan["null_retry"] > plan["null"]:
                good = [r for r in subset if r["status"]=="DONE" and r["converged"] and r["silhouette"] is not None]
                quality_k = max(good,key=lambda r:r["silhouette"])["params"]["k"] if good else None
                choice = gap_choice(subset)
                if quality_k != choice or choice==subset[-1]["params"]["k"]:
                    grid_total += len(subset)
                    subset = [planned_row(r["params"],plan["null_retry"]) for r in subset]
            current.extend(subset)
        good = [r for r in current if r["status"]=="DONE" and r["converged"]]
        quality = [r for r in good if r["silhouette"] is not None]
        chosen = []
        if method=="GMM" and good:
            best = min(r["bic"] for r in good)
            chosen = [r for r in good if r["bic"] <= best+10]
        elif method=="HDBSCAN":
            # One strongest persistence setting per observed group count within each coverage category.
            by_count = {}
            for r in good:
                key = (r["fit_clusters"],r["coverage"]>=.8)
                rank = (float(np.mean(r["persistence"])) if r["persistence"] else 0.,r["coverage"])
                if key not in by_count or rank>by_count[key][0]:
                    by_count[key]=(rank,r)
            chosen=[r for _,r in by_count.values()]
        else:
            best = max((r["silhouette"] for r in quality),default=-np.inf)
            gap_k = gap_choice(good)
            chosen = [r for r in good if (r["silhouette"] is not None and r["silhouette"]>=best-.02)
                      or r["params"]["k"]==gap_k]
        for candidate_number,r in enumerate(chosen,1):
            token = digest([method,r["params"]])[:20]
            path = folder / f"selected-{method}-{token}.json"
            detail = read(path)
            cached = detail is not None
            if detail is None:
                update(.75+.25*(candidate_number-1)/len(chosen),f"穩定性 {candidate_number}/{len(chosen)}")
                try:
                    # The original fixed seed model supplies association and cross-run assignments.
                    _,predict,_,_ = fit(x,method,r["params"],42,plan)
                    labels = predict(y)
                    st = stability(x,y,ids,method,r["params"],plan,positions,distances,cosine)
                    detail = dict(stability=st, held_file=f"{name}/labels-{method}-{token}.npy")
                    np.save(output / detail["held_file"],labels,allow_pickle=False)
                    mask = labels>=0
                    detail["held_clusters"] = len(np.unique(labels[mask]))
                    # Keep association out of hyperparameter selection.
                    if name in ("raw","sphere","pca32","pca64","pca64_sphere"):
                        detail["held_association"] = association(cache[~fit_mask],labels,held_meta)
                        detail["fit_association"] = association(cache[fit_mask],predict(all_x),fit_meta)
                    if sensitivities and main:
                        limits = min(len(all_x),caps)
                        index = stratified(fit_ids,fit_views,limits,balanced=True)
                        samples = {"id_view_strata":index}
                        if set(fit_views)=={"Aerial","Ground"}:
                            n = min(limits//2,(fit_views=="Aerial").sum(),(fit_views=="Ground").sum())
                            samples["equal_view"] = np.concatenate([i[stratified(fit_ids[i],fit_views[i],n,balanced=True)]
                               for v in ("Aerial","Ground") for i in [np.flatnonzero(fit_views==v)]])
                        from sklearn.metrics import adjusted_rand_score
                        detail["balanced"]={}
                        for label,index in samples.items():
                            _,predict_alt,_,_ = fit(all_x[index],method,r["params"],42,plan)
                            alternate = predict_alt(y)
                            detail["balanced"][label] = dict(fit_n=len(index),ari=float(adjusted_rand_score(labels,alternate)),
                                silhouette=score(alternate,positions,distances,y,cosine)["silhouette"])
                except (ValueError,RuntimeError,ArithmeticError) as error:
                    detail = dict(status="PARTIAL",error=str(error))
                put(path,detail)
            r["selection"] = detail
            selected.append(r)
            update(.75+.25*candidate_number/len(chosen),f"穩定性 {candidate_number}/{len(chosen)}",cached)
        rows.extend(current)
        update(1,"完成")
    return dict(space=name, transform=report, score_sample=len(positions), rows=rows, selected=selected)
