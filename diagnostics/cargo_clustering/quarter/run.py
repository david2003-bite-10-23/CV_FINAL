"""Small CARGO routing study using a shared 25% sample and one algorithm."""
import argparse
from pathlib import Path
import re
import sys

DIAGNOSTICS = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(DIAGNOSTICS))
from run import cached_features

import numpy as np
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from clustering import GROUPS, Spherical, ari_summary, normalized, router_summary, score
from inputs import MODELS, WORK
from progress import Progress
from report import table
from visa_workspace.spec import digest, put, read, sha

K_VALUES = tuple(range(1,9))
SEEDS = (43,44,45)
FIT_STARTS = 2
FIT_STEPS = 60


def quarter(rows):
    rng = np.random.default_rng(42)
    sample = np.zeros(len(rows),dtype=bool)
    for part in ("fit","held"):
        by_camera={}
        for i,row in enumerate(rows):
            if row[4]==part:
                by_camera.setdefault((row[3],row[2]),[]).append(i)
        strata = [by_camera[k] for k in sorted(by_camera)]
        quota = np.asarray([len(s) for s in strata],dtype=float)*.25
        count = quota.astype(int)
        order = np.argsort(-(quota-count),kind="stable")
        count[order[:round(quota.sum())-count.sum()]]+=1
        for candidates,n in zip(strata,count,strict=True):
            sample[rng.choice(candidates,size=n,replace=False)]=True
    return sample


def analyze(cache, meta, out, tick):
    fit = np.asarray([r[4]=="fit" for r in meta])
    train = normalized(np.ascontiguousarray(cache["z"][fit]))
    held = normalized(np.ascontiguousarray(cache["z"][~fit]))
    positions = np.sort(np.random.default_rng(42).choice(len(held),min(800,len(held)),replace=False))
    distances = pairwise_distances(held[positions],metric="cosine")
    np.fill_diagonal(distances,0.)
    metrics = []
    for k in K_VALUES:
        tick((k-1)/11,f"K={k} / 8")
        file = out/f"K{k:02}.json"
        record = read(file)
        if record is None:
            model = Spherical(k,42,FIT_STARTS,FIT_STEPS).fit(train)
            record = dict(k=k,converged=bool(model.converged),loss=model.score_loss(held)/len(held),
                          **score(model.predict(held),positions,distances,held,True))
            put(file,record)
        metrics.append(record)
    candidates = [r for r in metrics if r["converged"] and r["silhouette"] is not None and r["silhouette"]>0]
    selected = None
    if candidates:
        best = max(r["silhouette"] for r in candidates)
        chosen = min((r for r in candidates if r["silhouette"]>=best-.01),key=lambda r:r["k"])
        k = chosen["k"]
        pids = np.asarray([r[1] for r in meta])[fit]
        people = np.unique(pids)
        predictions = []
        for index,seed in enumerate(SEEDS):
            tick((8+index)/11,f"K={k} 穩定性 {index+1}/{len(SEEDS)}")
            resample = np.random.default_rng(seed).choice(people,max(k,int(.8*len(people))),replace=False)
            model = Spherical(k,seed,1,FIT_STEPS).fit(train[np.isin(pids,resample)])
            predictions.append(model.predict(held))
        ari = ari_summary(predictions)
        tiny = min(n for n in chosen["sizes"] if n)/len(held)
        boundary = k==max(K_VALUES) or max(candidates,key=lambda r:r["silhouette"])["k"]==max(K_VALUES)
        selected = dict(k=k,ari=ari,tiny=tiny,boundary=boundary,
                        candidate=bool(ari and ari[1]>=.7 and tiny>=.01 and not boundary))
    tick(1.,"完成")
    return dict(fit_n=int(fit.sum()),held_n=int((~fit).sum()),score_n=len(positions),
                grid=metrics,selection=selected,routing=router_summary(cache))


def report(output, source):
    results=[]
    details=[]
    for cid in MODELS:
        for group in GROUPS:
            r=read(output/cid/group/"summary.json")
            if r is None:
                results.append((cid,group,"待執行",None,None,None,None,None))
                continue
            selected = r["selection"] or {}
            route=r["routing"]
            results.append((cid,group,r["fit_n"],r["held_n"],selected.get("k"),selected.get("ari"),
                            selected["k"] if selected.get("candidate") else "未定",
                            [route["effective_dispatch"],route["effective_weight"]]))
            details += [f"## {cid}／{group}",""]
            if selected.get("boundary"):
                details += ["最高分或代表 K 觸及搜尋上限，群數待查。",""]
            details += table(["K","Converged","Held-out Silhouette","Angular loss","群大小"],
                              [(v["k"],v["converged"],v["silhouette"],v["loss"],v["sizes"]) for v in r["grid"]])
            details += table(["Expert","選取數","派送 %","權重 %"],
                [(i,n,100*route["dispatch"][i],100*route["gate_share"][i]) for i,n in enumerate(route["count"])])
    lines=["# CARGO ETGM 25% 抽樣診斷","",
           f"資料來源 {source}。以 seed 42 按 fitting／held-out 分割及視角、相機比例各抽約 25%。四份權重共用同一批圖。Shared 用全部抽樣圖，Aerial／Ground 用對應視角。","",
           "僅做 Spherical K-means。每組 K=1–8，各兩次初始化，迭代上限 60。K=1 只呈現 angular loss。其餘依 held-out cosine Silhouette 初篩，距最高分 0.01 內取較小 K，再以三次 80% fitting-ID 抽樣評估 ARI。","",
           "此版用於探索性篩選。ARI 中位數至少 .70、最小群至少 1%、且最佳分離度未觸及搜尋上限時，才列探索候選。既有模型的派送和權重依同一批 25% 影像計算。",""]
    lines+=table(["權重","Router","Fit 影像","Held 影像","代表 K","ARI Q1／中位／Q3","探索候選","E_eff 派送／權重"],results)
    path=DIAGNOSTICS/"CARGO_CLUSTERING_25P_REPORT.md"
    tmp=path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines+details)+"\n",encoding="utf-8")
    tmp.replace(path)
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if not re.fullmatch("[0-9a-f]{16}",args.run):
        parser.error("請指定完整結果的 run ID")
    source=WORK/"full"/args.run
    profile=read(source/"run_manifest.json")
    rows=read(source/"image_rows.json")
    inventory=read(source/"inventory.json",{})
    if not profile or profile.get("smoke") or not rows or digest(rows)!=profile["row_sha"] or digest(profile)[:16]!=args.run:
        parser.error("原始特徵目錄的身分不符")
    sample=quarter(rows)
    identity=dict(source=args.run,seed=42,ratio=.25,K=list(K_VALUES),starts=FIT_STARTS,iterations=FIT_STEPS,
                  stability_seeds=list(SEEDS),sample_sha=digest([r[0] for r,keep in zip(rows,sample) if keep]),
                  code=sha(Path(__file__)),clustering_code=sha(DIAGNOSTICS/"clustering.py"))
    output=WORK/"quarter"/digest(identity)[:16]
    with Progress() as p,threadpool_limits(limits=4):
        for cid in MODELS:
            info=inventory.get(cid,{})
            if info.get("features")!="DONE" or not cached_features(source/cid/"features",
                        digest([info["file_sha"],info["config_sha"],profile]),rows):
                raise RuntimeError(f"{cid} 的快取尚未完成")
        p.message(f"已核對四組快取 | 抽取 {int(sample.sum()):,}/{len(rows):,} 張 | 12 組診斷")
        if args.check:
            return
        put(output/"run_manifest.json",identity)
        jobs=[(cid,group) for cid in MODELS for group in GROUPS]
        for index,(cid,group) in enumerate(jobs,1):
            p.begin("25% 分群",index,len(jobs),f"{cid}/{group}")
            folder=output/cid/group
            done=folder/"summary.json"
            if done.is_file():
                p.finish("沿用結果")
                continue
            cache = np.load(source/cid/"features"/f"{group}.npy",mmap_mode="r")
            cache = cache[sample[cache["row"]]]
            meta = [rows[i] for i in cache["row"]]
            result=analyze(cache,meta,folder,lambda f,s:p.advance(f,s))
            put(done,result)
            p.finish("完成")
        p.message(f"報告 {report(output,args.run)}")


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中斷，重跑同一指令可從已保存的 K 接續。",file=sys.stderr)
        sys.exit(130)
