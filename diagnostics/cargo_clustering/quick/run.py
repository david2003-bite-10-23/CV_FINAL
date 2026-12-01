"""Fast exploratory clustering from an existing CARGO feature cache."""
import argparse
from pathlib import Path
import re
import sys

DIAGNOSTICS = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(DIAGNOSTICS))
from run import cached_features

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from clustering import GROUPS, normalized, router_summary, stratified
from inputs import MODELS, WORK
from progress import Progress
from report import counts, table
from search import space_search
from visa_workspace.spec import digest, put, read, sha

FIT_N = 1600
PLAN = dict(k=16,expansion=[],starts=3,iterations=100,gmm_starts=1,
            null=0,null_retry=0,pair_sample=800,mixture_sample=FIT_N,
            fractions=[.02],min_samples=[15])


def sample_fit(data, rows, limit=FIT_N):
    metadata = [rows[i] for i in data["row"]]
    fitting = np.flatnonzero([r[4]=="fit" for r in metadata])
    held = np.flatnonzero([r[4]=="held" for r in metadata])
    picked = stratified([metadata[i][1] for i in fitting],
                        [metadata[i][3] for i in fitting],min(limit,len(fitting)),seed=42)
    index = np.sort(np.concatenate((fitting[picked],held)))
    metadata = [metadata[i] for i in index]
    return data[index],metadata,np.asarray([r[4]=="fit" for r in metadata])


def quick_spaces(data, fit):
    raw = np.ascontiguousarray(data["z"],dtype=np.float32)
    yield "raw",raw,{}
    yield "sphere",normalized(raw),{}
    dimension = min(32,int(fit.sum())-1,raw.shape[1])
    pca = PCA(n_components=dimension,svd_solver="randomized",random_state=42).fit(raw[fit])
    yield "pca32",pca.transform(raw),{"pca_dim":dimension,"pca_evr":float(pca.explained_variance_ratio_.sum())}


def verify(run, profile, rows, inventory, progress):
    for model in MODELS:
        info = inventory.get(model,{})
        if info.get("features") != "DONE":
            raise ValueError(f"{model} 的原始特徵快取還沒完成")
        key = digest([info["file_sha"],info["config_sha"],profile])
        if not cached_features(run/model/"features",key,rows):
            raise ValueError(f"{model} 缺少特徵完成紀錄")
        progress.message(f"{model} | 特徵 SHA256 已核對")


def report(output, run_id, inventory):
    text = ["# CARGO ETGM 快速分群診斷","","快速版沿用完整擷取的四組權重特徵，依 ID 和視角固定抽取每組最多 1,600 張 fitting 影像，保留全部 held-out assignment。Silhouette 使用同組固定至多 800 張 held-out。","",
            "K-means、Spherical K-means 和 PCA32 GMM 搜尋 K=1–16。K-means 使用 3 次初始化，GMM 使用 1 次，迭代上限 100。HDBSCAN 使用 2% minimum cluster size 與 15 min_samples，檢查 EOM／leaf、allow_single 開關。候選仍用五個 seeds 與五次 80% fitting ID 重抽。","",
            "快速版省略 Gap null、PCA64／128、logits 敏感度與邊界擴搜。分群結果只提供探索性候選，邊界 K=16 保留為待查。E120 的 held-out 影像曾用於原模型訓練。","",
            f"特徵來源 run {run_id}。",""]
    summary = []
    details = []
    for cid,evidence in inventory.items():
        for group in GROUPS:
            folder = output/cid/group
            a,b,c = [read(folder/name/"summary.json",{}) for name in ("raw","sphere","pca32")]
            raw = counts(a.get("selected",[]),"KMeans")
            sphere = counts(b.get("selected",[]),"Spherical")
            gmm = counts(c.get("selected",[]),"GMM")
            density = counts(c.get("selected",[]),"HDBSCAN")
            shortlist = sorted((raw & sphere & (gmm | density))-{PLAN["k"]})
            routing = read(folder/"routing.json",{})
            sample = read(folder/"sample.json",{})
            summary.append((cid,group,"完成" if all((a,b,c)) else "待分析",sample.get("fit_n"),sample.get("held_n"),
                            sorted(raw),sorted(sphere),sorted(gmm),sorted(density),shortlist or "未定",
                            [routing.get("effective_dispatch"),routing.get("effective_weight")],
                            evidence["file_sha"][:12]))
            if routing:
                details += [f"## {cid}／{group}",""]
                details += table(["Expert","選取次數","啟用 %","派送 %","權重 %"],[(i,n,*(100*routing[k][i]
                    for k in ("activation","dispatch","gate_share"))) for i,n in enumerate(routing["count"])])
                details += table(["空間","方法","設定","Silhouette","BIC","Held LL","Coverage","重抽 ARI Q1/中位/Q3","狀態"],
                    [(space["space"],r["method"],r["params"],r.get("silhouette"),r.get("bic"),r.get("held_loglik"),
                      r.get("coverage"),r.get("selection",{}).get("stability",{}).get("id_ari"),
                      r["status"] if r.get("converged",True) else "未收斂")
                     for space in (a,b,c) for r in space.get("rows",[])])
    text += table(["權重","Group","狀態","Fit N","Held N","Raw K","Spherical K","GMM K","HDBSCAN K",
                   "探索候選","E_eff 派送／權重","權重 SHA 前綴"],summary)
    text += details
    target = DIAGNOSTICS/"CARGO_CLUSTERING_QUICK_REPORT.md"
    pending = target.with_suffix(".tmp")
    pending.write_text("\n".join(text)+"\n",encoding="utf-8")
    pending.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True)
    parser.add_argument("--check",action="store_true",help="Check only the completed feature caches")
    args=parser.parse_args()
    if not re.fullmatch("[0-9a-f]{16}",args.run):
        parser.error("需要 16 位元的完整診斷 run ID")
    run=WORK/"full"/args.run
    profile=read(run/"run_manifest.json")
    rows=read(run/"image_rows.json")
    inventory=read(run/"inventory.json",{})
    if not profile or profile.get("smoke") or not rows or digest(rows)!=profile["row_sha"] or digest(profile)[:16]!=args.run:
        parser.error("找不到可核對的完整擷取工作")
    identity=dict(source=args.run,plan=PLAN,fit_n=FIT_N,
                  analysis_sources={name:sha(DIAGNOSTICS/name) for name in ("clustering.py","search.py")},
                  quick_source=sha(Path(__file__)))
    output=WORK/"quick"/digest(identity)[:16]
    with Progress() as p,threadpool_limits(limits=4):
        verify(run,profile,rows,inventory,p)
        if args.check:
            return
        put(output/"run_manifest.json",identity)
        jobs=[(model,group) for model in MODELS for group in GROUPS]
        for i,(model,group) in enumerate(jobs,1):
            p.begin("快速分群",i,len(jobs),f"{model}/{group}")
            folder=output/model/group
            source=np.load(run/model/"features"/f"{group}.npy",mmap_mode="r",allow_pickle=False)
            sampled,meta,fit=sample_fit(source,rows)
            put(folder/"sample.json",dict(fit_n=int(fit.sum()),held_n=int((~fit).sum()),
                                         image_keys_sha=digest([r[0] for r in meta])))
            if not (folder/"routing.json").is_file():
                put(folder/"routing.json",router_summary(source))
            status="沿用結果"
            for offset,(space,values,details) in enumerate(quick_spaces(sampled,fit)):
                dest=folder/space/"summary.json"
                if dest.is_file():
                    p.advance((offset+1)/3,f"{space} 沿用快取",cached=True)
                    continue
                status="完成"
                def tick(message,fraction,cached=False):
                    p.advance((offset+fraction)/3,message,cached)
                result=space_search(space,values,sampled,meta,fit,folder,PLAN,details,tick)
                put(dest,result)
            p.finish(status)
            target=report(output,args.run,inventory)
        p.message(f"報告 {target}")


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n快速分群已停止，重新執行同一指令會沿用已存下的結果。",file=sys.stderr)
        sys.exit(130)
