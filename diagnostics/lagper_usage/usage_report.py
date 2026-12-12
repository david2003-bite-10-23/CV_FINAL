"""Traditional Chinese report, CSV metrics and private-cache-free bundle."""
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np

from allocation import minimum_slots
from output import csv_file
from report import table
from visa_workspace.spec import read

GROUPS=("shared","aerial","ground")
REFERENCE={
    "C-R0":((.9640,.95919),(.9883,.63606),(.9895,.62364)),
    "C02":((.9255,.92187),(.9973,.59717),(.9760,.64597)),
}


def percentage(x):
    return f"{x:.3%}"


def refs(folder):
    parent=Path(__file__).resolve().parents[2]/".local/cargo-clustering/top2-rank-weight"
    complete={}
    for marker in sorted(parent.glob("*/manifest.json")):
        payload=read(marker,{})
        if payload.get("checkpoint") in REFERENCE and payload.get("status","").startswith("DONE"):
            complete[payload["checkpoint"]]=marker.parent
    for cid,base in REFERENCE.items():
        for index,g in enumerate(GROUPS):
            where=complete.get(cid)
            result=read(where/g/"summary.json") if where else None
            if result:
                held,full=(result["sections"][f"{s}/all"] for s in ("held","full"))
                counts=sorted((e["first_count"]+e["second_count"] for e in held["experts"]),reverse=True)
                cumulative=np.cumsum(counts)
                m=minimum_slots(cumulative,held["n"],2,90)
                yield dict(checkpoint=cid,group=g,minimum_90=m,slot=float(cumulative[m-1]/(2*held["n"])),
                           full_rank1=full["stats"]["top1"]["mean"],source="existing raw counts and weights",
                           caveat="exploratory View Token LR" if cid=="C02" else "archive")
            else:
                slot,rank1=base[index]
                yield dict(checkpoint=cid,group=g,minimum_90=(6,2,2)[index],slot=slot,
                           full_rank1=rank1,source="historical approximation in specification",
                           caveat="exploratory View Token LR" if cid=="C02" else "archive")


def charts(folder,data):
    if not data:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=folder/"figures"
    out.mkdir(exist_ok=True)
    plots=[]
    for group,record in data.items():
        d=record["sections"]["held"]
        c=record["allocation"]["held"]
        fig,axes=plt.subplots(2,2,figsize=(9,7))
        ids=np.arange(8)
        for delta,key,label in ((-.18,"slot_share","slot share"),(.18,"global_weight_share","weight share")):
            axes[0,0].bar(ids+delta,[x[key] for x in d["experts"]],width=.36,label=label)
        axes[0,0].legend()
        axes[0,0].set(xlabel="Expert",ylabel="Event share")
        for kind in ("slot","pair","weight"):
            axes[0,1].plot([p["m"] for p in c["rows"]],[p[kind] for p in c["rows"]],"o-",label=kind)
        axes[0,1].axhline(.9,color="grey",ls="--")
        axes[0,1].legend()
        axes[0,1].set(xlabel="Retained in slot order",ylabel="Coverage",ylim=(0,1.03))
        h=d["histogram"]
        axes[1,0].stairs(np.array(h["counts"])/d["n"],h["edges"],fill=True)
        axes[1,0].set(xlabel="Maximum rank weight",ylabel="Fraction of images")
        pair=np.zeros((8,8),dtype=int)
        for x in d["pairs"]:
            pair[x["first"],x["second"]]=x["count"]
        img=axes[1,1].imshow(pair,cmap="Blues")
        axes[1,1].set(xlabel="Second expert",ylabel="First expert")
        fig.colorbar(img,ax=axes[1,1],label="Images")
        fig.suptitle(f"L-R0 JX8 E120 / native Top-2 / {group} held-out, N={d['n']:,}")
        fig.tight_layout()
        name=out/f"{group}.png"
        fig.savefig(name,dpi=140)
        plt.close(fig)
        plots.append(name)
    fig,axis=plt.subplots(figsize=(7,4))
    x=np.arange(3)
    axis.bar(x-.17,[6,2,2],width=.34,label="CARGO historical")
    axis.bar(x+.17,[data[g]["allocation"]["main"] for g in GROUPS],width=.34,label="LAGPeR L-R0")
    axis.set_xticks(x,GROUPS)
    axis.set(ylabel="Minimum E for 90% slot",xlabel="Group")
    axis.legend()
    fig.tight_layout()
    name=out/"capacity_reference.png"
    fig.savefig(name,dpi=140)
    plt.close(fig)
    return [*plots,name]


def publish(folder,manifest,audit,data):
    text=["# LAGPeR L-R0 E120 路由使用率與容量診斷","",f"**{manifest['status']}** ｜ M01 JX8 E120",
          "", "資料來自官方訓練來源。以固定權重的 eval forward 分析。訓練過的身分可能包含本次 held-out。"
          "Full 為 fitting 與 held-out 聯集。容量是依既有派送推算的候選，仍須用獨立 ReID 訓練驗證。",""]
    if audit:
        text += [f"權重 SHA256 {audit['weight_sha']}。原生 Top-{audit['native_k']}，8/8/8 Experts，"
                 f"{audit['training_images']:,} 張、{audit['training_pids']:,} 個 PID。{audit['compliance']}。"
                 f"實際 View Token LR {audit['view_token_lr']}。"
                 f"切分來源 {audit['split_source']}，seed {audit['split_seed']}。","",
                 f"Router 原始碼 {audit['router_source']}，行 {audit['router_lines']}。"
                 f"Aggregate 行 {audit['aggregate_lines']}。"
                 "原 forward 直接將所選 logits 的 softmax 混合係數傳給 Expert 聚合。",""]
    if not data:
        text += ["真實使用率和容量候選尚無完整結果。",""]
    for field,title in (("reused_shards","重用 shard"),("extracted_shards","擷取 shard")):
        if field in manifest:
            text += [f"- {title} {manifest[field]}"]
    text += [""]
    csv={k:[] for k in ("coverage","capacity_decision","expert_usage","rank_weights","rank_weight_histogram",
          "pair_ordered","pair_unordered","shared_by_view","bootstrap_summary","coverage_audit")}
    if data:
        overview=[]; candidate=[]
        for group,r in data.items():
            a=r["allocation"]
            d=r["sections"]["held"]
            m=a["main"]
            e=a["held"]["rows"][m-1]
            overview.append((group,8,d["n"],d["pids"],d["effective_slot"],d["effective_weight"],
                             m,percentage(e["slot"]),percentage(e["pair"]),percentage(e["weight"]),
                             a["held"]["threshold"]["95"]["slot"]))
            candidate.append(m)
        text += [f"**90% 派送規則候選 S/A/G = {'/'.join(map(str,candidate))}**，總數 {sum(candidate)}。"
                 f"組別占比 {' / '.join(percentage(m/sum(candidate)) for m in candidate)}。"
                 f"Expert 數較 24E 變化 {(sum(candidate)/24-1):+.2%}，較 12E 變化 {(sum(candidate)/12-1):+.2%}。"
                 f"與歷史 CARGO 6/2/2 {'相同' if candidate==[6,2,2] else '不同'}。",""]
        text += table(["Group","原 E","N","PID","有效 Slot E","有效 Weight E","m90","Slot","完整 Pair","Weight","m95"],overview)
        for group,r in data.items():
            a=r["allocation"]
            d=r["sections"]["held"]
            m=a["main"]
            sec=a["held"]["rows"]
            csv["capacity_decision"].append(dict(group=group,m90=m,fit_m90=a["fixed_fit_m"],
               full_m90=a["full"]["threshold"]["90"]["slot"],fit_locked_m90=a["fit_locked_held"]["threshold"]["90"]["slot"],
               fit_fixed_held_coverage=a["fixed_fit_held"],sensitive=a["sensitive"],near_threshold=a["near_threshold"]))
            text += [f"## {group}","",
                     f"Fitting 固定保留 {a['fixed_fit_m']}E 時，在 held-out 的 Slot／Pair／Weight 分別為 "
                     f"{percentage(a['fixed_fit_held']['slot'])}／{percentage(a['fixed_fit_held']['pair'])}／"
                     f"{percentage(a['fixed_fit_held']['weight'])}。候選範圍 {a['candidate_range']}。"
                     + (" **CAPACITY_SENSITIVE**。" if a["sensitive"] else "")
                     + (" 候選鄰接點距門檻 ≤1 百分點。" if a["near_threshold"] else ""),""]
            text += table(["排序來源／資料","80% Slot","90% Slot","95% Slot","99% Slot","90% Pair","90% Weight"],
                [(s,*(t["threshold"][str(x)]["slot"] for x in (80,90,95,99)),t["threshold"]["90"]["pair"],
                   t["threshold"]["90"]["weight"]) for s,t in a.items() if isinstance(t,dict) and "threshold" in t])
            text += table(["m","Slot","距 90%（百分點）","Pair","Weight"],
                [(row["m"],percentage(row["slot"]),100*(row["slot"]-.9),percentage(row["pair"]),percentage(row["weight"]))
                 for row in sec if row["m"] in (m-1,m,m+1) and row["m"]>=2])
            most=max(d["experts"],key=lambda x:x["first_rate"])
            strong=most["first_rate"]>=.95 or max(e["global_weight_share"] for e in d["experts"])>=.90
            text += [f"Held-out 平均第一／第二順位 {percentage(d['stats']['top1']['mean'])}／"
                f"{percentage(d['stats']['top2']['mean'])}。近似平等比例 {percentage(d['ci']['near_equal']['image_mean'])}，"
                f"最大權重 ≥90% 比例 {percentage(d['max_ge']['0.9'])}，逐圖有效混合數 {d['stats']['effective_mix']['mean']:.4f}。"
                f"最常首選 E{most['expert']}，影像首選率 {percentage(most['first_rate'])}。"
                + (" **權重／首選集中警告**。" if strong else ""),""]
            text += table(["Expert","第一順位","第二順位","Hit","Slot","Weight"],
              [(x["expert"],x["first_count"],x["second_count"],percentage(x["hit_rate"]),
                percentage(x["slot_share"]),percentage(x["global_weight_share"])) for x in d["experts"]])
            text += table(["第一順位","第二順位","圖","PID","Rank-1 平均","Rank-2 平均"],
              [(x["first"],x["second"],x["count"],x["n_pids"],percentage(x["rank1"]["mean"]),
                percentage(x["rank2"]["mean"])) for x in sorted(d["pairs"],key=lambda x:-x["count"])[:5]])
            for split,x in r["sections"].items():
                prefix=dict(group=group,split=split,n=x["n"],pids=x["pids"],K=2)
                csv["coverage_audit"].append(prefix|r["coverage_audit"][split])
                csv["expert_usage"].extend(prefix|e for e in x["experts"])
                csv["rank_weight_histogram"].extend(prefix|e for e in x["bins"])
                csv["pair_ordered"].extend(prefix|e|dict(lagper_support="LOW_SUPPORT" if e["count"]<20 or e["n_pids"]<10 else "OK") for e in x["pairs"])
                csv["pair_unordered"].extend(prefix|e for e in x["unordered"])
                csv["rank_weights"].extend(prefix|dict(metric=k,**(v or {})) for k,v in x["stats"].items())
                csv["bootstrap_summary"].extend(prefix|dict(metric=k,**v) for k,v in x["ci"].items())
            for split,t in (("fit",a["fit"]),("held",a["held"]),("full",a["full"]),("fit_locked_held",a["fit_locked_held"])):
                csv["coverage"].extend(dict(group=group,split=split,order=t["order"],ties=t.get("ties"),**v) for v in t["rows"])
                if split=="fit_locked_held":
                    csv["bootstrap_summary"].extend(dict(group=group,split=split,m=v["m"],metric=k,ci95=i)
                                                 for v in t["rows"] for k,i in v["ci95"].items())
            for view,section in r["shared_views"].items():
                v=section["held"]
                first=max(v["experts"],key=lambda e:e["first_rate"])
                view_row=dict(view=view,N=v["n"],PID=v["pids"],first=first["expert"],first_rate=first["first_rate"],
                    rank1=v["stats"]["top1"]["mean"],rank2=v["stats"]["top2"]["mean"],
                    m90=section["coverage"]["main"],secondary=[e["second_count"] for e in v["experts"]])
                csv["shared_by_view"].append(view_row)
            text += ["以上 95% CI 使用固定 checkpoint 的 PID block bootstrap（seed 42，1000 次）。"
                     "Held-out 自排序為描述性候選。完整配對與權重覆蓋使用相同 Slot 排序。",""]
        text += ["## Shared 視角分層",""] + table(["View","N","PID","最常首選","其首選率","第一順位平均","第二順位平均","m90"],
                 [(v["view"],v["N"],v["PID"],v["first"],percentage(v["first_rate"]),percentage(v["rank1"]),
                   percentage(v["rank2"]),v["m90"]) for v in csv["shared_by_view"]])
        csv["cargo_reference_comparison"]=list(refs(folder))
        text += ["## CARGO 歷史比較",""]+table(["CARGO checkpoint","Group","CARGO m90","LAGPeR m90","CARGO Slot","Full CARGO Rank-1 權重",
                 "Full LAGPeR Rank-1 權重","來源"],[(r["checkpoint"],r["group"],r["minimum_90"],
                 data[r["group"]]["allocation"]["main"],percentage(r["slot"]),percentage(r["full_rank1"]),
                 percentage(data[r["group"]]["sections"]["full"]["stats"]["top1"]["mean"]),r["source"])
                 for r in csv["cargo_reference_comparison"]])
        text += ["C02 為探索性權重。CARGO 與 LAGPeR 的訓練條件可能不同。"
                 "混合係數不能單獨衡量 Expert 的 ReID 貢獻。",""]
    plots=charts(folder,data)
    if plots:
        text+=["## 圖表",""]+[f"- [{p.stem}](figures/{p.name})" for p in plots]
    report=folder/"report.md"
    report.write_text("\n".join(text)+"\n",encoding="utf-8")
    for name,records in csv.items():
        csv_file(folder,name,records)
    bundle=folder/"report_bundle.zip"
    tmp=folder/"report_bundle.tmp"
    with ZipFile(tmp,"w",ZIP_DEFLATED) as archive:
        allowed=[report,*plots,*(folder/f"{n}.csv" for n,r in csv.items() if r),
                 *(folder/n for n in ("run_manifest.json","audit.json","summary.json") if data or n!="summary.json")]
        for file in allowed:
            if file.is_file():
                archive.write(file,file.relative_to(folder).as_posix())
    tmp.replace(bundle)
    return report,bundle
