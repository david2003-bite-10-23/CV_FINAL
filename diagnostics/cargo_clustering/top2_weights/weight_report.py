"""Traditional Chinese report and privacy-filtered bundle."""
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from output import csv_file
from report import table
from visa_workspace.spec import read, put


GROUPS = ("shared","aerial","ground")
REF = (("shared",2,5084,0,.92101),("aerial",1,1332,894,.52296),
       ("aerial",3,898,1324,.47570),("ground",1,2037,785,.58402),("ground",6,817,1932,.40574))


def pct(x):
    return f"{100*x:.3f}%"


def ci(x):
    return f"{pct(x['image_mean'])} [{pct(x['ci95'][0])}, {pct(x['ci95'][1])}]"


def quant(x):
    return " / ".join(pct(x[k]) for k in ("p5","p50","p95"))


def previous_check(data, cid, previous_run):
    if cid!="C02":
        return []
    rows = []
    for g, e, first, second, weight in REF:
        if g not in data:
            continue
        d = data[g]["sections"]["held/all"]
        fresh = d["experts"][e]
        report = read(previous_run/cid/g/"original_router.json") if previous_run else None
        reference = "v4.1 specification transcription"
        tolerance = 5.1e-6
        if report:
            old = report["held"]["experts"][e]
            first,second,weight = old["first"],old["second"],old["weight"]
            reference = "local audited v4.1 router summary"
            tolerance = 1e-6
        delta = fresh["global_weight_share"]-weight
        identity = (abs(d["stats"]["top1"]["mean"]-fresh["global_weight_share"])<=1e-10
                    if g=="shared" and e==2 else None)
        matched = abs(delta)<=tolerance and fresh["first_count"]==first and fresh["second_count"]==second
        rows.append(dict(group=g,expert=e,old_first=first,actual_first=fresh["first_count"],
              old_second=second,actual_second=fresh["second_count"],old_weight=weight,
              actual_weight=fresh["global_weight_share"],difference=delta,tolerance=tolerance,
              shared_rank_identity=identity,source=reference,
              status="MATCH" if matched and identity is not False else "DIFF"))
    return rows


def make_figures(folder, data, cid):
    out = folder/"figures"
    out.mkdir(exist_ok=True)
    paths = []
    def save(fig,name):
        path = out/f"{name}.png"
        fig.tight_layout()
        fig.savefig(path,dpi=130)
        plt.close(fig)
        paths.append(path)
    for group, report in data.items():
        d = report["sections"]["held/all"]
        n = d["n"]
        with np.load(folder/group/"pmax.npz",allow_pickle=False) as file:
            hi = np.sort(file["held_all"])
        fig, axes = plt.subplots(1,3,figsize=(12,4))
        edges = np.asarray(d["histogram"]["edges"])
        axes[0].stairs(np.array(d["histogram"]["counts"])/n,edges,fill=True)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))
        axes[0].set(xlim=(.5,1),xlabel="Maximum weight share",ylabel="Images (%)",title="Histogram, width .025")
        axes[1].step(hi,np.arange(1,n+1)/n,where="post")
        axes[1].set(xlim=(.5,1),ylim=(0,1),xlabel="Maximum weight share",ylabel="Cumulative fraction",title="ECDF")
        boxes = []
        for rank in ("top1","top2"):
            q = d["stats"][rank]
            boxes.append(dict(label=rank,med=q["p50"],q1=q["p25"],q3=q["p75"],
                              whislo=q["p5"],whishi=q["p95"]))
        axes[2].bxp(boxes,showfliers=False)
        axes[2].set(ylim=(0,1),ylabel="Weight share",title="Ranks (whiskers P5/P95)")
        fig.suptitle(f"{cid} / {group} / held-out N={n:,} / Router = Aggregate")
        save(fig,f"{group}_distribution")

        fig, axes = plt.subplots(2,2,figsize=(10,8))
        es = d["experts"]
        expert_ids = np.arange(len(es))
        for i,k in enumerate(("first","second")):
            delta = -.17 if i==0 else .17
            axes[0,0].bar(expert_ids+delta,[e[f"{k}_rate"] for e in es],width=.34,label=k)
            means = [e[f"{k}_weights"]["mean"] if e[f"{k}_weights"] else np.nan for e in es]
            axes[0,1].bar(expert_ids+delta,means,width=.34,label=k)
        axes[0,0].set(title="Expert rank frequency",xlabel="Expert",ylabel="Images fraction",ylim=(0,1))
        axes[0,1].set(title="Conditional rank weights",xlabel="Expert",ylabel="Weight share",ylim=(0,1))
        for ax in axes[0]:
            ax.legend()
        counts = np.full((len(es),len(es)),np.nan)
        means = counts.copy()
        for pair in d["pairs"]:
            counts[pair["first"],pair["second"]]=pair["count"]
            means[pair["first"],pair["second"]]=pair["rank1"]["mean"]
        for ax,matrix,title in zip(axes[1],(counts,means),("Ordered pair image count","Pair mean rank-1 weight"),strict=True):
            image=ax.imshow(np.ma.masked_invalid(matrix),cmap="Blues")
            ax.set(xlabel="Second",ylabel="First",title=title)
            ax.set_xticks(expert_ids)
            ax.set_yticks(expert_ids)
            fig.colorbar(image,ax=ax)
        fig.suptitle(f"{cid} / {group} / held-out N={n:,} / Router = Aggregate / white = NA")
        save(fig,f"{group}_experts_pairs")
    return paths


def publish(folder, manifest, audit, evidence, previous_run):
    cid = manifest["checkpoint"]
    data = {g:r for g in GROUPS if manifest["groups"][g]=="DONE"
            and (r:=read(folder/g/"summary.json")) is not None}
    checks=previous_check(data,cid,previous_run)
    if any(r["status"]=="DIFF" for r in checks):
        manifest["cross_check"]="DIFF"
        if manifest["status"]=="DONE":
            manifest["status"]="DONE_WITH_WARNINGS"
    put(folder/"manifest.json",manifest)
    lines=["# ViSA ETGM 真實 Top-2 順位權重分布","",
           f"狀態 **{manifest['status']}** ｜ {cid} ｜ 固定 Top-2 ｜ CARGO train 來源 100%。",
           "", "Fitting 與 held-out 依 PID 分隔。Full 為兩者聯集。"
           "這個 held-out 只隔離本次資料切分，E120 可能已見過這些身分。"
           "混合係數表示 gate 如何分配權重，無法單獨量化 Expert 的 ReID 貢獻。",""]
    if manifest.get("failure"):
        lines += [f"未完成，失敗類型 {manifest['failure']}。詳細訊息留在本機 run.log。",""]
    if audit:
        lines += [f"權重 **{audit['compliance']} / {audit['interpretation']}**，"
                  f"View Token LR {audit['view_token_lr']}（{audit['view_token_lr_evidence']}）。",
                  "",f"Checkpoint SHA256 {audit['checkpoint_sha']}。",""]
        lines += [f"- {w}" for w in audit["warnings"]]+[""]
    if evidence:
        lines += [f"快取來源 **{evidence['cache_source']}**。對照同一份 train manifest、split、image row 順序、"
                  "三組有效視角和逐影像 Router forward 紀錄。","",
                  f"原始碼 {evidence['source']}，Router 行 {evidence['router_lines']}，"
                  f"Aggregate 行 {evidence['aggregate_lines']}。"
                  "路由先以實際 Linear logits 選出兩個順位，再對選中的 logits 做 softmax。"
                  "目前 Aggregate 直接使用同一組 Router 係數，以 [N,1,1] 廣播到 token 與 channel。"
                  "全 E softmax 是 balance 路徑的機率，另列 selected mass。",""]
    columns=dict(rank_summary=[],rank_quantiles=[],weight_bins=[],expert_conditional=[],
                 pair_ordered=[],pair_unordered=[],shared_view_summary=[],bootstrap_ci=[],
                 previous_report_check=checks)
    for split,label in (("held","Held-out（主表）"),("full","Full（與 Held-out 非獨立）"),("fit","Fitting（附表）")):
        lines += [f"## {label}",""]
        cells=[]
        for g,r in data.items():
            d=r["sections"][f"{split}/all"]
            s,c=d["stats"],d["ci"]
            most=max(d["experts"],key=lambda e:e["first_rate"])
            cells.append((g,d["n"],d["pids"],ci(c["top1"]),ci(c["top2"]),quant(s["top1"]),quant(s["top2"]),
                pct(c["near_equal"]["image_mean"]), " / ".join(pct(d["max_ge"][str(t)]) for t in (.8,.9,.95,.99)),
                s["effective_mix"]["mean"],f"E{most['expert']} / {pct(most['first_rate'])}",s["rank_gap"]["p50"]))
        lines += table(["Group","N","PID","Rank-1 平均 [95% CI]","Rank-2 平均 [95% CI]",
                        "Rank-1 P5/50/95","Rank-2 P5/50/95","最大權重 <60%","最大權重 ≥80/90/95/99%",
                        "逐圖有效混合數","最常選第一順位","Rank-1 / Rank-2 差中位"],cells)
    lines += ["## 群組細表","",
              "區間以未四捨五入的雙精度相對份額比較，左閉右開，最後一區間包含 1。"
              "同權重時不強行指定 dominant Expert。信賴區間以 PID 為抽樣區塊重抽 1000 次，代表固定模型的描述性不確定性。",""]
    for g,r in data.items():
        d=r["sections"]["held/all"]
        lines += [f"### {g}","",
                  f"有效影像 {r['n']}，無效原因計數 {r['invalid']}。"
                  f"原係數和最大偏差 {r['raw_sum_max_error']:.3g}，Linear 重播最大誤差 {r['replay']['replay_max_abs']:.3g}，"
                  f"近 tie 差異 {r['replay']['replay_near_tie_rows']}。"
                  f"順位反轉率 {pct(d['inversion'])}，權重等值 {d['equal']} 筆，較小權重為零 {d['zero_second']} 筆。"
                  f"首順位固定性 ≥95% 為 {d['top1_first_95']}，≥99% 為 {d['top1_first_99']}。",""]
        lines += table(["最大份額下限","上限","影像","比例"],
                       [(a["low"],a["high"],a["count"],pct(a["fraction"])) for a in d["bins"]])
        lines += table(["Expert","First","Second","Hit","Slot","全域占比","首順位條件平均","次順位條件平均"],
                       [(a["expert"],a["first_count"],a["second_count"],pct(a["hit_rate"]),pct(a["slot_share"]),
                         pct(a["global_weight_share"]),pct(a["first_weights"]["mean"]) if a["first_weights"] else None,
                         pct(a["second_weights"]["mean"]) if a["second_weights"] else None) for a in d["experts"]])
        lines += table(["第一順位","第二順位","影像","PID","平均 Rank-1","平均 Rank-2","近似平等","≥90%","支持度"],
                       [(a["first"],a["second"],a["count"],a["n_pids"],pct(a["rank1"]["mean"]),pct(a["rank2"]["mean"]),
                         pct(a["near_equal"]),pct(a["major_90"]),a["support"])
                        for a in sorted(d["pairs"],key=lambda x:-x["count"])[:10]])
        for key,s in r["sections"].items():
            split,view=key.split("/")
            common=dict(checkpoint=cid,group=g,split=split,view=view,n=s["n"],pids=s["pids"])
            c=s["ci"]
            overall=dict(common,top1=c["top1"]["image_mean"],top2=c["top2"]["image_mean"],
                p_max=c["p_max"]["image_mean"],near_equal=c["near_equal"]["image_mean"],
                effective_mix=s["stats"]["effective_mix"]["mean"],effective_slot=s["effective_slot"],
                effective_weight=s["effective_weight"],inversion=s["inversion"],equal=s["equal"],
                dominant_matches_first=s["dominant_matches_first"],
                logit_near_tie_rate=s["near_logit_ties"],zero_min=s["zero_second"],
                invalid=r["invalid"],max_ge=s["max_ge"],min_le=s["min_le"],
                pre_topk_selected_mass_mean=s["pre_topk_selected_mass_mean"])
            columns["rank_summary"].append(overall)
            if view!="all":
                columns["shared_view_summary"].append(overall)
            for k,v in s["stats"].items():
                columns["rank_quantiles"].append(dict(common,metric=k,**(v or {})))
            for k,v in c.items():
                columns["bootstrap_ci"].append(dict(common,metric=k,**v))
            for target,source in (("weight_bins","bins"),("expert_conditional","experts"),("pair_ordered","pairs"),("pair_unordered","unordered")):
                columns[target].extend(common|a for a in s[source])
    if "shared" in data:
        views=[]
        for v in ("Aerial","Ground"):
            d=data["shared"]["sections"][f"held/{v}"]
            most=max(d["experts"],key=lambda e:e["first_rate"])
            views.append((v,d["n"],ci(d["ci"]["top1"]),ci(d["ci"]["top2"]),pct(d["ci"]["near_equal"]["image_mean"]),
                          f"E{most['expert']} / {pct(most['first_rate'])}"))
        lines += ["## Shared 按輸入視角分層",""]+table(["視角","N","Rank-1","Rank-2","近似平等","最常見第一"],views)
    if checks:
        lines += ["## 與 v4.1 交叉檢查",""]+table(["Group","Expert","First 新／舊","Second 新／舊","權重新／舊",
                  "狀態"],[(r["group"],r["expert"],f"{r['actual_first']}／{r['old_first']}",
                  f"{r['actual_second']}／{r['old_second']}",f"{pct(r['actual_weight'])}／{pct(r['old_weight'])}",
                  r["status"]) for r in checks])
        if any(r["status"]=="DIFF" for r in checks):
            lines += ["**交叉檢查有差異。** 請核對 split、視角 mask、權重定義、checkpoint、順序、正規化與精度。",""]
    for name,rows in columns.items():
        csv_file(folder,name,rows)
    figures=make_figures(folder,data,cid)
    if figures:
        lines += ["## 圖表",""]+[f"- [{path.stem}](figures/{path.name})" for path in figures]+[""]
    path=folder/"report.md"
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    zip_path=folder/"report_bundle.zip"
    temporary=zip_path.with_suffix(".tmp")
    with ZipFile(temporary,"w",ZIP_DEFLATED) as package:
        for file in (path,*figures,*(folder/f"{name}.csv" for name,rows in columns.items() if rows),
                     *(folder/name for name in ("manifest.json","audit.json","evidence.json"))):
            if file.is_file():
                package.write(file,file.relative_to(folder).as_posix())
    temporary.replace(zip_path)
    return path,zip_path
