"""Render research figures and concise README fragment from the archived CSVs."""
import re

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"]="etgm-usage-allocation"
matplotlib.rcParams["svg.fonttype"]="none"
import matplotlib.pyplot as plt
import numpy as np

from archive import GROUPS, IDS, LABELS, read_csv

COLORS=("#145DA0","#B45F06","#19704A")


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def percent(x,places=2):
    return f"{float(x)*100:.{places}f}"


def vector(rows,cid,rule,key):
    return "/".join(next(r[key] for r in rows if (r["checkpoint_id"],r["rule_id"],r["group"])==(cid,rule,g))
                    for g in GROUPS)


def render(folder):
    data=folder/"data"
    decisions=read_csv(data/"capacity_decisions.csv")
    curves=read_csv(data/"coverage_curves.csv")
    primary=[r for r in curves if r["rank_source_split"]=="fit" and r["eval_split"]=="held"]
    ranks=read_csv(data/"rank_weights.csv")
    experts=read_csv(data/"expert_counts.csv")
    figures=folder/"figures"
    figures.mkdir(exist_ok=True)

    def save(fig,name):
        fig.tight_layout()
        target=figures/f"{name}.svg"
        fig.savefig(target,bbox_inches="tight",metadata={"Date":None})
        clean="\n".join(line.rstrip() for line in target.read_text(encoding="utf-8").splitlines())
        target.write_text(clean+"\n",encoding="utf-8")
        plt.close(fig)

    def series(cid,g):
        return sorted([r for r in primary if r["checkpoint_id"]==cid and r["group"]==g],key=lambda r:int(r["m"]))

    def point(cid,g,m):
        return next(r for r in series(cid,g) if int(r["m"])==m)

    def chosen(cid,g,rule):
        return next(r for r in decisions if r["checkpoint_id"]==cid and r["group"]==g and r["rule_id"]==rule)

    fig,axes=plt.subplots(1,3,figsize=(13,3.8),sharey=True)
    for g,axis in zip(GROUPS,axes,strict=True):
        for (cid,color) in zip(IDS,COLORS,strict=True):
            c=series(cid,g)
            axis.plot([int(x["m"]) for x in c],[float(x["slot_coverage"])*100 for x in c],
                      color=color,label=LABELS[cid],marker=".",linewidth=1.4)
            for rule,mark in (("R1","o"),("R2","s")):
                m=int(chosen(cid,g,rule)["fit_rank_held_min_m"])
                axis.scatter([m],[float(point(cid,g,m)["slot_coverage"])*100],facecolors="none",edgecolors=color,
                             marker=mark,s=75 if rule=="R2" else 27,zorder=5)
        axis.axhline(90,color="gray",ls="--",linewidth=1)
        axis.set(title=g.capitalize(),xlabel="Experts retained (fit rank)",xticks=range(1,9))
    axes[0].set_ylabel("Held-out slot coverage (%)")
    axes[-1].legend(fontsize=8,loc="lower right")
    fig.suptitle("Held-out dispatch coverage  |  circle: R1  /  square: R2 minimum")
    save(fig,"coverage_by_group")

    key_rows=[("C-R0","shared",5),("C-R0","shared",6),("L-R0","ground",5),("L-R0","ground",6),("L-R0","ground",7)]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,metric,threshold,color in zip(axes,("slot","pair","weight"),(90,85,None),COLORS,strict=True):
        values=[float(point(*r)[f"{metric}_coverage"])*100 for r in key_rows]
        ax.bar(np.arange(len(values)),values,color=color,alpha=.82)
        if threshold:
            ax.axhline(threshold,color="black",ls="--",linewidth=1)
        for i,v in enumerate(values):
            ax.text(i,v+1,f"{v:.2f}",ha="center",fontsize=8)
        ax.set(ylim=(65,104),title=f"{metric.capitalize()} coverage (%)")
        ax.set_xticks(range(len(values)),[f"{cid}\n{g} {m}E" for cid,g,m in key_rows],fontsize=7)
    fig.suptitle("Critical prefixes  |  held-out evaluated in fitting order")
    save(fig,"pair_weight_tradeoff")

    selected=[]
    for cid in IDS:
        for g in GROUPS:
            selected.append([next(r for r in ranks if r["checkpoint_id"]==cid and r["group"]==g and
                            r["split"]=="full" and int(r["rank"])==rank) for rank in (1,2)])
    fig,axis=plt.subplots(figsize=(10,5.2))
    for i,(r1,r2) in enumerate(selected):
        left,right=(float(r["mean"])*100 for r in (r1,r2))
        axis.barh(i,left,color=COLORS[0],label="Top-1 gate" if i==0 else None)
        axis.barh(i,right,left=left,color="#B7D7EA",label="Top-2 gate" if i==0 else None)
        for x,v in ((left/2,left),(left+right/2,right)):
            axis.text(x,i,f"{v:.2f}",ha="center",va="center",fontsize=8,color="white" if x<left else "#102638")
    axis.set(yticks=range(len(selected)),yticklabels=[f"{r[0]['checkpoint_id']} / {r[0]['group']}" for r in selected],
             xlim=(0,100),xlabel="Mean per-image gate weight (%)",title="Native Top-2 mixture on full train-source images")
    axis.invert_yaxis()
    axis.legend(loc="lower right")
    save(fig,"rank_weight_comparison")

    fig,axes=plt.subplots(3,3,figsize=(12,8),sharey=True)
    for i,cid in enumerate(IDS):
        for j,g in enumerate(GROUPS):
            ax=axes[i,j]
            values=[x for x in experts if x["split"]=="held" and x["checkpoint_id"]==cid and x["group"]==g]
            dec=chosen(cid,g,"R2")
            kept=set(point(cid,g,int(dec["fit_rank_held_min_m"]))["kept_ids"].split())
            ax.bar([x["expert_id"] for x in values],[float(x["slot_share"])*100 for x in values],
                   color=[COLORS[i] if x["expert_id"] in kept else "#CBD3DB" for x in values])
            ax.set(title=f"{cid} / {g} (N={values[0]['n_images']})",ylim=(0,54))
            if j==0:
                ax.set_ylabel("Slot share (%)")
    fig.suptitle("Held-out dispatch  |  colored Experts belong to the R2 prefix")
    save(fig,"dispatch_by_expert")

    fig,axis=plt.subplots(figsize=(8,4))
    configurations=[("8/8/8",[8,8,8]),("PV4",[4,4,4])]
    for cid,rule,label in (("C-R0","R2","CARGO R2"),("L-R0","R1","LAGPeR R1"),("L-R0","R2","LAGPeR R2")):
        configurations.append((label,list(map(int,vector(decisions,cid,rule,"fit_rank_held_min_m").split("/")))))
    bottom=np.zeros(len(configurations))
    for i,g in enumerate(GROUPS):
        values=np.array([c[i] for _,c in configurations])
        axis.bar([label for label,_ in configurations],values,bottom=bottom,color=COLORS[i],label=g)
        bottom+=values
    axis.set(ylabel="Experts",title="Candidate expert counts (not parameter or latency measurements)")
    axis.legend()
    save(fig,"capacity_reference")

    hist=read_csv(data/"rank_histogram.csv")
    pairs=read_csv(data/"pairs.csv")
    for figure_name in ("rank_histograms","pair_heatmaps"):
        fig,axes=plt.subplots(3,3,figsize=(11,8))
        for i,cid in enumerate(IDS):
            for j,g in enumerate(GROUPS):
                ax=axes[i,j]
                if figure_name=="rank_histograms":
                    rows=[r for r in hist if (r["checkpoint_id"],r["group"],r["split"])==(cid,g,"held")]
                    edge=np.array([float(r["lower"]) for r in rows]+[float(rows[-1]["upper"])])
                    ax.stairs([float(r["share"])*100 for r in rows],edge,fill=True,color=COLORS[i])
                    ax.set(xlim=(.5,1),xlabel="Max gate weight",ylabel="Images (%)")
                else:
                    rows=[r for r in pairs if (r["checkpoint_id"],r["group"],r["split"],r["kind"])==(cid,g,"held","ordered")]
                    m=np.zeros((8,8))
                    for r in rows:
                        m[int(r["first_expert"]),int(r["second_expert"])]=int(r["count"])
                    image=ax.pcolormesh(np.arange(9)-.5,np.arange(9)-.5,m,cmap="Blues")
                    ax.invert_yaxis()
                    ax.set(xlabel="Second expert",ylabel="First expert")
                    bar=fig.colorbar(image,ax=ax,fraction=.05,label="Images")
                    bar.solids.set_rasterized(False)
                ax.set_title(f"{cid} / {g} (N={rows[0]['n_images']})")
        fig.suptitle("Held-out  |  "+("maximum of selected gate weights" if figure_name=="rank_histograms" else "ordered Expert pairs"))
        save(fig,figure_name)

    fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
    for ax,g in zip(axes,GROUPS,strict=True):
        for (cid,color) in zip(IDS,COLORS,strict=True):
            pref=series(cid,g)
            thresholds=np.arange(80,100)
            ms=[next(int(r["m"]) for r in pref if int(r["m"])>=2 and 100*int(r["kept_slots"])>=t*2*int(r["n_images"]))
                for t in thresholds]
            ax.step(thresholds,ms,where="post",color=color,label=cid)
        ax.set(title=g.capitalize(),xlabel="Slot threshold (%)")
    axes[0].set_ylabel("Minimum E in fitting order")
    axes[-1].legend()
    fig.suptitle("Held-out threshold sensitivity")
    save(fig,"decision_thresholds")

    fig,axes=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
    for ax,g in zip(axes,GROUPS,strict=True):
        for shift,key,label,color in ((-.16,"slot_share","Slot",COLORS[0]),(.16,"weight_share","Weight",COLORS[2])):
            for i,cid in enumerate(IDS):
                v=[float(x[key]) for x in experts if (x["checkpoint_id"],x["group"],x["split"])==(cid,g,"held")]
                eff=np.exp(-sum(p*np.log(p) for p in v if p>0))
                ax.bar(i+shift,eff,width=.32,color=color,label=label if i==0 else None)
        ax.set(title=g.capitalize(),xticks=range(3),xticklabels=list(IDS),ylim=(0,8))
    axes[0].set_ylabel("Effective Experts")
    axes[-1].legend()
    fig.suptitle("Held-out effective dispatch and global mixture")
    save(fig,"effective_experts")

    summary=[]
    for cid in IDS:
        cells=[chosen(cid,g,"R2") for g in GROUPS]
        summary.append((LABELS[cid]+f" ({cid})",vector(decisions,cid,"R1","fit_rank_held_min_m"),
            "**"+vector(decisions,cid,"R2","fit_rank_held_min_m")+"**",
            " / ".join(percent(x["min_held_slot"]) for x in cells),
            " / ".join(percent(x["min_held_pair"]) for x in cells)))
    critical=[]
    for cid,g,m in key_rows:
        if (cid,g,m)==("L-R0","ground",5):
            continue
        row=point(cid,g,m)
        state="達標" if row["slot_coverage"] and float(row["slot_coverage"])>=.9 and float(row["pair_coverage"])>=.85 else "未達標"
        critical.append((f"{cid} {g}",m,percent(row["slot_coverage"],4),percent(row["pair_coverage"],4),state))
    rel="research/etgm_usage_allocation/"
    historical_five=next(r for r in curves if r["checkpoint_id"]=="C-R0" and r["group"]=="shared"
                         and r["rank_source_split"]=="held" and r["eval_split"]=="held" and r["m"]=="5")
    comparison=(f"C-R0 Shared 的 5E 在歷史 held-out 自排序為 {percent(historical_five['slot_coverage'],4)}%，"
                f"在 fitting 固定排序則為 {percent(point('C-R0','shared',5)['slot_coverage'],4)}%。兩種皆未達 90%。")
    dashboard="\n\n".join([
        "## ETGM Expert 使用率與容量決策",
        "對 CARGO（51,451 張）與 LAGPeR（40,770 張）的官方 train 來源全量影像，統計三份原生 8/8/8、Top-2 E120 權重的真實選擇與混合係數。依 fitting 派送次數排序，於 held-out 計算保留派送占比（Slot）與兩個 Expert 均保留的影像比例（Pair）。",
        "**R1** 要求 Slot ≥90%。**R2** 同時要求 Pair ≥85%。85% 是觀察 LAGPeR 後增加的探索門檻。下表使用固定 fitting 排序，列出 held-out 達標的最小 E（至少 2）。",
        table(["權重","R1 S/A/G","R2 S/A/G","R2 Slot（%）","R2 Pair（%）"],summary),
        table(["關鍵比較","E","Slot（%）","Pair（%）","R2"],critical),
        comparison,
        *[f"![{label}]({rel}figures/{name}.svg)" for name,label in (
          ("coverage_by_group","三組在 held-out 的累積派送覆蓋率"),
          ("pair_weight_tradeoff","關鍵容量的 Slot、Pair 與混合權重覆蓋"),
          ("rank_weight_comparison","Full 的逐影像 Top-1 與 Top-2 gate weight"))],
        "**設計候選為 CARGO 6/2/2、LAGPeR 7/4/7。** LAGPeR Ground 在 6E 已達派送門檻，完整配對仍低於 85%。C02 的 View Token LR 不合規，且其 fitting Shared 的 R2 選到 **7E**，held-out 描述性最小值是 **6E**。L-R0 的警告來自 Shared 鄰接容量接近門檻。診斷使用 train 來源，正式 ReID 效能仍待獨立驗證。",
        " · ".join(f"[{label}]({rel}{path})" for label,path in (("完整研究與圖表","README.md"),("決策與敏感度","DECISION.md"),
          ("程式與重現","reproduce.ps1"),("CSV 數據","data/"),("原始報告與警告","PROVENANCE.md"))),
    ])
    (folder/"dashboard.md").write_text(dashboard+"\n",encoding="utf-8")
    start,finish="<!-- etgm-usage:begin -->","<!-- etgm-usage:end -->"
    fragment=f"{start}\n\n{dashboard}\n\n{finish}"
    for relative in ("README.md","docs/DASHBOARD_INTRO.md"):
        path=folder.parents[1]/relative
        if path.is_file():
            original=path.read_text(encoding="utf-8")
            expression=re.escape(start)+r".*?"+re.escape(finish)
            if start in original:
                changed,count=re.subn(expression,lambda _:fragment,original,flags=re.DOTALL)
                if count!=1:
                    raise ValueError(f"Duplicated or incomplete research block in {relative}")
                path.write_text(changed,encoding="utf-8")
    detail=[(x["checkpoint_id"],x["group"],x["rule_id"],x["fit_m"],percent(x["fit_slot"],4),percent(x["fit_pair"],4),
             percent(x["held_slot"],4),percent(x["held_pair"],4),percent(x["held_weight"],4),x["held_descriptive_m"],
             x["fit_rank_held_min_m"],x["validation_status"]) for x in decisions]
    sensitivities=read_csv(data/"threshold_sensitivity.csv")
    listings=[(x["checkpoint_id"],x["split"],x["slot_threshold"],x["pair_threshold"],x["weight_threshold"],
               "/".join(x[k] for k in ("shared_e","aerial_e","ground_e")),x["total_e"]) for x in sensitivities]
    (folder/"DECISION.md").write_text("\n\n".join([
        "# 容量決策與敏感度",
        "Fitting 依派送次數和 Expert ID 固定排序。先用 fitting 決定 m，再用 held-out 查核同一集合。"
        "另外列 held-out 自排序及固定排序後的描述性最小 m。R1 為 Slot ≥90%。R2 加上 Pair ≥85%。"
        "覆蓋率用原始整數判斷。Pair ≥ max(0, 2 × Slot − 1)，因此 92.5% Slot 已保證 85% Pair。",
        table(["權重","組","規則","Fit m","Fit Slot %","Fit Pair %","Held Slot %","Held Pair %","Held Weight %",
               "Held 自排序 m","Fitting 序 Held 最小 m","固定集合查核"],detail),
        comparison,
        "C02 Shared 對 R2 敏感。Fitting 選 7E；6E 在 held-out 描述性覆蓋率達標。"
        "主 CARGO JX8 固定選 6/2/2 且 held-out 通過。LAGPeR 的固定配置由 R1 7/4/6 變為 R2 7/4/7。"
        "R2 為探索性門檻，兩個資料集尚需合規 PV4 的 ReID 對照。",
        "## 門檻敏感度",
        table(["權重","排序/評估","Slot","Pair","Weight","S/A/G","總 E"],listings),
        "## Expert 預算",
        table(["候選","Expert","相對 24E","相對 PV4 12E"],[("CARGO R2",10,"−58.33%","−16.67%"),
               ("LAGPeR R1",17,"−29.17%","+41.67%"),("LAGPeR R2",18,"−25.00%","+50.00%")]),
        "CARGO 4/3/3 與 LAGPeR 6/6/6 可作等 Expert 數對照。整體參數、FLOPs、延遲與 VRAM 需另行量測。"
    ])+"\n",encoding="utf-8")
