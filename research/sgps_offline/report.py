"""Summarize SGPS evidence without opening images or loading either model."""
from contextlib import contextmanager, suppress
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from numerics import (ALPHA, BRANCHES, K, MARKS, RANKS, numerics, overlap,
                      position_mask, take)

SCOPES = ("ALL", "Aerial", "Ground")


def statistics(values, axis=None, quantiles=(0, 5, 25, 50, 75, 95, 100)):
    import warnings
    x = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(x)
    data = np.where(valid, x, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*(NaN|empty slice|Degrees of freedom).*")
        q = np.nanpercentile(data, quantiles, axis=axis)
        return dict(total=np.sum(np.ones_like(valid), axis=axis), n=valid.sum(axis=axis),
                    missing=(~valid).sum(axis=axis), mean=np.nanmean(data, axis=axis),
                    std=np.nanstd(data, axis=axis),
                    **{f"p{n:02d}": v for n, v in zip(quantiles, q, strict=True)})


def jsonable(value):
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@contextmanager
def atomic_text(path, *, encoding):
    """Publish complete files, retrying transient Windows sharing failures."""
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding=encoding, newline="", dir=path.parent,
                                prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
        delay = 0.05
        for attempt in range(9):
            try:
                os.replace(temporary, path)
                return
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 8:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 1)
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def dump(path, obj):
    payload = json.dumps(jsonable(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with atomic_text(path, encoding="utf-8") as stream:
        stream.write(payload)


def csv_write(path, cols, rows):
    with atomic_text(path, encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def audit_raw(rows, raw):
    n = len(rows)
    p = 210
    shapes = {**{name: (n,2,p) for name in ("cosine_raw", "cosine_norm", "fused_scores",
                                           "original_rank_indices", "fused_rank_indices")},
              **{name: (n,p) for name in ("positive", "negative", "semantic_raw", "semantic_norm")},
              **{name: (n,6,p) for name in ("positive_logits", "negative_logits")},
              "native_top64_indices": (n,2,K), "flat_semantic": (n,), "flat_cosine": (n,2), "image_key": (n,)}
    if len({row[0] for row in rows}) != n or not np.array_equal(raw["image_key"], [r[0] for r in rows]):
        raise ValueError("Image keys disagree with the raw score archive")
    for name, shape in shapes.items():
        if raw[name].shape != shape or (name != "image_key" and not np.isfinite(raw[name]).all()):
            raise ValueError(f"Invalid raw field shape or values: {name}")
    for name in ("original_rank_indices", "fused_rank_indices"):
        order = raw[name]
        if not np.all(np.sort(order, axis=-1) == np.arange(p)):
            raise ValueError(f"Incomplete or duplicated patch ranking: {name}")
    if not np.array_equal(raw["original_rank_indices"][...,:K], raw["native_top64_indices"]):
        raise ValueError("Original rank prefix differs from native Top-64")


def summarize(output, rows, raw, provenance):
    audit_raw(rows, raw)
    stats = numerics(raw)
    views = np.asarray([r[3] for r in rows])
    masks = {view: np.ones(len(rows), dtype=bool) if view == "ALL" else views==view for view in SCOPES}
    result = dict(provenance=provenance, formula={"alpha": ALPHA, "top_reference": K, "epsilon": 1e-8,
          "ties": "native first 64; stable raw-descending tail; fused ties follow original order",
          "spearman": "average ties; constant vector undefined", "relative_gap": "D/(abs(sorted score)+eps)",
          "concepts": "positive logits min-max per image per concept; cumulative mass and running maximum"},
          scopes={})
    position_rows = []
    for view, mask in masks.items():
        bucket = dict(n_images=int(mask.sum()), semantic={}, groups={}, overlap={})
        result["scopes"][view] = bucket
        if not mask.any():
            continue
        for name in ("positive", "negative", "semantic_raw", "semantic_norm"):
            bucket["semantic"][name] = statistics(raw[name][mask])
        for name in ("positive_logits","negative_logits"):
            vals = raw[name][mask]
            wins = vals == vals.max(1,keepdims=True)
            frequency = (wins/wins.sum(1,keepdims=True)).sum(axis=(0,2))
            bucket["semantic"][name+"_winner_counts"] = frequency
            bucket["semantic"][name+"_winner_denominator"] = vals.shape[0]*vals.shape[2]
        bucket["semantic"].update(flat=int(raw["flat_semantic"][mask].sum()), nonfinite=0)
        for kind in ("original", "fused"):
            order = raw[f"{kind}_rank_indices"][mask]
            common, fraction, jaccard = stats["overlap"][kind]
            cat = dict(intersection=statistics(common[mask]), fraction=statistics(fraction[mask]),
                       jaccard=statistics(jaccard[mask]), histogram=np.bincount(common[mask], minlength=K+1),
                       by_k={str(k): {n: statistics(a) for n,a in zip(
                           ("intersection","fraction","jaccard"),overlap(order,k),strict=True)} for k in RANKS})
            bucket["overlap"][kind] = cat
            selected = position_mask(order)
            inv, spe, both = selected[:,0], selected[:,1], selected[:,0]&selected[:,1]
            for i, (a,b,c) in enumerate(zip(inv.sum(0),spe.sum(0),both.sum(0),strict=True)):
                position_rows.append(dict(view=view,mode=kind,patch=i,n_images=int(mask.sum()),
                                          inv_count=a,spe_count=b,shared_count=c))
        for idx, branch in enumerate(BRANCHES):
            def single(v):
                return v[mask, idx]
            b = dict(flat_cosine=int(raw["flat_cosine"][mask,idx].sum()), nonfinite=0,
                     spearman=statistics(single(stats["spearman"])), replacement={}, distributions={})
            bucket["groups"][branch] = b
            for name in ("cosine_raw","cosine_norm","fused_scores"):
                v = single(raw[name])
                b["distributions"][name] = statistics(v)
                b["distributions"][name+"_range"] = statistics(np.ptp(v,axis=-1))
            for name, values in stats["replacement"].items():
                b["replacement"][name] = statistics(single(values))
            replacement = single(stats["replacement"]["replaced"])
            b["replacement"]["bins"] = np.histogram(replacement,[-.5,.5,4.5,8.5,16.5,64.5])[0]
            b["replacement"]["enter_original_rank"] = statistics(single(stats["enter_rank"]))
            b["rank_curves"] = {k:statistics(single(v),axis=0,quantiles=(10,50,90)) for k,v in stats["ranks"].items()}
            b["cumulative"] = {k:statistics(single(v),axis=0,quantiles=(10,50,90)) for k,v in stats["curves"].items()}
            b["first_reach"] = {k:statistics(single(v)) for k,v in stats["first_reach"].items()}
            b["gaps"] = {k:statistics(single(v),axis=0,quantiles=(50,90,95,99)) for k,v in stats["gaps"].items()}
            b["max_gaps"] = {k:{j:statistics(single(v)) for j,v in x.items()} for k,x in stats["max_gaps"].items()}
            b["concept_curves"] = {mode:dict(mass=statistics(stats["concept_curves"][f"{mode}/{branch}"][0][mask],
                        axis=0,quantiles=(10,50,90)),maximum=statistics(stats["concept_curves"][f"{mode}/{branch}"][1][mask],
                        axis=0,quantiles=(10,50,90))) for mode in ("original","fused")}
    write_image_csv(output, rows, raw, stats)
    csv_write(output/"patch_overlap_by_position.csv", list(position_rows[0]), position_rows)
    np.savez_compressed(output/"gap_coverage_pairs.npz",
                        fused_gap=stats["gaps"]["fused"][...,:63],
                        fused_q_sem64=stats["curves"]["fused/sem64"][...,:63].astype(np.float32),
                        original_gap=stats["gaps"]["raw_cos_original"][...,:63],
                        original_q_sem64=stats["curves"]["original/sem64"][...,:63].astype(np.float32))
    dump(output/"summary.json", result)
    render_report(output, result)
    charts(output, raw, stats, masks)


def write_image_csv(output, rows, raw, stats):
    image_rows = [dict(row=i,image_key=r[0],pid=r[1],camera=r[2],view=r[3],split="pilot_holdout")
                  for i,r in enumerate(rows)]
    csv_write(output/"image_manifest.csv", list(image_rows[0]), image_rows)
    entries=[]
    for i,r in enumerate(rows):
        for idx,branch in enumerate(BRANCHES):
            entry=dict(row=i,image_key=r[0],view=r[3],branch=branch,
                       flat_semantic=bool(raw["flat_semantic"][i]), flat_cosine=bool(raw["flat_cosine"][i,idx]),
                       spearman=stats["spearman"][i,idx], semantic_margin_mean=raw["semantic_raw"][i].mean())
            for k,v in stats["replacement"].items():
                entry[k]=v[i,idx]
            for name in ("cosine_raw","cosine_norm","fused_scores"):
                x=raw[name][i,idx]
                entry.update({f"{name}_mean":x.mean(),f"{name}_std":x.std(),f"{name}_range":np.ptp(x)})
            for mode, arrays in stats["overlap"].items():
                entry.update({f"{mode}_overlap_{n}": v[i] for n,v in zip(("count","fraction","jaccard"),arrays,strict=True)})
            for key,x in stats["curves"].items():
                for k in RANKS:
                    entry[f"{key}@{k}"]=x[i,idx,k-1]
            for key, values in stats["max_gaps"].items():
                for name, x in values.items():
                    entry[f"{key}/{name}"]=x[i,idx]
            entries.append({k: "" if isinstance(v,(np.floating,float)) and not np.isfinite(v) else v
                            for k,v in entry.items()})
    csv_write(output/"patch_statistics.csv", list(entries[0]), entries)


def render_report(output, summary):
    p=summary["provenance"]
    overlap_data=p["training_overlap"]
    groups=[(v,b,d) for v,scope in summary["scopes"].items() for b,d in scope["groups"].items()]
    lines=["# SGPS CARGO PV4 E120 離線統計", "",
           f"- 影像 {p['n_images']:,} 張，PID {p['n_ids']:,} 個。歷史 Pilot 90/10 清單。",
           f"- 原始訓練來源 {overlap_data['training_source']}。資料稽核狀態 {overlap_data['status']}。"
           f"交集影像 {overlap_data.get('images')}，交集 PID {overlap_data.get('ids')}。",
           f"- PV4 safetensors SHA256 {p['pv4']['hf']['sha256']}。",
           f"- 官方 CLIP-DINOiser commit {p['dense']['commit']}，{p['dense']['variant']}。",
           f"- PV4 {p['phase_metrics']['pv4']['seconds']:.1f}s，語意 {p['phase_metrics']['dense']['seconds']:.1f}s。"
           f" 快取 {p['cache_bytes']/2**20:.1f} MiB。資源峰值見 provenance.json。",
           "- 每張圖 210 patch，固定 α=0.1。語意分數是人體外觀先驗，無法識別目標人物或直接量測 ReID 效果。",
           "- 本報告提供描述性數值。常數語意回退原排序，累積分母為零記為缺失。",
           "", "## 分數與替換", "",
           "| 視角 | 分支 | N | 原 cosine 均值 | 融合分數均值 | Spearman 均值 | 變更 patch 平均／率 | flat cosine |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return "NA" if not np.isfinite(x) else f"{x:.4f}"
    for v,b,d in groups:
        rep=d["replacement"]
        dist=d["distributions"]
        lines.append(f"| {v} | {b} | {summary['scopes'][v]['n_images']} | "
          f"{fmt(dist['cosine_raw']['mean'])} | {fmt(dist['fused_scores']['mean'])} | {fmt(d['spearman']['mean'])} | "
          f"{fmt(rep['replaced']['mean'])}／{rep['rate']['mean']:.2%} | {d['flat_cosine']} |")
    lines += ["", "| 視角 | 正最大值均值 | 負最大值均值 | raw margin 均值 | 語意正規化均值 | flat |",
              "|---|---:|---:|---:|---:|---:|"]
    for v,scope in summary["scopes"].items():
        if not scope["n_images"]:
            continue
        d=scope["semantic"]
        lines.append(f"| {v} | " + " | ".join(fmt(d[k]["mean"]) for k in
            ("positive","negative","semantic_raw","semantic_norm")) + f" | {d['flat']} |")
    lines += ["", "## INV／SPE 自然重疊", "",
              "| 視角 | 排序 | N | 交集均值／中位數 | 重複率均值 | Jaccard 均值 | P05～P95 交集 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for v,scope in summary["scopes"].items():
        for mode,o in scope["overlap"].items():
            q=o["intersection"]
            lines.append(f"| {v} | {mode} | {q['n']} | {q['mean']:.2f}／{q['p50']:.1f} | "
              f"{o['fraction']['mean']:.2%} | {o['jaccard']['mean']:.4f} | {q['p05']:.1f}～{q['p95']:.1f} |")
    lines += ["", "## 累積質量與分數斷層", "",
              "以下為融合排序的累積語意中位數。K≤64 的分母是各圖融合 Top-64 語意量，K>64 的分母是全圖。"
              "原順序、其它分母、概念曲線、達標 rank 與缺失統計見 summary.json。", "",
              "| 視角 | 分支 | " + " | ".join(map(str,RANKS))+" |",
              "|---|---|"+"---:|"*len(RANKS)]
    for v,b,d in groups:
        vals=[d["cumulative"][f"fused/sem{'64' if k<=64 else 'All'}"]["p50"][k-1] for k in RANKS]
        lines.append(f"| {v} | {b} | " + " | ".join(fmt(x) for x in vals)+" |")
    lines += ["", "| 視角 | 分支 | 最大融合 gap 均值（rank 1–63） | 最大 gap rank 中位數 | Q_sem64 中位數（該 rank） |",
              "|---|---|---:|---:|---:|"]
    for v,b,d in groups:
        g=d["max_gaps"]["fused/1-63"]
        lines.append(f"| {v} | {b} | {fmt(g['max_gap']['mean'])} | {g['rank']['p50']:.0f} | {fmt(g['Q_sem64']['p50'])} |")
    lines += ["", "排名 16、32、48、63、64、65、80、96 的原始與融合分數見 summary.json 各 rank_curves 陣列。",
              "每一個 K 的 gap 與累積語意配對見 gap_coverage_pairs.npz。", "",
              *[f"![{name}](figures/{name}.png)" for name in (
                  "score_distribution","cumulative_score","score_gap","selection_overlap","gap_coverage_joint")]]
    (output/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def charts(output,raw,stats,masks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir=output/"figures"
    fig_dir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(fig_dir/(name+".png"),dpi=145)
        plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(15,9))
    for idx,(view,mask) in enumerate(masks.items()):
        if not mask.any():
            continue
        for ax,key in zip(axes[idx],("cosine_raw","fused_scores","semantic_raw","semantic_norm"),strict=True):
            x=raw[key][mask]
            for series,label in zip((x[:,0],x[:,1]) if x.ndim==3 else (x,),BRANCHES if x.ndim==3 else ("semantic",),strict=True):
                ax.hist(series.ravel(),bins=48,histtype="step",density=True,label=label)
            ax.set_title(f"{view} {key}")
            ax.legend(fontsize=7)
    save(fig,"score_distribution")
    fig,axes=plt.subplots(3,2,figsize=(11,10))
    for row,(view,mask) in enumerate(masks.items()):
        if not mask.any():
            continue
        for b,ax in enumerate(axes[row]):
            for k,v in stats["curves"].items():
                if not k.startswith("fused/"):
                    continue
                data=v[mask,b]
                q=statistics(data,0,(10,50,90))
                x=np.arange(1,data.shape[-1]+1)
                line,=ax.plot(x,q["p50"],label=k)
                ax.fill_between(x,q["p10"],q["p90"],alpha=.12,color=line.get_color())
            ax.axvline(64,color="gray")
            ax.set_title(f"{view} {BRANCHES[b]}")
            ax.legend(fontsize=7)
    save(fig,"cumulative_score")
    fig,axes=plt.subplots(3,2,figsize=(11,10))
    for row,(view,mask) in enumerate(masks.items()):
        if not mask.any():
            continue
        for b,ax in enumerate(axes[row]):
            for k in ("cos_original","fused"):
                y=stats["gaps"][k][mask,b]
                ax.plot(np.arange(1,65),np.percentile(y[:,:64],90,axis=0),label=k+" P90")
            twin=ax.twinx()
            counts=np.bincount(stats["max_gaps"]["fused/1-63"]["rank"][mask,b],minlength=64)
            twin.bar(np.arange(1,64),counts[1:]/mask.sum(),alpha=.16)
            ax.set_title(f"{view} {BRANCHES[b]}")
            ax.legend(fontsize=7)
    save(fig,"score_gap")
    fig,axes=plt.subplots(3,3,figsize=(13,9))
    for row,(view,mask) in enumerate(masks.items()):
        if not mask.any():
            continue
        for b in range(2):
            axes[row,0].hist(stats["replacement"]["replaced"][mask,b],bins=np.arange(-.5,65.5,1),
                             histtype="step",label=BRANCHES[b])
            axes[row,2].scatter(stats["replacement"]["cos_raw_mass_delta"][mask,b],
                 stats["replacement"]["semantic_mass_delta"][mask,b],s=4,alpha=.28,label=BRANCHES[b])
        for mode,array in stats["overlap"].items():
            axes[row,1].hist(array[0][mask],bins=np.arange(-.5,65.5,1),histtype="step",label=mode)
        for ax,title in zip(axes[row],("Top-64 replacements","INV/SPE common patches","Cosine vs semantic mass change"),strict=True):
            ax.set_title(f"{view} {title}")
            ax.legend(fontsize=7)
    save(fig,"selection_overlap")
    fig,axes=plt.subplots(3,2,figsize=(10,10))
    for row,(view,mask) in enumerate(masks.items()):
        if not mask.any():
            continue
        for b,ax in enumerate(axes[row]):
            gap=stats["gaps"]["fused"][mask,b,:63]
            q=stats["curves"]["fused/sem64"][mask,b,:63]
            valid=np.isfinite(q)
            if valid.any():
                ax.hexbin(q[valid],gap[valid],gridsize=37,bins="log",mincnt=1)
            else:
                ax.text(.5,.5,"Undefined semantic mass",ha="center",transform=ax.transAxes)
            ax.set(title=f"{view} {BRANCHES[b]}",xlabel="Q_sem64",ylabel="Fused gap")
    save(fig,"gap_coverage_joint")

