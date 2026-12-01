"""Single Markdown output for completed and partial diagnostic stages."""
from itertools import product
import json
import os

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from visa_workspace.spec import read
from inputs import MODELS, GROUPS
from clustering import gap_choice


def cell(value):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, separators=(",",":"))
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(cell(v) for v in row) + " |" for row in rows), ""]


def counts(records, method, threshold=.70):
    result = set()
    for row in records:
        if row["method"]!=method:
            continue
        proof = row["selection"]
        key = "id_non_noise_ari" if method=="HDBSCAN" else "id_ari"
        ari = proof.get("stability",{}).get(key)
        sizes = [n for n in row["sizes"] if n]
        k = proof.get("held_clusters",0)
        if (ari is not None and ari[1]>=threshold and k>1 and (row["silhouette"] or 0)>0
                and row["coverage"]>=.8 and sizes and min(sizes)>=.01*row["held_n"]):
            result.add(k)
    return result


def write_report(run, entries, image_rows, profile, elapsed, path):
    smoke = profile["smoke"]
    units = {}
    stability_rows=[]
    votes={g:[] for g in GROUPS}
    for cid,g in product(MODELS,GROUPS):
        folder=run/cid/g
        spaces={p.parent.name:read(p) for p in sorted(folder.glob("*/summary.json"))}
        for partial in sorted(folder.glob("*")):
            if not partial.is_dir() or partial.name in spaces:
                continue
            rows=[read(p) for p in sorted(partial.glob("*.json"))
                  if p.name.startswith(("KMeans-","Spherical-","GMM-","HDBSCAN-"))]
            if rows:
                spaces[partial.name]=dict(rows=rows,selected=[],score_sample=None,transform={"status":"PARTIAL"})
        units[cid,g]=(spaces,read(folder/"routing.json",{}))
        def selected(*names):
            return [r for name in names for r in spaces.get(name,{}).get("selected",[])]
        raw,sphere=selected("raw"),selected("sphere")
        ranges=[counts(raw,"KMeans"),counts(sphere,"Spherical"),
                counts(selected("pca32","pca64"),"GMM"),
                counts(selected("pca32","pca64","pca64_sphere"),"HDBSCAN")]
        gaps=[gap_choice(spaces.get(s,{}).get("rows",[])) for s in ("raw","sphere")]
        intersection=ranges[0]&ranges[1]&(ranges[2]|ranges[3])
        if not smoke:
            for space,chosen in zip(("raw","sphere"),gaps):
                maximum=max((r["params"]["k"] for r in spaces.get(space,{}).get("rows",[])),default=0)
                if chosen is None or not 1<chosen<maximum:
                    intersection=set()
        if not smoke and all(spaces.get(s,{}).get("transform",{}).get("status")!="PARTIAL" and s in spaces
                             for s in ("raw","sphere")):
            votes[g].append(intersection)
        stability_rows.append((cid,g,*map(sorted,ranges),gaps,sorted(intersection) if not smoke else "驗收樣本",
            {str(t):[sorted(counts(raw,"KMeans",t)),sorted(counts(sphere,"Spherical",t))] for t in (.6,.8)},
            "已分析" if spaces else "待分析"))
    independent={g:sorted(set.intersection(*v)) if len(v)>=2 else [] for g,v in votes.items()}
    slots=[sorted({max(2,k) for k in independent[g]}) for g in GROUPS]
    choices=list(product(*slots))[:3] if all(slots) else []
    grid=[r for spaces,_ in units.values() for s in spaces.values() for r in s["rows"]]
    out=["# CARGO ETGM 分群與 Expert 容量診斷","",
         "## A. 摘要","",
         f"Strict load 通過 {sum(e.get('strict_load',False) for e in entries.values())}/4 組，特徵擷取完成 {sum(e.get('features')=='DONE' for e in entries.values())}/4 組，分群設定完成 {sum(r['status']=='DONE' for r in grid)} 項，失敗 {sum(r['status']=='FAILED' for r in grid)} 項。",
         "真實影像縮小驗收，其結果不納入容量決策。" if smoke else "容量依據跨 checkpoint 的分群共識。", ""]
    out+=table(["Group","自然群數","Expert 候選","信心"],
        [(g,independent[g] or "未定",slot or "未定","中" if slot else "未定") for g,slot in zip(GROUPS,slots)])
    out+=["## B. 權重與資料完整性",""]
    out+=table(["ID","Epoch","S/A/G","Top-K","來源版本","檔案 SHA256","狀態","Steps / Schedule / View Token LR"],
       [(cid,v[1],"/".join([str(v[0])]*3),e.get("top_k"),e.get("source",v[2]),e.get("file_sha"),
         e.get("status","待查")+" / "+e.get("features","待擷取")+(" / "+e["error"] if e.get("error") else ""),
         [e.get("steps"),e.get("schedule"),e.get("view_lr"),e.get("worker")])
        for cid,v in MODELS.items() for e in [entries.get(cid,{})]])
    parts=[[r for r in image_rows if r[4]==part] for part in ("fit","held")]
    out+=table(["ID","Fit 影像 / ID","Held-out 影像 / ID","S/A/G 影像","Held-out 模型是否見過","Split SHA"],
       [(cid,*[f"{len(p)} / {len({r[1] for r in p})}" for p in parts],
          [len(image_rows),sum(r[3]=="Aerial" for r in image_rows),sum(r[3]=="Ground" for r in image_rows)],
          "model-unseen（歷史 CARGO_VAL）" if v[1]==20 else "representation-seen（正式 train）",
          profile["split"]["split_sha"]) for cid,v in MODELS.items()])
    out+=["## C. 方法與完整搜尋紀錄","",
          "在 ViSA backbone 的 Router 和 Linear gate 掛唯讀 hook。Shared 讀取 global−view，A/G 讀取實際路由的 view feature，均為 768D。使用固定的 256×128 FP32 推論和 CARGO train 路徑。每組首批驗證有無 hook 的 forward 一致。",
          "歐氏 Gap 使用逐維 bounding-box null。Cosine 使用依 resultant length 配置的單峰 projected-normal null。初篩 seed 42，穩定性用 seed 42–46 與五次 80% fitting-ID 子樣本，重抽時沿用同一 fitting PCA 座標。HDBSCAN 用固定模型做 approximate prediction。","",
          f"搜尋設置 {cell(profile['plan'])}。",""]
    for (cid,g),(spaces,_) in units.items():
        out+=[f"### {cid} / {g}",""]
        for failure in (run/cid/g).glob("*/failure.json"):
            out+=[f"- {failure.parent.name} FAILED，{read(failure).get('error')}"]
        if not spaces:
            out+=["NA，尚無完成的搜尋空間。",""]
        for sp,s in spaces.items():
            out+=[f"#### {sp}","",f"轉換 {cell(s['transform'])}。Silhouette 固定抽樣 {s['score_sample']} 張。",""]
            out+=table(["演算法 / 設定","Fit / Held","Silhouette","DB / CH","Loss / Gap / SE / Null 次數",
                        "BIC / Held LL","Coverage / Noise / Persistence","ARI 與 seed","群大小 / tiny","狀態"],
                [(r["method"]+" "+cell(r["params"]),[r["fit_n"],r["held_n"]],r.get("silhouette"),
                  [r.get("db"),r.get("ch")],[r.get(k) for k in ("loss","gap","gap_se","null_replicates")],
                  [r.get("bic"),r.get("held_loglik")],
                  [r.get("coverage"),r.get("noise"),r.get("persistence")],
                  r.get("selection",{}).get("stability"),[r.get("sizes"),r.get("tiny")],
                  [r["status"],r.get("converged"),r.get("error"),r.get("selection",{}).get("error"),r.get("warnings")])
                 for r in s["rows"]])
            alt=[(r["method"],r["params"],r["selection"]["balanced"]) for r in s["selected"] if "balanced" in r["selection"]]
            if alt:
                out+=table(["方法","設定","ID／View 均衡敏感度（同 held-out）"],alt)
    out+=["## D. 12 組主特徵摘要",""]
    out+=table(["CKPT","Group","Raw K","Spherical K","GMM K","HDBSCAN K","Gap K","共識","ARI 門檻敏感度","狀態"],stability_rows)
    out+=["## E. Expert 使用與群組對應","",
          "派送率採 2N，逐圖啟用率採 N，gate 份額採入選權重總和。Balance 為該分割離線重算的 importance 診斷。",""]
    for (cid,g),(spaces,routing) in units.items():
        if not routing:
            continue
        out+=[f"### {cid} / {g}",""]
        out+=table(["分割","N","Expert","Count","Activation %","Dispatch %","Gate %","Mean softmax %"],
            [(part,r["n"],i,n,*[100*r[k][i] for k in ("activation","dispatch","gate_share","probability")])
             for part,r in routing.items() for i,n in enumerate(r["count"])])
        out+=table(["分割","E","未用／近閒置","E_eff 派送／權重","E_eff / E","前兩份額／Margin","配對","熵／Balance"],
            [(part,r["experts"],[r["never"],r["near_idle"]],[r["effective_dispatch"],r["effective_weight"]],
              [r["effective_dispatch"]/r["experts"],r["effective_weight"]/r["experts"]],
              [r["top2_dispatch"],r["margin"]],r["pair_counts"],[r["entropy"],r["balance_raw"],r["balance_weighted"]])
             for part,r in routing.items()])
        for sp,s in spaces.items():
            for row in s["selected"]:
                for part in ("fit","held"):
                    e=row["selection"].get(f"{part}_association")
                    if e is None:
                        continue
                    out+=[f"#### {sp} / {row['method']} / {cell(row['params'])} / {part}","",
                         f"NMI {cell(e['nmi'])}，AMI {cell(e['ami'])}。PID×view 置換 null NMI {cell(e['null_nmi'])}，p {cell(e['null_p'])}。"
                         +("配對或群號為常數。" if e["constant_pair_or_cluster"] else ""),""]
                    out+=table(["群","N","Expert 派送","Expert 權重","Pair count","視角","相機","IDs","最大 ID 份額"],
                        [(r["cluster"],r["n"],r["dispatch"],r["gate_share"],r["pairs"],r["views"],r["cameras"],
                          r["people"],r["max_pid_share"]) for r in e["clusters"]])
    out+=["## F. 跨 checkpoint 與反例","",
          "E20 是獨立 schedule 的終點。E120 的訓練身分包含本次 held-out，而且 View Token LR、worker 與來源版本可能不同。以下屬觀察比較。單群、noise、邊界 K 與不穩定結果見 C 節。",""]
    cross=[]
    for a,b in (("C01","C02"),("C03","C04"),("C01","C03"),("C02","C04")):
        for g,sp in product(GROUPS,("raw","sphere")):
            selected=[]
            for cid in (a,b):
                rows=units[cid,g][0].get(sp,{}).get("selected",[])
                candidates=[r for r in rows if "held_file" in r["selection"] and r.get("silhouette") is not None]
                selected.append(max(candidates,key=lambda r:r["silhouette"]) if candidates else None)
            if all(selected):
                labels=[np.load(run/cid/g/r["selection"]["held_file"]) for cid,r in zip((a,b),selected)]
                cross.append((a,b,g,sp,selected[0]["params"],selected[1]["params"],
                              adjusted_rand_score(*labels),adjusted_mutual_info_score(*labels)))
            else:
                cross.append((a,b,g,sp,None,None,None,None))
    out+=table(["A","B","Group","Space","A 設定","B 設定","Held ARI","Held AMI"],cross)
    out+=["## G. 獨立容量決策","",
          "共識採 Raw 和 Spherical 的穩定交集、GMM 或 HDBSCAN 的獨立支持、以及至少兩個 checkpoint 的交集。微小群、邊界與不穩定解仍保留在搜尋紀錄。容量尚須以 ReID 訓練驗證。",""]
    out+=table(["Group","自然群","E_eff 派送／權重","Expert 候選","配對參考 E"],
        [(g,independent[g] or "未定",
          {cid:[units[cid,g][1]["all"][k] for k in ("effective_dispatch","effective_weight")]
           for cid in MODELS if units[cid,g][1]},
          slot or "未定",[next(e for e in range(2,100) if e*(e-1)//2>=k) for k in independent[g]])
         for g,slot in zip(GROUPS,slots)])
    out+=table(["S/A/G","總數","對 24E／12E 差","後續驗證"],
        [(x,sum(x),[sum(x)-24,sum(x)-12],"同切分、初始化、Top-2 下比較 Rank-1、mAP、使用率和效率") for x in choices]
        or [("未定",None,None,"目前證據不足以提出完整配置")])
    out+=["Expert 總數與參數、FLOPs、延遲無固定比例。固定 Top-2 路徑維持原本的逐圖啟用數。","",
          "## H. 事後比較研究者猜想",""]
    hypotheses=[]
    for choice in ((6,2,2),(4,2,2)):
        state=["未定" if not slot else ("相容" if v in slot else "不相容") for slot,v in zip(slots,choice)]
        verdict=("INCONCLUSIVE" if all(x=="未定" for x in state) else "SUPPORTED" if all(x=="相容" for x in state)
                 else "NOT_SUPPORTED" if all(x=="不相容" for x in state) else "PARTIALLY_SUPPORTED")
        hypotheses.append((choice,*state,verdict))
    out+=table(["S/A/G","Shared","Aerial","Ground","判定"],hypotheses)
    out+=["## I. 可重現性與剩餘工作","",
          f"- Git {profile['git']}，裝置 {profile['device']}，本次 {elapsed:.1f} 秒。",
          f"- 依賴 {cell(profile['versions'])}。Run 目錄 {run}。",
          f"- 執行入口 python diagnostics/cargo_clustering/run.py --device {profile['device']}" + (" --smoke" if smoke else "") + "。",
          "- 預設使用完整共同影像。可透過 --stage 從 inventory、extract、primary、cluster、routing 或 report 接續。",
          "- 中間陣列、下載權重和定位影像的資料保存在 Git 忽略的 .local 目錄。"]
    temporary=path.with_suffix(".tmp")
    temporary.write_text("\n".join(out)+"\n",encoding="utf-8")
    os.replace(temporary,path)
